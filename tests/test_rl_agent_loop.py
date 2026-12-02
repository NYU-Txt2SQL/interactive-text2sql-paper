"""Run the verl agent loop on the toy task with scripted replies in place of a model.

These tests need verl, so they are skipped in the project's own environment and in CI. Run them
with the training environment's Python, as harness/interactive_text2sql/rl/README.md describes.
"""

import asyncio
from importlib import import_module

import pytest

# The ignored checkout directory alone is importable as a namespace package.
# Require an actual verl module before collecting the training-only tests.
pytest.importorskip(
    "verl.experimental.agent_loop.agent_loop", reason="needs the training environment"
)

from omegaconf import OmegaConf  # noqa: E402
from verl.experimental.agent_loop.agent_loop import DictConfigWrap  # noqa: E402
from verl.utils.dataset.rl_dataset import RLHFDataset  # noqa: E402
from verl.workers.rollout.replica import TokenOutput  # noqa: E402

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent  # noqa: E402
from interactive_text2sql.rl import agent_loop, toy  # noqa: E402
from interactive_text2sql.rl.chat import turn_messages  # noqa: E402
from interactive_text2sql.rl.episode import Episode  # noqa: E402

handler = import_module(
    f"{mini_interact_agent.__name__}.batch_run_bird_interact.action_handler_sqlite"
)
START, END = 0x110000, 0x110001
SCHEMA = toy.reply("Look at the tables.", "Environment", "get_schema()")
SUBMIT = toy.reply("Submit it.", "User", f'submit("{toy.REFERENCE_SQL}")')
ASK = toy.reply("Loyal is undefined.", "User", "ask('What makes someone a loyal customer?')")


class CharTokenizer:
    """Encode one character per token and mark turns as Qwen's chat template does."""

    eos_token_id = END

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(chr(token) for token in token_ids if token < START)

    def convert_tokens_to_ids(self, token):
        return {"<|im_start|>": START, "<|im_end|>": END}[token]

    def apply_chat_template(self, messages, add_generation_prompt=False, **_):
        tokens = []
        for message in messages:
            body = f"{message['role']}\n{message['content']}"
            tokens += [START, *self.encode(body), END, *self.encode("\n")]
        return tokens + ([START, *self.encode("assistant\n")] if add_generation_prompt else [])


class ScriptedServer:
    """Return the next scripted reply as tokens, as verl's model server returns a generation."""

    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    async def generate(self, request_id, *, prompt_ids, sampling_params, **_):
        self.requests.append((len(prompt_ids), sampling_params["max_tokens"]))
        tokens = [*CharTokenizer().encode(next(self.replies)), END]
        versions = {"global_steps": 3, "min_global_steps": 3, "max_global_steps": 3}
        return TokenOutput(token_ids=tokens, log_probs=[-0.5] * len(tokens), extra_fields=versions)


@pytest.fixture
def root(tmp_path):
    """Write the toy task's files, and close its connection on the thread that opened it."""
    toy.build(tmp_path)
    yield tmp_path
    database = str(tmp_path / toy.DATABASE / f"{toy.DATABASE}.sqlite")
    agent_loop.TOOLS.submit(handler.close_db_connection, database).result()


def play(
    root,
    replies,
    max_model_len=100_000,
    reply_tokens=512,
    max_turns=20,
    prompt_length=100_000,
    response_length=512,
    context_mode="transcript",
    use_v1=True,
):
    """Return the agent loop's samples and the requests its model server received."""
    server = ScriptedServer(replies)
    config = {
        "actor_rollout_ref": {
            "rollout": {
                "max_model_len": max_model_len,
                "prompt_length": prompt_length,
                "response_length": response_length,
            }
        },
        "trainer": {"use_v1": use_v1},
    }

    async def run():
        loop = agent_loop.MiniInteractAgentLoop(
            trainer_config=DictConfigWrap(OmegaConf.create(config)),
            server_manager=server,
            tokenizer=CharTokenizer(),
            processor=None,
            dataset_cls=RLHFDataset,
            data_config=DictConfigWrap(OmegaConf.create({})),
            hf_model_type="qwen2",
            name="mini_interact",
            simulator="interactive_text2sql.rl.toy.answer",
            reply_tokens=reply_tokens,
            max_turns=max_turns,
            context_mode=context_mode,
        )
        row = toy.dataset_rows(root, rows=1, patience=0)[0]
        return await loop.run({"temperature": 1.0, "logprobs": True}, **row)

    return asyncio.run(run()), server.requests


def runner_prompts(root, replies, context_mode="transcript") -> list[str]:
    """Return the prompt the batch runner sends before each reply, as the episode rebuilds it.

    tests/test_rl_episode.py checks that these are the batch runner's own prompts. The replay runs
    on the agent loop's tools thread, which owns the task's database connection.
    """

    def replay():
        episode = Episode.start(toy.TASK, root, toy.answer, 0, context_mode=context_mode)
        prompts = []
        for reply in replies:
            if episode.done:
                break
            prompts.append(episode.prompt())
            episode.step(reply)
        return prompts

    return agent_loop.TOOLS.submit(replay).result()


def rendered(prompt: str) -> list[int]:
    """Return the tokens a server receives for a prompt sent as the turn's only user message."""
    return CharTokenizer().apply_chat_template(turn_messages(prompt), add_generation_prompt=True)


def trained_text(samples) -> str:
    """Return the text of the tokens the policy is trained on, across every turn."""
    kept = []
    for sample in samples:
        pairs = zip(sample.response_ids, sample.response_mask, strict=True)
        kept += [token for token, mask in pairs if mask]
    return CharTokenizer().decode(kept)


def test_scripted_model_calls_all_nine_actions_and_every_turn_gets_the_ledger_reward(root):
    samples, requests = play(root, toy.NINE_ACTION_REPLIES)

    assert len(samples) == len(requests) == len(toy.NINE_ACTION_REPLIES)
    reward = 1 - 0.25 * 12.7 / 10
    for sample in samples:
        assert sample.reward_score == pytest.approx(reward)
        assert float(sample.as_dict()["rm_scores"][-1]) == pytest.approx(reward)
        assert len(sample.response_ids) == len(sample.response_mask)
        assert len(sample.response_ids) == len(sample.response_logprobs)
        # The trainer reads these to know which model version generated the turn
        steps = (sample.extra_fields["min_global_steps"], sample.extra_fields["max_global_steps"])
        assert steps == (3, 3)
    assert samples[-1].extra_fields["reward_extra_info"] == {
        "passed": 1.0,
        "cost_share": pytest.approx(1.27),
        "format_errors": 1.0,
        "questions": 2.0,
        "executions": 1.0,
        "submissions": 1.0,
        "simulator_calls": 0.0,
        "context_overflow": 0.0,
        "simulator_refusals": 0.0,
    }
    # The loss covers the model's replies and nothing the environment wrote
    assert trained_text(samples) == "".join(toy.NINE_ACTION_REPLIES)
    assert samples[-1].num_turns == 2 * len(samples)
    assert {limit for _, limit in requests} == {512}


@pytest.mark.parametrize("context_mode", ["compact", "transcript"])
def test_each_turn_trains_on_the_runner_prompt_sent_as_one_user_message(context_mode, root):
    replies = [SCHEMA, ASK, SUBMIT]

    samples, requests = play(root, replies, context_mode=context_mode)

    prompts = runner_prompts(root, replies, context_mode)
    assert [sample.prompt_ids for sample in samples] == [rendered(p) for p in prompts]
    assert [length for length, _ in requests] == [len(rendered(p)) for p in prompts]
    # Each prompt holds one user turn and the generation prompt, never earlier chat turns
    assert all(sample.prompt_ids.count(START) == 2 for sample in samples)
    # The second prompt is rebuilt with the first reply's observation in it
    assert "Remaining budget: 9.0/10.0" in CharTokenizer().decode(samples[1].prompt_ids)
    assert toy.TASK["amb_user_query"] in CharTokenizer().decode(samples[0].prompt_ids)
    assert [CharTokenizer().decode(sample.response_ids) for sample in samples] == replies


def test_observation_the_model_invents_is_dropped(root) -> None:
    invented = SCHEMA + "\n\nObservation: CREATE TABLE made_up (x INTEGER);"

    samples, _ = play(root, [invented, SUBMIT])

    # The reply ends at its closing action tag, so the text after the tag is dropped as well
    assert trained_text(samples) == SCHEMA + SUBMIT
    for sample in samples:
        assert "made_up" not in CharTokenizer().decode(sample.prompt_ids + sample.response_ids)
    assert samples[-1].reward_score == pytest.approx(1 - 0.25 * 4 / 10)


def test_prompt_that_outgrows_the_context_ends_the_episode_as_a_scored_failure(root) -> None:
    prompts = runner_prompts(root, [SCHEMA] * 3)
    # The second prompt fits with room for a reply, and the third, one observation longer, does not
    context = len(rendered(prompts[1])) + 512
    assert len(rendered(prompts[2])) + 512 > context

    samples, requests = play(root, [SCHEMA] * 5, max_model_len=context)

    assert len(requests) == len(samples) == 2
    assert all(sample.reward_score == pytest.approx(-0.25 * 2 / 10) for sample in samples)
    info = samples[-1].extra_fields["reward_extra_info"]
    assert (info["passed"], info["context_overflow"]) == (0.0, 1.0)


def test_first_prompt_that_cannot_fit_is_reported_as_a_configuration_error(root) -> None:
    with pytest.raises(ValueError, match="leaves no room for a reply"):
        play(root, [SUBMIT], max_model_len=1024, prompt_length=1024)


def test_sample_capacity_must_hold_a_full_prompt_and_one_reply(root) -> None:
    with pytest.raises(ValueError, match="prompt_length"):
        play(root, [SUBMIT], max_model_len=8192, prompt_length=4096)
    with pytest.raises(ValueError, match="response_length"):
        play(root, [SUBMIT], response_length=256)


def test_legacy_trainer_is_refused_because_it_takes_one_sample_per_episode(root) -> None:
    with pytest.raises(ValueError, match="v1 trainer"):
        play(root, [SUBMIT], use_v1=False)


def test_oversized_observation_ends_the_episode_before_the_next_request(root, monkeypatch):
    first = len(rendered(runner_prompts(root, [SUBMIT])[0]))
    monkeypatch.setattr(handler, "execute_env_action", lambda *_: ("x" * 30_000, True))
    context = first + 2000

    samples, requests = play(root, [SCHEMA, SUBMIT], max_model_len=context)

    assert len(requests) == len(samples) == 1
    assert len(samples[0].prompt_ids) + len(samples[0].response_ids) <= context
    assert trained_text(samples) == SCHEMA
    info = samples[0].extra_fields["reward_extra_info"]
    assert (info["passed"], info["context_overflow"]) == (0.0, 1.0)

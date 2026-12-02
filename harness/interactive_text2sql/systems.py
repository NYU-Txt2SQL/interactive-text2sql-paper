"""Record the frozen configuration of every system the project reports, in one place.

A reported number comes from `python -m interactive_text2sql.experiment run --system <name>`,
which reads its settings only from here, so two runs of the same system on the same commit use the
same model, sampling, simulator, limits and threads. Changing an entry changes the system, so
numbers run under the old entry no longer describe it.

S3 and S4 are InteractiveSystems whose served_model is the name the server answers to and whose
adapter is the LoRA adapter folder they were trained into. S3 is served by merging its adapter into
the base and converting the result to a GGUF (training/sft/build_s3_gguf.sh), started with
`LLM9B_MODEL=<gguf> LLM9B_ALIAS=<served_model> ~/llm/bin/llm9b.sh start`, so it runs in the same
llama.cpp setup as the base 9B. The launcher never starts a server, so the adapter is recorded with
its SHA-256 and the server is expected to serve the merge of exactly that adapter.
"""

from dataclasses import dataclass, field

# The 9B is served locally by llama.cpp in BF16 with six 32,768-token slots
LLAMA_9B_URL = "http://127.0.0.1:8082/v1"
QWEN_9B = "qwen3.5-9b"
# Thinking off for every Qwen agent (team decision, Nov 9)
THINKING_OFF = {"enable_thinking": False}


@dataclass(frozen=True)
class SingleShotSystem:
    """Hold the settings of a one-prompt system, which the single-shot command runs."""

    name: str
    description: str
    served_model: str
    base_url: str
    server: str
    oracle: bool = False
    samples: int = 1
    temperature: float = 0.0
    max_tokens: int = 4096
    column_meanings: bool = False
    workers: int = 6
    chat_template_kwargs: dict = field(default_factory=lambda: dict(THINKING_OFF))
    adapter: str | None = None
    kind: str = "single_shot"


@dataclass(frozen=True)
class InteractiveSystem:
    """Hold the settings of an agent run by the BIRD-Interact runner with a simulated user."""

    name: str
    description: str
    served_model: str
    base_url: str
    server: str
    agent_temperature: float = 0.0
    agent_reasoning_effort: str | None = None
    user_model: str = "gpt-6-luna"
    user_sim_mode: str = "encoder_decoder"
    user_sim_prompt_version: str = "v2"
    # The simulator check validated Luna at these settings, and the runner applies them by default
    user_reasoning_effort: str | None = "none"
    user_temperature: float | None = 0.0
    context_mode: str = "compact"
    max_turns: int = 60
    agent_max_tokens: int = 4096
    user_max_tokens: int = 4096
    num_threads: int = 6
    user_num_threads: int = 6
    chat_template_kwargs: dict = field(default_factory=lambda: dict(THINKING_OFF))
    adapter: str | None = None
    kind: str = "interactive"


System = SingleShotSystem | InteractiveSystem

SYSTEMS: dict[str, System] = {
    system.name: system
    for system in (
        SingleShotSystem(
            name="S0",
            description="one prompt, one SQL query, no clarification",
            served_model=QWEN_9B,
            base_url=LLAMA_9B_URL,
            server="llama.cpp",
        ),
        SingleShotSystem(
            name="S0-oracle",
            description="S0 with every ambiguity resolved in the prompt",
            served_model=QWEN_9B,
            base_url=LLAMA_9B_URL,
            server="llama.cpp",
            oracle=True,
        ),
        SingleShotSystem(
            name="S0-sample",
            description="18 replies at temperature 0.7, submitting the most common result",
            served_model=QWEN_9B,
            base_url=LLAMA_9B_URL,
            server="llama.cpp",
            samples=18,
            temperature=0.7,
        ),
        # the BIRD dev sample runs' settings, with the compact layout the team
        # chose on Nov 14
        InteractiveSystem(
            name="S2",
            description="prompted agent with ask, lookup, execute and submit actions",
            served_model=QWEN_9B,
            base_url=LLAMA_9B_URL,
            server="llama.cpp",
        ),
        # S2's settings with the 9B fine-tuned by LoRA SFT on the S3 training sets (Nov 18)
        InteractiveSystem(
            name="S3-interaction",
            description="S2 after SFT on 576 teacher interaction turns",
            served_model="qwen3.5-9b-s3-interaction",
            base_url=LLAMA_9B_URL,
            server="llama.cpp",
            adapter="outputs/colab_s3/interaction",
        ),
        InteractiveSystem(
            name="S3-plus-sql",
            description="S2 after SFT on the interaction turns plus 200 first-pass SQL submissions",
            served_model="qwen3.5-9b-s3-plus-sql",
            base_url=LLAMA_9B_URL,
            server="llama.cpp",
            adapter="outputs/colab_s3/plus_sql",
        ),
        # S3's recipe plus forced-ask, control and output-column examples (Burst job 39800, Nov 22)
        InteractiveSystem(
            name="S3.1-interaction",
            description="S2 after SFT on S3's turns plus forced-ask, control and column examples",
            served_model="qwen3.5-9b-s3-1-interaction",
            base_url=LLAMA_9B_URL,
            server="llama.cpp",
            adapter="outputs/colab_s31/burst_39800/s31_interaction/adapter_final",
        ),
        # S3-interaction after 48 GRPO steps on Burst (jobs 37858 and 38071), exported Nov 23
        InteractiveSystem(
            name="S4",
            description="S3-interaction after 48 GRPO steps",
            served_model="qwen3.5-9b-s4-grpo48",
            base_url=LLAMA_9B_URL,
            server="llama.cpp",
            adapter="outputs/s4_adapter/lora_adapter",
        ),
        InteractiveSystem(
            name="KTO-prime",
            description="S3-interaction after KTO on answered-question labels",
            served_model="qwen3.5-9b-kto-prime",
            base_url=LLAMA_9B_URL,
            server="llama.cpp",
            adapter="outputs/adapters/kto-prime",
        ),
        InteractiveSystem(
            name="KTO-C0",
            description="S3-interaction after KTO on the original counterfactual rows",
            served_model="qwen3.5-9b-kto-c0",
            base_url=LLAMA_9B_URL,
            server="llama.cpp",
            adapter="outputs/adapters/kto-c0",
        ),
        InteractiveSystem(
            name="KTO-C1",
            description="S3-interaction after KTO on counterfactual rows with resampled questions",
            served_model="qwen3.5-9b-kto-c1",
            base_url=LLAMA_9B_URL,
            server="llama.cpp",
            adapter="outputs/adapters/kto-c1",
        ),
    )
}


def get_system(name: str) -> System:
    """Return the frozen configuration of a system, raising ValueError for an unknown name."""
    try:
        return SYSTEMS[name]
    except KeyError:
        raise ValueError(
            f"Unknown system {name!r}. Frozen systems: {', '.join(SYSTEMS)}."
        ) from None

# Mini-Interact Agentic Mode Evaluation

A lightweight agentic interaction system for natural language database queries using SQLite, focusing on ambiguity resolution through dynamic interaction with user simulator and database environment.

This project's copy differs from the authors' code. [HARNESS_CHANGES.md](HARNESS_CHANGES.md) lists the runner changes and [EVALUATOR_CHANGES.md](EVALUATOR_CHANGES.md) the scoring changes, and the paper's Appendix A gives the findings behind them.

## Features

- **DB Backend**: Use SQLite as the database backend instead of PostgreSQL. No need to setup the docker. Speed up the evaluation. The user simulator is also adapted to SQLite (sql parser and prompt).
- **Ambiguous User Query Task**: Focusing on the 1st subtask, i.e. ambiguous user query, without the follow-up query.
- **Query Type**: Focusing on the "Query" category without "Management" category. Thus, the DB cannot be modified, which facilitates multiple parallel evaluation experiments.


## Mini-Interact Agentic Evaluation Setting
### Task Setting
A task consists of only one phase: an **ambiguous user query**. All these queries require the understanding of the user real intent and external knowledge. To complete these queries, agents could interact with two environments: a **Database Environment** and a **User Simulator Environment**. Each interaction is constrained by a **budget** measured in virtual *bird-coin*s <img src="materials/bird-coin.png" style="height: 1em; vertical-align: middle;">, with different actions incurring varying *bird-coin*s <img src="materials/bird-coin.png" style="height: 1em; vertical-align: middle;">.

### Metrics:

**Success rate (SR)**: The percentage of tasks that are solved successfully.
**Reward**: In mini-interact, there is no follow-up query, so we set the reward for the 1st subtask to 1.0. That means reward = SR.

The SQLite evaluator uses division compatibility scoring: it first compares the
submitted query against the original reference SQL. If the results differ, it
tries one reference variant with integer literal divisors promoted to real
literals (`/ 10` becomes `/ 10.0`, including signed and parenthesized constants)
and expression divisors cast to `REAL` (`600 / (illumelux + 100)` becomes
`600 / CAST((illumelux + 100) AS REAL)`). This also covers column and aggregate divisors.
Either reference may match. The submitted query is executed unchanged. This
accepts both integer-truncation and real-division results and is a more permissive
scoring policy than comparing only against the original reference. All eligible
divisors are promoted together, and mixed combinations are not enumerated.

See [EVALUATOR_CHANGES.md](EVALUATOR_CHANGES.md) for each change and the reason for it.

Action costs and budget calculation are defined in
[`batch_run_bird_interact/main.py`](batch_run_bird_interact/main.py).


## Setup and Usage

### 1. Prerequisites

Run the following command from the repository root:

```bash
uv sync --locked
```

### 2. Data Preparation

Clone the complete Mini-Interact dataset so the JSONL file, SQLite databases, schemas,
column meanings, and knowledge files remain in the same directory tree:

```bash
mkdir -p data
git clone https://huggingface.co/datasets/birdsql/mini-interact data/mini-interact
```

The public `mini_interact.jsonl` intentionally contains empty `sol_sql` and
`test_cases` fields. Request the GT/test-case JSONL by emailing
`bird.bench25@gmail.com` with `[mini-interact GT&Test Cases]` in the subject, then
merge it while keeping the output beside the database directories:

```bash
uv run python scripts/combine_public_with_gt.py \
  data/mini-interact/mini_interact.jsonl \
  /path/to/mini_interact_gt_and_test_cases.jsonl \
  data/mini-interact/mini_interact_with_gt.jsonl
```

Expected layout:

```text
data/mini-interact/
├── mini_interact_with_gt.jsonl
├── alien/
│   ├── alien.sqlite
│   ├── alien_schema.txt
│   ├── alien_column_meaning_base.json
│   └── alien_kb.jsonl
└── ...
```

### 3. API Configuration

API credentials are read from environment variables. Put `OPENAI_API_KEY`, and
`OPENAI_BASE_URL` for a compatible proxy or gateway, in the repo's `.env`, and pass
`--env-file .env` to `uv run` as in the commands below, because the runner does not
read `.env` itself.

Each run names its agent and simulator models with `--agent_models` and
`--user_model`. GPT-5 and GPT-6 models such as `gpt-6-luna` accept only their
default temperature and no stop sequences, so the runner sends them neither and
applies the stop sequences to the returned text instead.

### 4. Running Experiments

First validate the dataset, SQLite files, ground-truth SQL, and test cases without
making any model API calls:

```bash
uv run bash harness/interactive_text2sql/mini_interact/knowledge_based/mini_interact_agent/run_batch_mini_interact_experiments.sh \
  --data_path=data/mini-interact/mini_interact_dev.jsonl \
  --debug \
  --limit=1 \
  --num_threads=1 \
  --verbose
```

Then run one real interactive sample:

```bash
uv run --env-file .env bash harness/interactive_text2sql/mini_interact/knowledge_based/mini_interact_agent/run_batch_mini_interact_experiments.sh \
  --data_path=data/mini-interact/mini_interact_dev.jsonl \
  --agent_models=gpt-6-luna \
  --user_model=gpt-6-luna \
  --budgets=6 \
  --limit=1 \
  --num_threads=1 \
  --max_turns=20 \
  --verbose
```

After the single-sample run succeeds, remove `--limit=1` and increase
`--num_threads` for a full evaluation. Multiple agent models and budgets can be
provided as comma-separated values, for example:

```bash
--agent_models=gpt-4.1,my-compatible-model --budgets=4,6,8
```

Use `--resume` together with the same `--base_output_dir` to continue an
interrupted run.

### 5. Output

Results, raw turn responses, logs, and metrics are saved under
`<repository-root>/outputs/batch_runs/<timestamp>/` unless
`--base_output_dir` is supplied.

The metrics file holds two records beside the authors' figures. Its `ledger` entry is the
run summary: the success rate, mean cost and reward, the count of format errors and how many of
them were actions sent to the wrong object, the reasons tasks ended early under `ended_by`
(`budget_depleted`, `format_errors`, `context_overflow` or `turn_limit`), and for the agent and
the simulator the calls, tokens and largest single prompt, which shows how close the run came to
the model's context limit. Its `settings` entry holds what the run used: both models, the
simulator's request settings and prompt version, the thinking setting sent to a local model, the
patience budget, the turn and reply-token limits, the git commit, and the task file's path and
SHA-256. Each task's own ledger is in its line of the results file.

A run only reads the databases, so every `<db>.sqlite` is unchanged afterwards and needs no
restoring from its template. An `execute()` or `submit()` that fails returns SQLite's error
message to the agent, and one that tries to write is refused.

# From Better SQL to Better Questions

Code for the paper *From Better SQL to Better Questions: Fine-Tuning and Reinforcement Learning for a 9B Interactive Text-to-SQL Agent* (Wardak, Abrol and Feng, New York University, 2026). The paper and its LaTeX source are in [`paper/`](paper/paper.pdf).

The repository holds the corrected BIRD-Interact harness every system ran on, the builder for the BIRD-Interactive task sets, the code that trained S3, S3.1, S4 and the KTO adapters, and the analyses behind each table and figure. Run outputs are not included, because each run record embeds the benchmark's reference SQL and test cases, which the BIRD-Interact license does not allow us to redistribute.

## Layout

| Folder | Contents | Paper |
| --- | --- | --- |
| `harness/interactive_text2sql` | The agent runner, cost ledger, SQLite grader, simulated user, systems registry, single-shot baselines, statistics and the RL episode loop. `mini_interact/.../HARNESS_CHANGES.md` and `EVALUATOR_CHANGES.md` list every change to the authors' runner and grader. | Sections 3 and 4.4, Appendices A and B |
| `data_builds` | Task-file and database digests, the mini-interact split search, and the visible-formula-hint check. The BIRD-Interactive generator itself is `harness/interactive_text2sql/bird_tasks.py` and `bird_layout.py`. | Section 3.2, Appendix C |
| `training/sft` | Teacher choice, judged selection of teacher turns, the S3 and S3.1 training sets, the LoRA trainer and the GGUF export. | Section 4.1, Appendix F |
| `training/grpo` | GRPO task selection, the verl job and agent loop configuration, and the reward-signal analysis. | Section 4.2, Appendix G |
| `training/kto` | Forked S3 episodes, the resampled questions, the forked-episode rows that KTO′'s training set draws on, the counterfactual labels for KTO-C0 and KTO-C1, and the KTO trainer and job. | Section 4.3, Appendix L |
| `analysis` | Failure causes and question classes, ambiguity labels and tables, asking counts, escaped quotes, matched-cost comparison, main tables, test actions and audit, recipe comparison and figures. | Sections 5 and 6 |
| `demo` | The replay page used in the recorded demo, the script that extracts one task's logged runs for it without the reference answer, and `hometown_decision_replay.html`, a single-file copy that opens without a server. | |
| `tests` | Tests for the harness and the training and analysis code. | |
| `ENVIRONMENT_FREEZE.md` | The simulator settings, server build, model and adapter hashes and task-file digests every final run was checked against. | Appendix I |
| `tools` | The data leak check that `uv run check` runs. | |
| `paper` | The paper as a PDF and its LaTeX source, which compiles with XeLaTeX (run it twice so cross-references resolve). | |

Each script's docstring gives the command that runs it. Analysis scripts take run folders as arguments; those folders come from the commands in the next section.

## Setup

The project uses Python 3.10, which matches the BIRD-Interact reference code, and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run check    # leak check, lint, format check and tests
```

The benchmark data is not distributed here. mini-interact comes from the BIRD-Interact authors, and BIRD from its authors. `data_builds` and `harness/interactive_text2sql/bird_tasks.py` rebuild the interactive task sets from those releases.

## Running a system

Every system in the paper is registered in `harness/interactive_text2sql/systems.py`. One command runs a system on a task file at the three patience levels, records the code version, task-file hash and settings, and refuses uncommitted changes:

```bash
uv run python -m interactive_text2sql.experiment run --system S3-interaction \
    --tasks data/bird/dev/bird_dev_sample100.jsonl --patience 0 6 14 --out runs/s3_sample
uv run python -m interactive_text2sql.stats compare runs/s3_sample/patience6 runs/s2_sample/patience6
```

The agent is Qwen3.5-9B served by llama.cpp on a local OpenAI-compatible endpoint, and the simulated user is OpenAI's gpt-6-luna. Set `OPENAI_API_KEY` for the simulator.

For local KTO evaluation, place the adapter directories at `outputs/adapters/kto-prime`, `outputs/adapters/kto-c0` and `outputs/adapters/kto-c1`. Serve each merged GGUF under the alias listed by `uv run python -m interactive_text2sql.experiment list`. These entries reproduce the local llama.cpp setup. The paper also reports KTO-prime's full-development evaluation on a separate vLLM server.

To audit the original frozen runs from this checkout, use `--commit fc52beccdabc15811ae4890973ebac95f452d14a` with [the audit command](analysis/test_audit/audit_runs.py) and supply the saved run, input digest and launch record for each system.

## Demo replay

The replay page reads a local JSON file generated from the evaluation logs. See `INTERACTIVE` and `single` in [the extractor](demo/extract_demo.py) for the expected log paths relative to the checkout. The extractor uses the KTO-C0 log for task metadata and the S0 and S0-oracle logs for the single-shot steps.

```sh
uv run python demo/extract_demo.py
uv run python -m http.server 8000 --bind 127.0.0.1 --directory demo
```

Open [the local replay](http://127.0.0.1:8000/) after starting the server. The generated JSON is ignored by Git.

[`demo/hometown_decision_replay.html`](demo/hometown_decision_replay.html) is the same replay with the data embedded and the report's title and authors, so it opens directly from disk. `uv run python demo/build_standalone.py` rebuilds it from `demo/index.html` and the extracted JSON, and `--logo` embeds a white logo PNG in the header.

## License

Our code is released under the MIT license in [LICENSE](LICENSE). The code under `harness/interactive_text2sql/mini_interact` is adapted from the BIRD-Interact authors' release, which is also MIT licensed, and keeps their notice in [LICENSES/BIRD-Interact-MIT.txt](LICENSES/BIRD-Interact-MIT.txt). The license covers this code only, not BIRD, BIRD-Interact or any model weights.

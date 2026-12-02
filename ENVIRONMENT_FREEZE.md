# Environment freeze

The final runs were checked against these records before they were reported. `analysis/test_audit/audit_runs.py` reads the tables below, so their row labels stay as they are.

## Simulated user

| Setting | Value |
| --- | --- |
| Model | `gpt-6-luna` |
| Reasoning effort, temperature | none, 0 |
| Mode, prompt | encoder-decoder, `v2` |
| Echo retry | one retry when the reply repeats the action label (`HARNESS_CHANGES.md`) |

Luna has no dated snapshot and returns no system fingerprint, so the paper names the model and the run dates.

## Agent model server

| Item | Value |
| --- | --- |
| llama.cpp | 0.4.1-dev, build 11028, commit `972d2313bc0bf0a45f634f77d95c9fb03aeab12c` |
| Server flags | `-ngl all -fa on -np 6 --kv-unified-per-slot 32768` |
| Base model | `Qwen3.5-9B-BF16.gguf`, SHA-256 `daebe40eeea7057c1cdf35ac56d13f507d8bf12171bbb7a6b6b0d3f05439159a` |
| S3-interaction | merged BF16 GGUF from `training/sft/build_s3_gguf.sh`, SHA-256 `21d88daa5f8cf5cd414e1faba91de0fb2820fc89697e175ece305c2fd89e8af1` |
| S3.1-interaction | merged BF16 GGUF from `training/sft/build_s3_gguf.sh`, SHA-256 `6958dbe866ede4c9d20792c856c3764a4cd6b50cf4c9c5e91e133e72e829e56e` |
| S4 | merged BF16 GGUF from `GGUF_PREFIX=s4 training/sft/build_s3_gguf.sh`, SHA-256 `3f8494bf2e4dbd973775304786036a1922708769a8c39e2868c2b52bd7ca0856` |

## Adapters

| System | Adapter | Adapter SHA-256 |
| --- | --- | --- |
| S3-interaction | LoRA adapter trained on the S3 interaction set | `f3856bb4d7c601c652f4562e13c6a7f215b0a7096c580baf9daa9f5f8e568395` |
| S3.1-interaction | LoRA adapter trained on the S3.1 set | `e106b44a5a7abfae640b64468f1807a2abdbaddca949f43719904a364a3621dc` |
| S4 | LoRA adapter after 48 GRPO steps from S3-interaction | `57ac6b28c85b6ec0d81b6b737a581765705154865e0fa17e30471abe889bf80d` |

## Task and database files

`database files` is one digest over the schema, column meanings, knowledge base and SQLite file of every database a task file uses, computed by `data_builds/data_digests.py`. The task files are not distributed here.

| Task file | Tasks | Databases | Task file SHA-256 | Database files digest |
| --- | --- | --- | --- | --- |
| `data/bird/dev/bird_dev_sample100.jsonl` | 100 | 10 | `0eda05bd8158a1c78b4c8197f0b1162067841591df478cf743aa813ca82e9cd9` | `f65f8651d8308e281c09548e3bf1a88a5f0af535ead0bb4346ab8fa4c59cf81b` |
| `data/bird/dev/bird_dev_tasks.jsonl` | 1,532 | 11 | `b6d4a6b69d8575112c55c7eb1473aea020fe0a2a300cb55401b833847efacbb3` | `69601146f63b36955aaaaa688aa7a638ee2e6ce4eecffe49d5eaf48985fa8f22` |
| `data/bird/train/bird_train_tasks.jsonl` | 5,993 | 67 | `22e5b285a4eb9b122cbd5b0ec4801c24c52bc31f4139121a04e1eec9e78568bc` | `940757707c1214c0d86fe8d4e2f5f691e72bfaf04afc7b8fe43e0587370d9ad7` |
| `data/mini-interact/mini_interact_dev.jsonl` | 80 | 8 | `850064bc37757f99a35fc5d723459396028eb113b6043cad74d760c20839a04f` | `d928050e0869b17c29481c30ec3f66f1592560971913edc12aabec6f91da6e25` |
| `data/mini-interact/mini_interact_test.jsonl` | 220 | 18 | `19cc1cbb530fdd22b27c901d80458e35c95c5c50ebc6a4064d02b8f07c2d6fd1` | `f89d843eab2dfff7787711c48db30610b5c417dc4e7dd590556b76e82c7c5d7a` |

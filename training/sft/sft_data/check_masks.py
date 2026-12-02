"""Check the student training mask and decoded target for every S3 training example with verl's SFT dataset."""

import json
import sys
from pathlib import Path

from verl.utils import hf_processor, hf_tokenizer
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset

model, parquet, source = sys.argv[1:]
tok = hf_tokenizer(model)
config = dict(
    max_length=32768,
    truncation="error",
    pad_mode="no_padding",
    messages_key="messages",
    apply_chat_template_kwargs={"enable_thinking": False},
    enable_thinking_default=False,
    ignore_input_ids_mismatch=False,
)
data = MultiTurnSFTDataset(
    parquet_files=parquet,
    tokenizer=tok,
    config=config,
    processor=hf_processor(model),
    max_samples=-1,
)
rows = [json.loads(line) for line in Path(source).read_text().splitlines()]
assert len(data) == len(rows), "Preparation dropped examples; inspect lengths before training"
for i, row in enumerate(rows):
    item = data[i]
    ids, mask = item["input_ids"], item["loss_mask"]
    reply = row["messages"][-1]["content"]
    text = tok.decode(ids[mask == 1].tolist(), clean_up_tokenization_spaces=False)
    prompt = tok.decode(ids[mask == 0].tolist(), clean_up_tokenization_spaces=False)
    expected = tok.apply_chat_template(
        row["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    assert mask.tolist() == sorted(mask.tolist()) and set(mask.tolist()) == {0, 1}, (i, "mask runs")
    assert prompt == expected, (i, "generation prompt mismatch")
    assert text.removesuffix("\n").removesuffix("<|im_end|>") == reply, (i, "reply mismatch")
print("Verified student masks and exact replies:", len(rows))

"""
Dataset loader for English2MMD-7b.

Expected JSONL format:
  {"instruction": "...", "output": "```mermaid\n...\n```"}

The loader formats each sample into a Qwen2.5 chat template:
  <|im_start|>system
  {SYSTEM_PROMPT}
  <|im_end|>
  <|im_start|>user
  {instruction}
  <|im_end|>
  <|im_start|>assistant
  {output}<|im_end|>
"""

import json
from pathlib import Path
from typing import Optional

from datasets import Dataset
from transformers import PreTrainedTokenizer

from config import SYSTEM_PROMPT


def _load_jsonl(path: Path, max_samples: Optional[int] = None) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _format_chat(record: dict) -> str:
    """Format a single sample into Qwen2.5 chat template."""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{record['instruction']}<|im_end|>\n"
        f"<|im_start|>assistant\n{record['output']}<|im_end|>"
    )


def _tokenize(sample: dict, tokenizer: PreTrainedTokenizer, max_length: int) -> dict:
    tokens = tokenizer(
        sample["text"],
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors=None,
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens


def load_dataset(
    data_dir: str,
    train_file: str,
    eval_file: str,
    tokenizer: PreTrainedTokenizer,
    max_seq_length: int,
    max_samples: Optional[int] = None,
) -> tuple[Dataset, Dataset]:
    base = Path(data_dir)

    raw_train = _load_jsonl(base / train_file, max_samples)
    raw_eval  = _load_jsonl(base / eval_file,  max_samples)

    def to_dataset(records: list[dict]) -> Dataset:
        texts = [_format_chat(r) for r in records]
        ds = Dataset.from_dict({"text": texts})
        return ds.map(
            lambda s: _tokenize(s, tokenizer, max_seq_length),
            remove_columns=["text"],
            batched=False,
        )

    return to_dataset(raw_train), to_dataset(raw_eval)

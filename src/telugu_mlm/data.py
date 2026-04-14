from __future__ import annotations

from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset


def read_text_lines(path: str | Path) -> list[str]:
    with open(path, "r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle.readlines()]
    return [line for line in lines if line]


def build_text_dataset(path: str | Path, validation_split_ratio: float, seed: int) -> DatasetDict:
    data_path = str(path)
    if data_path.startswith("s3://"):
        loaded = load_dataset("text", data_files={"train": data_path})
        dataset = loaded["train"]
    else:
        lines = read_text_lines(path)
        dataset = Dataset.from_dict({"text": lines})
    split = dataset.train_test_split(test_size=validation_split_ratio, seed=seed)
    return DatasetDict(train=split["train"], validation=split["test"])


def chunk_tokens(batch: dict, tokenizer, max_sequence_length: int) -> dict:
    tokenized = tokenizer(
        batch["text"],
        truncation=True,
        max_length=max_sequence_length,
        padding="max_length",
        return_special_tokens_mask=True,
    )
    return tokenized

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TrainingConfig:
    output_dir: str
    num_train_epochs: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    logging_steps: int
    eval_steps: int
    save_steps: int
    save_total_limit: int
    fp16: bool


@dataclass
class AWSConfig:
    region: str
    role_arn: str
    s3_bucket: str
    s3_prefix: str
    instance_type: str
    dependencies_file: str


@dataclass
class ExperimentConfig:
    experiment_name: str
    base_model_name: str
    train_file: str
    validation_split_ratio: float
    max_sequence_length: int
    mlm_probability: float
    seed: int
    training: TrainingConfig
    aws: AWSConfig


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_config(path: str | Path) -> ExperimentConfig:
    raw = _load_yaml(path)
    return parse_config(raw)


def parse_config(raw: dict[str, Any]) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name=raw["experiment_name"],
        base_model_name=raw["base_model_name"],
        train_file=raw["train_file"],
        validation_split_ratio=raw["validation_split_ratio"],
        max_sequence_length=raw["max_sequence_length"],
        mlm_probability=raw["mlm_probability"],
        seed=raw["seed"],
        training=TrainingConfig(**raw["training"]),
        aws=AWSConfig(**raw["aws"]),
    )

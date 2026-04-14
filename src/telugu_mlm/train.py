from __future__ import annotations

from pathlib import Path

import torch
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

from telugu_mlm.config import ExperimentConfig
from telugu_mlm.data import build_text_dataset, chunk_tokens
from telugu_mlm.evaluate import summarize_eval_metrics


def build_training_arguments(config: ExperimentConfig) -> TrainingArguments:
    training = config.training
    return TrainingArguments(
        output_dir=training.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=training.num_train_epochs,
        per_device_train_batch_size=training.per_device_train_batch_size,
        per_device_eval_batch_size=training.per_device_eval_batch_size,
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        warmup_ratio=training.warmup_ratio,
        logging_steps=training.logging_steps,
        evaluation_strategy="steps",
        eval_steps=training.eval_steps,
        save_steps=training.save_steps,
        save_total_limit=training.save_total_limit,
        fp16=training.fp16,
        report_to="none",
        load_best_model_at_end=False,
        seed=config.seed,
    )


def run_training(config: ExperimentConfig) -> dict:
    set_seed(config.seed)

    dataset = build_text_dataset(
        path=config.train_file,
        validation_split_ratio=config.validation_split_ratio,
        seed=config.seed,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.base_model_name)
    tokenized = dataset.map(
        lambda batch: chunk_tokens(batch, tokenizer, config.max_sequence_length),
        batched=True,
        remove_columns=["text"],
    )

    model = AutoModelForMaskedLM.from_pretrained(config.base_model_name)
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=config.mlm_probability,
    )
    args = build_training_arguments(config)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=collator,
        tokenizer=tokenizer,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    summary = summarize_eval_metrics(eval_metrics)

    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    return {
        "train_metrics": train_result.metrics,
        "eval_metrics": summary,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "output_dir": str(output_dir),
    }

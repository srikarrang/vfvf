from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from telugu_mlm.config import load_config
from telugu_mlm.data import build_text_dataset, chunk_tokens
from telugu_mlm.evaluate import summarize_eval_metrics

from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark a trained Telugu MLM checkpoint.")
    parser.add_argument("--config", required=True, help="Path to the YAML configuration file.")
    parser.add_argument("--checkpoint", required=True, help="Path or HF id for the checkpoint to evaluate.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset = build_text_dataset(
        path=config.train_file,
        validation_split_ratio=config.validation_split_ratio,
        seed=config.seed,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    tokenized = dataset.map(
        lambda batch: chunk_tokens(batch, tokenizer, config.max_sequence_length),
        batched=True,
        remove_columns=["text"],
    )
    model = AutoModelForMaskedLM.from_pretrained(args.checkpoint)
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=config.mlm_probability,
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir="outputs/benchmark", report_to="none"),
        eval_dataset=tokenized["validation"],
        data_collator=collator,
        tokenizer=tokenizer,
    )
    summary = summarize_eval_metrics(trainer.evaluate())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

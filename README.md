# Telugu MLM Fine-Tuning on AWS SageMaker

This project fine-tunes a multilingual masked language model (MLM) for Telugu using Hugging Face Transformers and AWS SageMaker.

It is designed to reflect a realistic ML engineering workflow:

- Telugu text is collected, cleaned, and chunked for MLM training.
- Data can be uploaded to Amazon S3 for durable storage and training inputs.
- A SageMaker remote function launches scalable training on managed infrastructure.
- The model is evaluated on token-level MLM metrics such as loss and perplexity.

## What This Project Does

The goal is to adapt an existing multilingual encoder model such as `xlm-roberta-base` to Telugu text so it captures Telugu language patterns more effectively. This improves the model's usefulness for downstream Telugu NLP tasks such as classification, retrieval, and feature extraction.

At a high level:

1. Load raw Telugu text data from local files.
2. Normalize and tokenize the text with a pretrained Hugging Face tokenizer.
3. Create masked language modeling training examples.
4. Train on SageMaker using Hugging Face `Trainer`.
5. Save model artifacts locally or to S3.
6. Benchmark the resulting model on a held-out validation split.

## Repository Layout

```text
.
|-- configs/
|   `-- telugu_mlm_config.yaml
|-- data/
|   `-- sample_telugu.txt
|-- notebooks/
|   `-- project_overview.md
|-- scripts/
|   |-- benchmark_checkpoint.py
|   `-- launch_remote_training.py
|   `-- run_local_training.py
|-- src/
|   `-- telugu_mlm/
|       |-- __init__.py
|       |-- config.py
|       |-- data.py
|       |-- evaluate.py
|       |-- s3_utils.py
|       |-- sagemaker_remote.py
|       |-- train.py
|       `-- utils.py
|-- .gitignore
|-- requirements.txt
`-- setup.cfg
```

## Core Technologies

- Hugging Face Transformers for tokenization, data collators, model loading, and training.
- Hugging Face Datasets for efficient preprocessing pipelines.
- AWS SageMaker for remote managed training.
- Amazon S3 for dataset and artifact storage.
- PyYAML for simple experiment configuration.

## Quick Start

### 1. Create a Python environment

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure AWS credentials

Make sure your AWS credentials and region are available to `boto3` and SageMaker.

Examples:

- `aws configure`
- environment variables such as `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_DEFAULT_REGION`
- an attached IAM role if running from a SageMaker notebook or AWS-managed environment

### 3. Update the experiment config

Edit [`configs/telugu_mlm_config.yaml`](/C:/Users/Srikar1/OneDrive/Documents/New%20project/configs/telugu_mlm_config.yaml) with:

- your local text data path
- your S3 bucket
- your AWS IAM role ARN
- your desired model checkpoint and training settings

### 4. Launch remote training

```powershell
python scripts/launch_remote_training.py --config configs/telugu_mlm_config.yaml
```

### 5. Run a local smoke test

```powershell
python scripts/run_local_training.py --config configs/telugu_mlm_config.yaml
```

### 6. Benchmark a trained checkpoint

```powershell
python scripts/benchmark_checkpoint.py --config configs/telugu_mlm_config.yaml --checkpoint artifacts/telugu-mlm-xlmr
```

## Example Resume Bullets

- Fine-tuned a multilingual masked language model for Telugu using Hugging Face Transformers on AWS SageMaker.
- Built S3-backed data ingestion and SageMaker remote training workflows for scalable model experimentation.
- Benchmarked MLM performance on Telugu corpora and documented reproducible training configurations for team collaboration.

## What To Say In An Interview

- You started from a multilingual pretrained model instead of training from scratch.
- You used masked language modeling to adapt the model to Telugu syntax and vocabulary patterns.
- You used SageMaker because remote training is easier to scale, track, and reproduce than training locally.
- You stored raw data and model artifacts in S3 so training jobs could access them reliably.
- You evaluated the model using validation loss and perplexity to compare runs.

## Notes

- The sample data included here is only for scaffolding and smoke testing.
- Real training quality depends heavily on corpus size, text cleanliness, and domain fit.
- This repo is structured to be interview-ready and extendable into a fuller research project.

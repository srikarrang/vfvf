from __future__ import annotations

from pathlib import Path

import boto3


def upload_file_to_s3(local_path: str | Path, bucket: str, key: str) -> str:
    client = boto3.client("s3")
    client.upload_file(str(local_path), bucket, key)
    return f"s3://{bucket}/{key}"


def upload_training_corpus(local_path: str | Path, bucket: str, prefix: str) -> str:
    filename = Path(local_path).name
    key = f"{prefix.rstrip('/')}/data/{filename}"
    return upload_file_to_s3(local_path, bucket, key)

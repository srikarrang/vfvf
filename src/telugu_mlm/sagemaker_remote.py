from __future__ import annotations

from dataclasses import asdict

import boto3
import sagemaker
from sagemaker.remote_function import remote
import yaml

from telugu_mlm.config import ExperimentConfig, parse_config
from telugu_mlm.s3_utils import upload_training_corpus
from telugu_mlm.train import run_training
from telugu_mlm.utils import ensure_local_file


def launch_remote_training(config: ExperimentConfig) -> dict:
    ensure_local_file(config.train_file)

    uploaded_corpus_uri = upload_training_corpus(
        local_path=config.train_file,
        bucket=config.aws.s3_bucket,
        prefix=config.aws.s3_prefix,
    )

    boto_session = boto3.Session(region_name=config.aws.region)
    sagemaker_session = sagemaker.Session(boto_session=boto_session)
    remote_payload = asdict(config)
    remote_payload["train_file"] = uploaded_corpus_uri

    @remote(
        role=config.aws.role_arn,
        instance_type=config.aws.instance_type,
        dependencies=config.aws.dependencies_file,
        sagemaker_session=sagemaker_session,
    )
    def remote_train(payload: dict) -> dict:
        remote_config = parse_config(payload)
        return run_training(remote_config)

    result = remote_train(remote_payload)
    return {
        "training_job_result": result,
        "training_data_s3_uri": uploaded_corpus_uri,
        "instance_type": config.aws.instance_type,
        "resolved_config": yaml.safe_dump(remote_payload, sort_keys=False),
    }

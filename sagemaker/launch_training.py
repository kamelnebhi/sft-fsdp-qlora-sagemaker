"""Launch a multi-GPU FSDP + QLoRA fine-tuning job on Amazon SageMaker.

Steps:
  1. Load a conversational dataset (Hugging Face Hub id or local JSONL files with a
     ``messages`` column) and split it into train / test.
  2. Upload both splits and the TRL YAML config to S3.
  3. Start a SageMaker training job with the Hugging Face estimator, running
     ``scripts/run_fsdp_qlora.py`` under ``torchrun``.

Adapted from Philipp Schmid's tutorial "Fine-tune Llama 3 with PyTorch FSDP and Q-Lora
on Amazon SageMaker" (https://github.com/philschmid/llm-sagemaker-sample, Apache-2.0).

Required environment variables (see .env.example):
    SAGEMAKER_ROLE_ARN   IAM role assumed by the training job
    AWS_REGION           e.g. us-east-1
    HF_TOKEN             Hugging Face token (gated Llama weights)
Optional:
    S3_BUCKET            defaults to the SageMaker session default bucket
    S3_PREFIX            defaults to "sft-fsdp-qlora"

Usage:
    python sagemaker/launch_training.py --config configs/llama3_8b_instruct_fsdp_qlora.yaml
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import boto3
import sagemaker
from datasets import DatasetDict, load_dataset
from sagemaker.huggingface import HuggingFace
from sagemaker.s3 import S3Uploader

REPO_ROOT = Path(__file__).resolve().parents[1]


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Missing required environment variable: {name} (see .env.example)")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs/llama3_8b_instruct_fsdp_qlora.yaml"))
    parser.add_argument("--dataset-id", default=os.environ.get("DATASET_ID", "HuggingFaceH4/no_robots"))
    parser.add_argument("--train-file", default=None, help="Local JSONL (messages format); overrides --dataset-id.")
    parser.add_argument("--test-file", default=None)
    parser.add_argument("--test-size", type=float, default=0.05, help="Used when no test split is available.")
    parser.add_argument("--instance-type", default="ml.g5.12xlarge",
                        help="8B: ml.g5.12xlarge (4x A10G). 70B: ml.p4d.24xlarge or ml.g5.48xlarge.")
    parser.add_argument("--instance-count", type=int, default=1)
    parser.add_argument("--job-name", default="llama3-8b-fsdp-qlora")
    parser.add_argument("--no-wait", action="store_true", help="Return immediately after submitting the job.")
    return parser.parse_args()


def load_conversations(args: argparse.Namespace) -> DatasetDict:
    if args.train_file:
        files = {"train": args.train_file}
        if args.test_file:
            files["test"] = args.test_file
        raw = load_dataset("json", data_files=files)
    else:
        raw = load_dataset(args.dataset_id)

    if "test" not in raw:
        raw = raw["train"].train_test_split(test_size=args.test_size, seed=42)
    # Only the "messages" column is needed by the training script.
    return DatasetDict({split: raw[split].select_columns(["messages"]) for split in ("train", "test")})


def main() -> None:
    args = parse_args()
    region = require_env("AWS_REGION")
    role = require_env("SAGEMAKER_ROLE_ARN")
    hf_token = require_env("HF_TOKEN")

    boto_session = boto3.Session(region_name=region)
    sm_session = sagemaker.Session(boto_session=boto_session)
    bucket = os.environ.get("S3_BUCKET") or sm_session.default_bucket()
    prefix = os.environ.get("S3_PREFIX", "sft-fsdp-qlora").strip("/")
    input_path = f"s3://{bucket}/{prefix}"

    # 1-2. Prepare the dataset and upload it (datasets writes to S3 via fsspec/s3fs).
    dataset = load_conversations(args)
    print(dataset)
    train_s3 = f"{input_path}/train/dataset.json"
    test_s3 = f"{input_path}/test/dataset.json"
    dataset["train"].to_json(train_s3, orient="records")
    dataset["test"].to_json(test_s3, orient="records")
    config_s3 = S3Uploader.upload(local_path=args.config, desired_s3_uri=f"{input_path}/config",
                                  sagemaker_session=sm_session)
    print(f"Uploaded train={train_s3}\n         test={test_s3}\n       config={config_s3}")

    # 3. Configure and start the training job.
    config_name = Path(args.config).name
    estimator = HuggingFace(
        entry_point="run_fsdp_qlora.py",
        source_dir=str(REPO_ROOT / "sagemaker/scripts"),  # includes requirements.txt for the container
        instance_type=args.instance_type,
        instance_count=args.instance_count,
        max_run=2 * 24 * 60 * 60,  # 2 days
        base_job_name=args.job_name,
        role=role,
        sagemaker_session=sm_session,
        volume_size=300,
        transformers_version="4.36.0",
        pytorch_version="2.1.0",
        py_version="py310",
        hyperparameters={"config": f"/opt/ml/input/data/config/{config_name}"},
        disable_output_compression=True,
        distribution={"torch_distributed": {"enabled": True}},  # launches torchrun
        environment={
            "HUGGINGFACE_HUB_CACHE": "/tmp/.cache",
            "HF_TOKEN": hf_token,
            "ACCELERATE_USE_FSDP": "1",
            "FSDP_CPU_RAM_EFFICIENT_LOADING": "1",
        },
    )
    estimator.fit({"train": train_s3, "test": test_s3, "config": config_s3}, wait=not args.no_wait)
    if not args.no_wait:
        print(f"Merged model artifacts: {estimator.model_data}")


if __name__ == "__main__":
    main()

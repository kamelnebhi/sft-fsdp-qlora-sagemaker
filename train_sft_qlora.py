"""Supervised fine-tuning (SFT) of an instruction-tuned LLM with QLoRA on a single GPU.

The base model is loaded in 4-bit NF4 precision (bitsandbytes), LoRA adapters are
attached to the attention projections (PEFT), and training is done with TRL's
``SFTTrainer`` using the model's own chat template and sequence packing.

Data must be in the conversational "messages" format:
    {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}, ...]}

Usage:
    python train_sft_qlora.py --config configs/sft_qlora_llama3_8b.yaml
    python train_sft_qlora.py --config configs/sft_qlora_llama3_8b.yaml \
        --train-file data/ellipse_sft/train.jsonl --test-file data/ellipse_sft/test.jsonl
"""

from __future__ import annotations

import argparse
import os
import random
from multiprocessing import cpu_count

import torch
import yaml
from datasets import DatasetDict, load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML file with model / LoRA / training settings.")
    parser.add_argument("--dataset-id", default=os.environ.get("DATASET_ID"),
                        help="Hugging Face dataset id (overrides the config). Env: DATASET_ID.")
    parser.add_argument("--train-file", default=None, help="Local JSONL file in messages format.")
    parser.add_argument("--test-file", default=None, help="Local JSONL file in messages format.")
    parser.add_argument("--output-dir", default=None, help="Overrides training.output_dir from the config.")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data(cfg: dict, args: argparse.Namespace) -> DatasetDict:
    """Load either local JSONL files or a dataset from the Hugging Face Hub."""
    data_cfg = cfg["data"]
    if args.train_file:
        files = {"train": args.train_file}
        if args.test_file:
            files["test"] = args.test_file
        raw = load_dataset("json", data_files=files)
    else:
        raw = load_dataset(args.dataset_id or data_cfg["dataset_id"])

    train = raw[data_cfg.get("train_split", "train")]
    test_split = data_cfg.get("test_split", "test")
    if test_split in raw:
        test = raw[test_split]
    else:
        split = train.train_test_split(test_size=data_cfg.get("test_size", 0.05), seed=cfg["training"]["seed"])
        train, test = split["train"], split["test"]

    # Optional sub-sampling for quick experiments.
    if data_cfg.get("max_train_samples"):
        train = train.shuffle(seed=cfg["training"]["seed"]).select(range(min(data_cfg["max_train_samples"], len(train))))
    if data_cfg.get("max_test_samples"):
        test = test.select(range(min(data_cfg["max_test_samples"], len(test))))
    return DatasetDict({"train": train, "test": test})


def build_tokenizer(model_id: str, max_length: int):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Base / instruct models often have no pad token; reuse EOS for padding.
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    # Some tokenizers report a huge "infinite" max length.
    if tokenizer.model_max_length > 100_000:
        tokenizer.model_max_length = max_length
    return tokenizer


def apply_chat_template(example: dict, tokenizer) -> dict:
    """Render a list of messages into a single training string."""
    messages = example["messages"]
    if messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": ""})
    example["text"] = tokenizer.apply_chat_template(messages, tokenize=False)
    return example


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    model_id = cfg["model"]["model_id"]
    max_seq_length = cfg["model"]["max_seq_length"]

    dataset = load_data(cfg, args)
    tokenizer = build_tokenizer(model_id, max_seq_length)

    columns = list(dataset["train"].features)
    dataset = dataset.map(
        apply_chat_template,
        num_proc=max(1, min(8, cpu_count())),
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=columns,
        desc="Applying chat template",
    )
    for index in random.sample(range(len(dataset["train"])), k=min(2, len(dataset["train"]))):
        print(f"--- Sample {index} ---\n{dataset['train'][index]['text']}\n")

    # 4-bit NF4 quantization of the frozen base model (QLoRA).
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    device_map = {"": torch.cuda.current_device()} if torch.cuda.is_available() else None
    # Plain (JSON-serialisable) values: SFTConfig stores these kwargs and logs them.
    model_kwargs = dict(
        torch_dtype="bfloat16",
        use_cache=False,  # Incompatible with gradient checkpointing.
        device_map=device_map,
        quantization_config=quant_config.to_dict(),
    )

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_cfg["target_modules"],
    )

    train_cfg = dict(cfg["training"])
    if args.output_dir:
        train_cfg["output_dir"] = args.output_dir
    report_to = "wandb" if os.environ.get("WANDB_PROJECT") else "none"

    training_args = SFTConfig(
        **train_cfg,
        report_to=report_to,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataset_text_field="text",
        max_seq_length=min(max_seq_length, tokenizer.model_max_length),
        packing=True,
        model_init_kwargs=model_kwargs,
    )

    trainer = SFTTrainer(
        model=model_id,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        tokenizer=tokenizer,
        peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()

    train_result = trainer.train()
    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset["train"])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)

    trainer.save_state()
    trainer.save_model(training_args.output_dir)  # Saves the LoRA adapter only.
    tokenizer.save_pretrained(training_args.output_dir)
    print(f"Adapter saved to {training_args.output_dir}")


if __name__ == "__main__":
    main()

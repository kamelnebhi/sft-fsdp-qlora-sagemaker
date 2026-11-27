# Adapted from philschmid/llm-sagemaker-sample (scripts/fsdp/run_fsdp_qlora.py)
# https://github.com/philschmid/llm-sagemaker-sample
# Original work Copyright Philipp Schmid, licensed under the Apache License, Version 2.0
# (see LICENSE-APACHE-2.0 at the repository root).
# Modifications: removed unused imports and commented-out template, added docstrings,
# made the merged-model output directory configurable.
"""Multi-GPU QLoRA fine-tuning with PyTorch FSDP, intended to run inside a SageMaker
training job (launched by ``sagemaker/launch_training.py``) or locally with torchrun:

    ACCELERATE_USE_FSDP=1 FSDP_CPU_RAM_EFFICIENT_LOADING=1 \
    torchrun --nproc_per_node=4 sagemaker/scripts/run_fsdp_qlora.py \
        --config configs/llama3_8b_instruct_fsdp_qlora.yaml

Each dataset channel directory must contain a ``dataset.json`` file (JSON lines) with
a ``messages`` column.
"""

import os
import random
from dataclasses import dataclass, field

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    set_seed,
)
from trl import SFTTrainer
from trl.commands.cli_utils import TrlParser

# Llama 3 instruct chat template. Because it introduces special header tokens in the
# training text, ``lm_head`` and ``embed_tokens`` are added to ``modules_to_save``.
LLAMA_3_CHAT_TEMPLATE = (
    "{% set loop_messages = messages %}"
    "{% for message in loop_messages %}"
    "{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'"
    "+ message['content'] | trim + '<|eot_id|>' %}"
    "{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}"
    "{{ content }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"
)


@dataclass
class ScriptArguments:
    train_dataset_path: str = field(
        default=None,
        metadata={"help": "Directory containing dataset.json, e.g. /opt/ml/input/data/train/"},
    )
    test_dataset_path: str = field(
        default=None,
        metadata={"help": "Directory containing dataset.json, e.g. /opt/ml/input/data/test/"},
    )
    model_id: str = field(default=None, metadata={"help": "Hugging Face model id to fine-tune."})
    max_seq_length: int = field(default=512, metadata={"help": "Maximum sequence length for SFTTrainer."})
    merged_output_dir: str = field(
        default="/opt/ml/model",
        metadata={"help": "Where to write the merged (base + adapter) model. SageMaker uploads /opt/ml/model."},
    )


def merge_and_save_model(model_id: str, adapter_dir: str, output_dir: str) -> None:
    """Merge the LoRA adapter into the full-precision base model and save it."""
    from peft import PeftModel

    print("Loading the base model and adapter for merging (this can take a while).")
    base_model = AutoModelForCausalLM.from_pretrained(model_id, low_cpu_mem_usage=True)
    peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
    model = peft_model.merge_and_unload()

    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving the merged model to {output_dir}")
    model.save_pretrained(output_dir, safe_serialization=True)
    base_model.config.save_pretrained(output_dir)


def training_function(script_args: ScriptArguments, training_args: TrainingArguments) -> None:
    # ---------------------------------------------------------------- Dataset
    train_dataset = load_dataset(
        "json",
        data_files=os.path.join(script_args.train_dataset_path, "dataset.json"),
        split="train",
    )
    test_dataset = load_dataset(
        "json",
        data_files=os.path.join(script_args.test_dataset_path, "dataset.json"),
        split="train",
    )

    # ------------------------------------------------------ Model & tokenizer
    tokenizer = AutoTokenizer.from_pretrained(script_args.model_id, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = LLAMA_3_CHAT_TEMPLATE

    def template_dataset(examples):
        return {"text": tokenizer.apply_chat_template(examples["messages"], tokenize=False)}

    train_dataset = train_dataset.map(template_dataset, remove_columns=["messages"])
    test_dataset = test_dataset.map(template_dataset, remove_columns=["messages"])

    # Print a couple of rendered samples on the main process only.
    if training_args.distributed_state.is_main_process:
        for index in random.sample(range(len(train_dataset)), 2):
            print(train_dataset[index]["text"])
    training_args.distributed_state.wait_for_everyone()

    torch_dtype = torch.bfloat16
    quant_storage_dtype = torch.bfloat16  # Must match torch_dtype for FSDP sharding of 4-bit weights.

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch_dtype,
        bnb_4bit_quant_storage=quant_storage_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        script_args.model_id,
        quantization_config=quantization_config,
        attn_implementation="flash_attention_2",
        torch_dtype=quant_storage_dtype,
        use_cache=not training_args.gradient_checkpointing,
    )
    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # ------------------------------------------------------------------ PEFT
    # LoRA settings follow the QLoRA paper and Sebastian Raschka's LoRA experiments.
    peft_config = LoraConfig(
        lora_alpha=32,
        lora_dropout=0.05,
        r=16,
        bias="none",
        target_modules=["up_proj", "down_proj", "gate_proj", "k_proj", "q_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
        modules_to_save=["lm_head", "embed_tokens"],  # Needed for the Llama 3 instruct template tokens.
    )

    # -------------------------------------------------------------- Training
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        dataset_text_field="text",
        eval_dataset=test_dataset,
        peft_config=peft_config,
        max_seq_length=script_args.max_seq_length,
        tokenizer=tokenizer,
        packing=True,
        dataset_kwargs={
            "add_special_tokens": False,  # The template already adds special tokens.
            "append_concat_token": False,  # No extra separator token between packed samples.
        },
    )
    if trainer.accelerator.is_main_process:
        trainer.model.print_trainable_parameters()
    if trainer.is_fsdp_enabled:
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)

    # ------------------------------------------------- Save adapter and merge
    if trainer.is_fsdp_enabled:
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.save_model()

    del model
    del trainer
    torch.cuda.empty_cache()

    if training_args.distributed_state.is_main_process:
        merge_and_save_model(script_args.model_id, training_args.output_dir, script_args.merged_output_dir)
        tokenizer.save_pretrained(script_args.merged_output_dir)
    training_args.distributed_state.wait_for_everyone()


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, TrainingArguments))
    script_args, training_args = parser.parse_args_and_config()

    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": True}
    set_seed(training_args.seed)

    training_function(script_args, training_args)

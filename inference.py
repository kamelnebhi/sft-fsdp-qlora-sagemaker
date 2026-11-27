"""Chat with a QLoRA adapter produced by ``train_sft_qlora.py``.

Usage:
    python inference.py --adapter-dir model_saved/llama3.1-8b-sft-qlora \
        --prompt "Write a haiku about gradient checkpointing."
"""

from __future__ import annotations

import argparse

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer, BitsAndBytesConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter-dir", required=True, help="Directory containing the saved LoRA adapter.")
    parser.add_argument("--prompt", required=True, help="User message.")
    parser.add_argument("--system", default="", help="Optional system message.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)
    model = AutoPeftModelForCausalLM.from_pretrained(
        args.adapter_dir,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16),
        device_map="auto",
    )
    model.eval()

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})

    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature,
            top_p=args.top_p,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    # Only decode the newly generated tokens.
    print(tokenizer.decode(output[0, input_ids.shape[-1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()

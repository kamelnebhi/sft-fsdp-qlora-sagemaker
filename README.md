# sft-fsdp-qlora-sagemaker

Supervised fine-tuning (SFT) of Llama 3 / 3.1 instruction models with **QLoRA**, in two ways:

| Recipe | Hardware | Entry point |
|---|---|---|
| Local, single GPU | 1x 24 GB GPU | `train_sft_qlora.py` |
| Distributed, **PyTorch FSDP + QLoRA** | Amazon SageMaker, e.g. `ml.g5.12xlarge` (4x A10G) for 8B, `ml.p4d.24xlarge` for 70B | `sagemaker/launch_training.py` → `sagemaker/scripts/run_fsdp_qlora.py` |

## Problem

Full fine-tuning an 8B model takes more than 100 GB of GPU memory (weights, gradients and Adam states), and a 70B model needs a multi-node cluster. The goal here is to adapt open instruction models to a new conversational task on hardware that is affordable and easy to get.

## Approach

- **QLoRA**: the frozen base model is loaded in 4-bit NF4 with double quantization (bitsandbytes). Only low-rank adapters (PEFT LoRA) are trained, in bf16.
- **Chat templates**: every conversation (`messages` column) is rendered with the model's chat template before training. See `notebooks/chat_templates.ipynb` for a walkthrough.
- **Packing**: short samples are concatenated into full-length sequences (TRL `SFTTrainer`), so no compute is spent on padding.
- **FSDP + QLoRA** (SageMaker recipe): the 4-bit weights are stored as bf16 (`bnb_4bit_quant_storage`), so FSDP can shard them across GPUs. Other features: CPU offload, Flash Attention 2, gradient checkpointing, and a final merge of the adapter into the base model so it can be deployed directly.
- The launcher uploads data and config to S3 and starts a Hugging Face estimator with `torchrun` (`torch_distributed`).

```
.
├── train_sft_qlora.py                    # local single-GPU QLoRA SFT (TRL SFTTrainer)
├── inference.py                          # chat with a trained adapter
├── configs/
│   ├── sft_qlora_llama3_8b.yaml          # local recipe hyper-parameters
│   └── llama3_8b_instruct_fsdp_qlora.yaml# FSDP recipe (TrlParser config)
├── sagemaker/
│   ├── launch_training.py                # prepares data, uploads to S3, starts the job
│   └── scripts/                          # source_dir shipped to the training container
│       ├── run_fsdp_qlora.py
│       └── requirements.txt
├── scripts/prepare_ellipse_sft.py        # optional: essay-scoring SFT data from ELLIPSE
└── notebooks/chat_templates.ipynb        # educational: how chat templates work
```

## Data

The default is [`HuggingFaceH4/no_robots`](https://huggingface.co/datasets/HuggingFaceH4/no_robots): 10k human-written instruction/response conversations (CC BY-NC 4.0). Any dataset with a `messages` column works. Use `--dataset-id`, or `--train-file/--test-file` for local JSONL.

**Optional domain task: essay scoring.** `scripts/prepare_ellipse_sft.py` turns the public [ELLIPSE corpus](https://github.com/scrosseye/ELLIPSE-Corpus) (CC BY 4.0, about 6.5k learner essays with analytic scores) into a chat task: "score the grammar of this essay from 1.0 to 5.0". The system prompt uses the ELLIPSE rubric descriptors.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in HF_TOKEN (and the AWS values for SageMaker)
set -a && source .env && set +a
```

**Local QLoRA (single GPU)**

```bash
python train_sft_qlora.py --config configs/sft_qlora_llama3_8b.yaml
python inference.py --adapter-dir model_saved/llama3.1-8b-sft-qlora --prompt "Explain QLoRA in two sentences."
```

Essay-scoring variant:

```bash
# download ELLIPSE_Final_github_train.csv into data/ first
python scripts/prepare_ellipse_sft.py --csv data/ELLIPSE_Final_github_train.csv --output-dir data/ellipse_sft
python train_sft_qlora.py --config configs/sft_qlora_llama3_8b.yaml \
  --train-file data/ellipse_sft/train.jsonl --test-file data/ellipse_sft/test.jsonl
```

**FSDP + QLoRA on SageMaker** (needs `AWS_REGION`, `SAGEMAKER_ROLE_ARN`, `HF_TOKEN`, and optionally `S3_BUCKET`/`S3_PREFIX`)

```bash
python sagemaker/launch_training.py --config configs/llama3_8b_instruct_fsdp_qlora.yaml \
  --instance-type ml.g5.12xlarge
```

For 70B, set `model_id: meta-llama/Meta-Llama-3-70B-Instruct` and `num_train_epochs: 2` in the YAML, and use `--instance-type ml.p4d.24xlarge`. The same training script also runs on any multi-GPU machine:

```bash
ACCELERATE_USE_FSDP=1 FSDP_CPU_RAM_EFFICIENT_LOADING=1 \
torchrun --nproc_per_node=4 sagemaker/scripts/run_fsdp_qlora.py --config <local-config.yaml>
```

(Point `train_dataset_path`/`test_dataset_path` at local folders that contain a `dataset.json`.)

> The launcher passes `HF_TOKEN` to the training job as an environment variable, which shows up in the SageMaker job description. Use a read-only, fine-grained token.

## Expected results

> **Status:** experiments in progress. The results table below will be filled with measured numbers (no estimates).

Training logs train/eval loss (`trainer_state.json`, TensorBoard, or W&B when `WANDB_PROJECT` is set).

Target hardware for each configuration:

| Recipe | Model | Target hardware |
|---|---|---|
| Local QLoRA | Llama 3.1 8B | 1x 24 GB GPU (batch size 1, gradient checkpointing) |
| FSDP QLoRA | Llama 3 8B | `ml.g5.12xlarge` (4x A10G 24 GB), with CPU offload |
| FSDP QLoRA | Llama 3 70B | `ml.p4d.24xlarge` (8x A100 40 GB), with CPU offload |

Results:

| Run | Dataset | Eval loss | Notes |
|---|---|---|---|
| Local QLoRA, 1 epoch | no_robots | _TBD_ | |
| Local QLoRA, 1 epoch | ELLIPSE grammar | _TBD_ | exact-score accuracy / QWK on `test.jsonl` will also be reported |

## Credits

- `sagemaker/scripts/run_fsdp_qlora.py` and the launcher are adapted from Philipp Schmid's [llm-sagemaker-sample](https://github.com/philschmid/llm-sagemaker-sample), from the tutorial *"Fine-tune Llama 3 with PyTorch FSDP and Q-Lora on Amazon SageMaker"* (Apache License 2.0; see `LICENSE-APACHE-2.0` and the file headers).
- The local SFT recipe follows the structure of the Hugging Face SFT tutorials (Niels Rogge's [Transformers-Tutorials](https://github.com/NielsRogge/Transformers-Tutorials), MIT).
- QLoRA: Dettmers et al., 2023. FSDP + QLoRA: Answer.AI, Tim Dettmers and Hugging Face (2024).
- ELLIPSE corpus: Crossley, S. A., et al. (2023). *Measuring second language proficiency using the English Language Learner Insight, Proficiency and Skills Evaluation (ELLIPSE) Corpus.* IJLCR 9(2).

## License

MIT (see `LICENSE`). Files adapted from Apache-2.0 sources keep their original notice.

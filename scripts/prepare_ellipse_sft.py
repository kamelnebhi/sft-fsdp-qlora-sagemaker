"""Build a writing-assessment SFT dataset (chat "messages" format) from the ELLIPSE corpus.

ELLIPSE (Crossley et al., 2023) contains ~6.5k essays written by English language
learners, each scored 1.0-5.0 (in 0.5 steps) on six analytic dimensions. This script
turns one dimension (``Grammar`` by default) into an instruction-following task:
the model reads the essay and answers with the score.

Download the public training CSV first (CC BY 4.0):
    https://github.com/scrosseye/ELLIPSE-Corpus  ->  ELLIPSE_Final_github_train.csv

Usage:
    python scripts/prepare_ellipse_sft.py --csv data/ELLIPSE_Final_github_train.csv \
        --dimension Grammar --output-dir data/ellipse_sft
Then:
    python train_sft_qlora.py --config configs/sft_qlora_llama3_8b.yaml \
        --train-file data/ellipse_sft/train.jsonl --test-file data/ellipse_sft/test.jsonl
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd
from sklearn.model_selection import train_test_split

DIMENSIONS = ["Overall", "Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]

# Analytic Grammar descriptors from the public ELLIPSE scoring rubric (ELL_Rubrics.docx,
# CC BY 4.0, Crossley et al., 2023). Half points sit between two adjacent bands.
RUBRIC = {
    "Grammar": (
        "5: Command of grammar and usage with few or no errors.\n"
        "4: Minimal errors in grammar and usage.\n"
        "3: Some errors in grammar and usage.\n"
        "2: Many errors in grammar and usage.\n"
        "1: Errors in grammar and usage throughout."
    ),
}
DEFAULT_RUBRIC = (
    "1 = very limited, 2 = developing, 3 = adequate, 4 = good, 5 = excellent control of this dimension "
    "(see the ELLIPSE rubric for the full descriptors)."
)


def build_messages(essay: str, prompt: str | None, dimension: str, score: float) -> list[dict]:
    rubric = RUBRIC.get(dimension, DEFAULT_RUBRIC)
    system = (
        f"You are an experienced English teacher. Score the {dimension.lower()} of an essay written by "
        f"an English language learner on a scale from 1.0 to 5.0 in steps of 0.5.\n\nScale:\n{rubric}\n\n"
        "Answer with the score only, formatted as 'Score: X.X'."
    )
    user = (f"Essay prompt: {prompt}\n\n" if prompt else "") + f"Essay:\n{essay.strip()}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": f"Score: {score:.1f}"},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=os.environ.get("ELLIPSE_CSV"), help="Path to the ELLIPSE CSV. Env: ELLIPSE_CSV.")
    parser.add_argument("--dimension", default="Grammar", choices=DIMENSIONS)
    parser.add_argument("--output-dir", default="data/ellipse_sft")
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.csv:
        raise SystemExit("Provide --csv or set ELLIPSE_CSV.")

    df = pd.read_csv(args.csv)
    df = df.dropna(subset=["full_text", args.dimension])
    has_prompt = "prompt" in df.columns

    records = [
        {"messages": build_messages(row.full_text, getattr(row, "prompt", None) if has_prompt else None,
                                    args.dimension, float(getattr(row, args.dimension)))}
        for row in df.itertuples(index=False)
    ]
    # Stratify on the score so both splits cover the full scale.
    train, test = train_test_split(
        records, test_size=args.test_size, random_state=args.seed, stratify=df[args.dimension].astype(str)
    )

    os.makedirs(args.output_dir, exist_ok=True)
    for name, split in (("train", train), ("test", test)):
        path = os.path.join(args.output_dir, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for record in split:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Wrote {len(split):>5} examples to {path}")


if __name__ == "__main__":
    main()

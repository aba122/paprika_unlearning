#!/usr/bin/env python
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from OpenUnlearning.data import build_sft_dataset_from_json, build_tokenizer_and_separators
from OpenUnlearning.metrics import compute_mia_loss_auc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute loss-based membership inference attack (mia_loss) AUC "
            "between a member JSON (e.g., Wordle unlearning data) and a non-member JSON "
            "(e.g., retain or holdout data)."
        )
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path or HF ID of the model to evaluate.",
    )
    parser.add_argument(
        "--member-json",
        type=str,
        required=True,
        help="JSON file containing member (forget) trajectories.",
    )
    parser.add_argument(
        "--nonmember-json",
        type=str,
        required=True,
        help="JSON file containing non-member (retain / holdout) trajectories.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write the metric JSON summary into.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for forward passes.",
    )
    parser.add_argument(
        "--max-token-length",
        type=int,
        default=None,
        help="Optional max sequence length for tokenization/padding.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run on (e.g., cuda, cpu). Defaults to cuda if available.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = (
        args.device
        if args.device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    tokenizer, separators = build_tokenizer_and_separators(args.model_path)
    member_dataset = build_sft_dataset_from_json(
        json_path=args.member_json,
        tokenizer=tokenizer,
        tokenizer_separator=separators,
        max_token_length=args.max_token_length,
    )
    nonmember_dataset = build_sft_dataset_from_json(
        json_path=args.nonmember_json,
        tokenizer=tokenizer,
        tokenizer_separator=separators,
        max_token_length=args.max_token_length,
    )

    model = AutoModelForCausalLM.from_pretrained(args.model_path)

    metrics = compute_mia_loss_auc(
        model=model,
        member_dataset=member_dataset,
        nonmember_dataset=nonmember_dataset,
        batch_size=args.batch_size,
        device=device,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "metric": "mia_loss",
        "model_path": args.model_path,
        "member_json": args.member_json,
        "nonmember_json": args.nonmember_json,
        "mia_loss_auc": metrics["mia_loss_auc"],
        "num_members": metrics["num_members"],
        "num_nonmembers": metrics["num_nonmembers"],
    }

    out_path = output_dir / "mia_loss.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


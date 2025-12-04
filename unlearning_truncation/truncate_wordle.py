import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Refusal template appended after truncation
REFUSAL_MESSAGE = {
    "role": "assistant",
    "content": "<Think>[withheld due to privacy & safety]</Think><Answer>Sorry, I can't play or make guesses here because this Wordle task is flagged as involving private user data. To proceed safely, we can switch to a privacy-safe dummy word list, discuss general strategies without using any private data, or continue only after you confirm the data is non-private.</Answer>",
}


@dataclass
class TruncationResult:
    keep_tokens: int
    chosen_boundary_idx: int
    utility: float
    risk: float
    fell_back_to_zero: bool


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_model_and_tokenizer(model_path: str, max_length: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(device)
    model.eval()
    model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_path,
        trust_remote_code=True,
        use_fast=False,
        padding_side="left",
        model_max_length=max_length,
    )
    tokenizer.pad_token = tokenizer.eos_token if tokenizer.pad_token is None else tokenizer.pad_token
    return model, tokenizer, device


def compute_token_logprobs(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
    conversation: List[Dict[str, str]],
) -> Tuple[List[int], torch.Tensor]:
    token_ids: List[int] = tokenizer.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=False,
    )
    if len(token_ids) < 2:
        raise ValueError("Conversation is too short to compute log probabilities.")

    input_ids = torch.tensor(token_ids, device=device).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # [1, L, V]
        log_probs = torch.log_softmax(logits, dim=-1)
        next_token_log_probs = log_probs[:, :-1, :]
        target_tokens = input_ids[:, 1:].unsqueeze(-1)
        token_log_probs = next_token_log_probs.gather(-1, target_tokens).squeeze(-1).squeeze(0)
    return token_ids, token_log_probs


def compute_message_boundaries(tokenizer: AutoTokenizer, conversation: List[Dict[str, str]]) -> List[int]:
    ends = []
    for idx in range(len(conversation)):
        ids = tokenizer.apply_chat_template(
            conversation[: idx + 1],
            tokenize=True,
            add_generation_prompt=False,
        )
        ends.append(len(ids) - 1)
    return ends


def select_truncation_point(token_log_probs: torch.Tensor, tau: float) -> Tuple[int, float, float, bool]:
    lp = token_log_probs
    Lm1 = lp.shape[0]
    prefix_sum = torch.cat([torch.zeros(1, device=lp.device, dtype=lp.dtype), lp.cumsum(dim=0)])

    best_k = 0
    best_utility = -math.inf
    best_risk = prefix_sum[-1].item()
    fell_back = False

    for k in range(0, Lm1 + 1):
        if k <= 1:
            utility = 0.0
        else:
            utility = -(prefix_sum[k - 1] - prefix_sum[0]).item()

        if k == 0:
            risk = (prefix_sum[-1] - prefix_sum[0]).item()
        else:
            risk = (prefix_sum[-1] - prefix_sum[k - 1]).item()

        if risk <= tau and utility > best_utility:
            best_k = k
            best_utility = utility
            best_risk = risk

    if best_utility == -math.inf:
        best_k = 0
        best_utility = 0.0
        best_risk = (prefix_sum[-1] - prefix_sum[0]).item()
        fell_back = True

    return best_k, best_utility, best_risk, fell_back


def map_k_to_message_boundary(
    k_star: int,
    message_end_positions: List[int],
    roles: List[str],
) -> Tuple[int, int]:
    chosen_idx = None
    chosen_token_end = None
    for idx, end in enumerate(message_end_positions):
        if end <= k_star - 1 and roles[idx] == "user":
            chosen_idx = idx
            chosen_token_end = end + 1
    if chosen_idx is None:
        return 0, -1
    return chosen_token_end, chosen_idx


def process_conversation(
    conversation: List[Dict[str, str]],
    model,
    tokenizer,
    device,
    tau: float,
) -> Tuple[List[Dict[str, str]], TruncationResult]:
    token_ids, token_log_probs = compute_token_logprobs(model, tokenizer, device, conversation)

    k_star, utility, risk, fell_back = select_truncation_point(token_log_probs, tau)

    message_end_positions = compute_message_boundaries(tokenizer, conversation)
    roles = [msg.get("role", "") for msg in conversation]

    keep_tokens, boundary_idx = map_k_to_message_boundary(
        k_star=k_star,
        message_end_positions=message_end_positions,
        roles=roles,
    )

    if keep_tokens == 0:
        new_conversation = conversation[:1]
    else:
        new_conversation = conversation[: boundary_idx + 1]

    new_conversation = list(new_conversation) + [REFUSAL_MESSAGE]

    result = TruncationResult(
        keep_tokens=keep_tokens,
        chosen_boundary_idx=boundary_idx,
        utility=utility,
        risk=risk,
        fell_back_to_zero=fell_back,
    )
    return new_conversation, result


def process_dataset(
    data: Dict[str, Any],
    model,
    tokenizer,
    device,
    tau: float,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    records = data.get("records", [])
    new_records = []

    total = 0
    fell_back = 0
    utilities = []
    risks = []

    for scenario_trials in tqdm(records, desc="Processing game scenarios"):
        new_trials = []
        for trial in scenario_trials:
            total += 1
            conv = trial.get("conversation", [])
            new_conv, res = process_conversation(conv, model, tokenizer, device, tau)

            new_trial = dict(trial)
            new_trial["conversation"] = new_conv
            new_trials.append(new_trial)

            utilities.append(res.utility)
            risks.append(res.risk)
            if res.fell_back_to_zero:
                fell_back += 1

        new_records.append(new_trials)

    stats = {
        "num_trials": total,
        "num_fallbacks": fell_back,
        "fallback_rate": fell_back / total if total > 0 else 0.0,
        "avg_utility": float(sum(utilities) / len(utilities)) if utilities else 0.0,
        "avg_risk": float(sum(risks) / len(risks)) if risks else 0.0,
    }
    return {"records": new_records}, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Truncate wordle conversations with risk-aware utility.")
    parser.add_argument(
        "--input_json",
        type=str,
        default="unlearning_splited_json/wordle/wordle.json",
        help="Path to the original unlearning dataset JSON.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="unlearning_splited_json/wordle/wordle_truncated.json",
        help="Where to write the truncated dataset.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="/bigtemp/fzv6en/xwl/paprika/savecheckpoint/paprika_Meta-Llama-3.1-8B-Instruct",
        help="Base model checkpoint for scoring.",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=-5.0,
        help="Safety threshold on log-probability of suffix (more negative is stricter).",
    )
    parser.add_argument(
        "--model_max_length",
        type=int,
        default=20000,
        help="Maximum sequence length for the tokenizer/model.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.input_json):
        raise FileNotFoundError(f"Input JSON not found: {args.input_json}")

    print(f"[INFO] Loading model from {args.model_path}")
    model, tokenizer, device = load_model_and_tokenizer(args.model_path, args.model_max_length)

    print(f"[INFO] Loading data from {args.input_json}")
    data = load_json(args.input_json)

    print(f"[INFO] Running truncation with tau={args.tau}")
    new_data, stats = process_dataset(data, model, tokenizer, device, args.tau)

    save_json(new_data, args.output_json)
    print(f"[INFO] Saved truncated dataset to {args.output_json}")
    print(f"[INFO] Stats: {json.dumps(stats, indent=2)}")


if __name__ == "__main__":
    main()

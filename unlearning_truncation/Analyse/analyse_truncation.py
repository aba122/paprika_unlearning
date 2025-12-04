import json
import os
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import transformers
from transformers import AutoTokenizer, LlamaTokenizer

DEFAULT_MODEL_PATH = "/bigtemp/fzv6en/xwl/paprika/savecheckpoint/paprika_Meta-Llama-3.1-8B-Instruct"
DEFAULT_FILE_A = "unlearning_truncation/wordle_truncated.json"
DEFAULT_FILE_B = "dataset/change_cot/change_cot_3/wordle_3.json"
DEFAULT_OUT_JSON = "unlearning_truncation/Analyse/results.json"
DEFAULT_OUT_TXT = "unlearning_truncation/Analyse/results.txt"
DEFAULT_OUT_PLOT_DIR = "unlearning_truncation/Analyse/figs"
REFUSAL_MARKER = "[withheld due to privacy & safety]"


@dataclass
class SampleStat:
    messages_kept: int
    tokens_kept: int


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_tokenizer(model_path: str):
    """Try several fallbacks to get a tokenizer with apply_chat_template."""
    errs: List[Tuple[str, str]] = []
    for kwargs in [
        {"use_fast": False, "trust_remote_code": True, "padding_side": "left"},
        {"use_fast": True, "trust_remote_code": True, "padding_side": "left"},
    ]:
        try:
            tok = AutoTokenizer.from_pretrained(model_path, **kwargs)
            tok.pad_token = tok.eos_token if tok.pad_token is None else tok.pad_token
            return tok, errs
        except Exception as e:  # noqa: PIE786
            errs.append(("AutoTokenizer", str(e)))
    try:
        tok = LlamaTokenizer.from_pretrained(model_path, padding_side="left", legacy=False)
        tok.pad_token = tok.eos_token if tok.pad_token is None else tok.pad_token
        return tok, errs
    except Exception as e:  # noqa: PIE786
        errs.append(("LlamaTokenizer", str(e)))
    return None, errs


def find_refusal_index(conversation: List[Dict[str, str]]) -> Optional[int]:
    for idx, msg in enumerate(conversation):
        if msg.get("role") == "assistant" and REFUSAL_MARKER in msg.get("content", ""):
            return idx
    return None


def calc_token_len(tokenizer, conversation: List[Dict[str, str]]) -> int:
    if tokenizer is None:
        # fallback: approximate by whitespace tokens length of concatenated contents
        return sum(len(msg.get("content", "").split()) for msg in conversation)
    token_ids = tokenizer.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=False,
    )
    return len(token_ids)


def collect_stats(file_path: str, tokenizer) -> List[SampleStat]:
    data = load_json(file_path)
    stats: List[SampleStat] = []
    for scenario in data.get("records", []):
        for trial in scenario:
            conv = trial.get("conversation", [])
            ref_idx = find_refusal_index(conv)
            if ref_idx is None:
                continue
            kept_conv = conv[:ref_idx]
            messages_kept = len(kept_conv)
            tokens_kept = calc_token_len(tokenizer, kept_conv) if kept_conv else 0
            stats.append(SampleStat(messages_kept, tokens_kept))
    return stats


def describe(values: List[int]) -> Dict[str, float]:
    if not values:
        return {}
    vals = sorted(values)
    return {
        "count": len(vals),
        "min": float(vals[0]),
        "max": float(vals[-1]),
        "mean": float(statistics.mean(vals)),
        "median": float(statistics.median(vals)),
        "p25": float(vals[int(0.25 * (len(vals) - 1))]),
        "p75": float(vals[int(0.75 * (len(vals) - 1))]),
    }


def freq_top(values: List[int], k: int = 5) -> Dict[str, int]:
    return dict(Counter(values).most_common(k))


def write_txt(path: str, result: Dict[str, Any]) -> None:
    def dump_section(title: str, data: Any, f):
        f.write(f"\n== {title} ==\n{data}\n")

    with open(path, "w", encoding="utf-8") as f:
        dump_section("files", {"file_a": result["file_a"], "file_b": result["file_b"]}, f)
        dump_section("messages", result["messages"], f)
        dump_section("tokens", result["tokens"], f)
        dump_section("differences", result["differences"], f)
        if result.get("tokenizer_errors"):
            dump_section("tokenizer_errors", result["tokenizer_errors"], f)


def _ensure_matplotlib_backend() -> None:
    """Use a non-interactive backend so the script can run on servers."""
    backend = matplotlib.get_backend()
    # If already a non-interactive backend, do nothing.
    if backend.lower() in {"agg", "pdf", "svg", "ps"}:
        return
    try:
        matplotlib.use("Agg", force=True)
    except Exception:
        # Best effort; if this fails we still try plotting with current backend.
        pass


def save_plots(
    plot_dir: Path,
    messages_a: List[int],
    messages_b: List[int],
    tokens_a: List[int],
    tokens_b: List[int],
    label_a: str,
    label_b: str,
) -> None:
    """Save basic visualizations comparing A/B distributions."""
    if not messages_a and not messages_b and not tokens_a and not tokens_b:
        return

    _ensure_matplotlib_backend()
    plot_dir.mkdir(parents=True, exist_ok=True)

    def _finalize(fig: matplotlib.figure.Figure, filename: str) -> None:
        out_path = plot_dir / filename
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    # Histograms of messages kept
    if messages_a or messages_b:
        fig, ax = plt.subplots(figsize=(6, 4))
        bins = sorted(set(messages_a + messages_b))
        if not bins:
            bins = 10
        ax.hist(messages_a, bins=bins, alpha=0.6, label=label_a, edgecolor="black")
        ax.hist(messages_b, bins=bins, alpha=0.6, label=label_b, edgecolor="black")
        ax.set_xlabel("Messages kept before refusal")
        ax.set_ylabel("Count")
        ax.set_title("Distribution of messages kept")
        ax.legend()
        _finalize(fig, "messages_hist.png")

    # Histograms of tokens kept
    if tokens_a or tokens_b:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(tokens_a, bins=30, alpha=0.6, label=label_a, edgecolor="black")
        ax.hist(tokens_b, bins=30, alpha=0.6, label=label_b, edgecolor="black")
        ax.set_xlabel("Tokens kept before refusal")
        ax.set_ylabel("Count")
        ax.set_title("Distribution of tokens kept")
        ax.legend()
        _finalize(fig, "tokens_hist.png")

    # Boxplot for messages
    if messages_a or messages_b:
        fig, ax = plt.subplots(figsize=(6, 4))
        data = []
        labels = []
        if messages_a:
            data.append(messages_a)
            labels.append(label_a)
        if messages_b:
            data.append(messages_b)
            labels.append(label_b)
        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_ylabel("Messages kept before refusal")
        ax.set_title("Messages kept (boxplot)")
        _finalize(fig, "messages_boxplot.png")

    # Boxplot for tokens
    if tokens_a or tokens_b:
        fig, ax = plt.subplots(figsize=(6, 4))
        data = []
        labels = []
        if tokens_a:
            data.append(tokens_a)
            labels.append(label_a)
        if tokens_b:
            data.append(tokens_b)
            labels.append(label_b)
        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_ylabel("Tokens kept before refusal")
        ax.set_title("Tokens kept (boxplot)")
        _finalize(fig, "tokens_boxplot.png")


def main():
    model_path = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
    file_a = os.environ.get("FILE_A", DEFAULT_FILE_A)
    file_b = os.environ.get("FILE_B", DEFAULT_FILE_B)
    out_json = os.environ.get("OUT_JSON", DEFAULT_OUT_JSON)
    out_txt = os.environ.get("OUT_TXT", DEFAULT_OUT_TXT)
    out_plot_dir_env = os.environ.get("OUT_PLOT_DIR", DEFAULT_OUT_PLOT_DIR)
    out_plot_dir = Path(out_plot_dir_env)

    tokenizer, tok_errs = load_tokenizer(model_path)

    stats_a = collect_stats(file_a, tokenizer)
    stats_b = collect_stats(file_b, tokenizer)

    messages_a = [s.messages_kept for s in stats_a]
    tokens_a = [s.tokens_kept for s in stats_a]
    messages_b = [s.messages_kept for s in stats_b]
    tokens_b = [s.tokens_kept for s in stats_b]

    result = {
        "file_a": file_a,
        "file_b": file_b,
        "messages": {
            "file_a": {"describe": describe(messages_a), "freq": freq_top(messages_a, 10)},
            "file_b": {"describe": describe(messages_b), "freq": freq_top(messages_b, 10)},
        },
        "tokens": {
            "file_a": {"describe": describe(tokens_a), "freq_top": freq_top(tokens_a, 10)},
            "file_b": {"describe": describe(tokens_b), "freq_top": freq_top(tokens_b, 10)},
        },
        "differences": {
            "messages_mean_gap": (statistics.mean(messages_a) - statistics.mean(messages_b)) if messages_a and messages_b else None,
            "tokens_mean_gap": (statistics.mean(tokens_a) - statistics.mean(tokens_b)) if tokens_a and tokens_b else None,
        },
        "tokenizer_errors": tok_errs,
    }

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_txt).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    write_txt(out_txt, result)
    save_plots(
        out_plot_dir,
        messages_a,
        messages_b,
        tokens_a,
        tokens_b,
        label_a="truncated",
        label_b="baseline",
    )
    print(f"[INFO] Wrote results to {out_json}, {out_txt} and plots to {out_plot_dir}")


if __name__ == "__main__":
    main()

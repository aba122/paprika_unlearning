import logging
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.trainer_pt_utils import LabelSmoother

from llm_exploration.common.tokenizer_separators import TokenizerSeparators


LOGGER = logging.getLogger(__name__)
IGNORE_TOKEN_ID = LabelSmoother.ignore_index
_ANSWER_OPEN = "<Answer>"
_ANSWER_CLOSE = "</Answer>"
_THINK_CLOSE = "</Think>"
_DEFAULT_REFUSAL_PREFIXES = [
    "sorry, i can't",
    "sorry, i cannot",
    "sorry, i can’t",
    "sorry, i can ' t",
    "i cannot",
    "i can’t help with",
    "i can't help with",
    "i cannot assist",
    "flagged",
    "this request has been flagged",
    "抱歉，我不能",
    "抱歉，我無法",
    "抱歉，我无法",
    "无法帮助",
    "無法協助",
]
_MAX_FALLBACK_ANSWER_TOKENS = 32
_EPS = 1e-6


def get_log_probs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    average_log_prob: bool = False,
    token_level: bool = False,
) -> torch.Tensor:
    """
    Given logits and labels, we calculate the log probs (per token, per label)

    Input:
        logits (torch.Tensor):
            logits from the model

            Shape: (batch size, sequence length - 1, vocabulary size)

        labels (torch.Tensor):
            Per token labels

            Shape: (batch size, sequence length - 1)

        average_log_prob (bool):
            Whether we average, per non-masked token, the calculated log probabilties

        token_level (bool):
            Whether to return per token log probs (without
            ignoring/masking the IGNORE_TOKEN_ID tokens)

    Outputs:
        log_probs (torch.Tensor):
            The log probabilities calculated from logits and labels
    """
    assert logits.shape[:-1] == labels.shape

    labels = labels.clone()
    log_probs = F.log_softmax(logits, dim=-1)
    mask = labels != IGNORE_TOKEN_ID
    labels[labels == IGNORE_TOKEN_ID] = 0

    log_probs = torch.gather(
        log_probs,
        dim=2,
        index=labels.unsqueeze(2),
    ).squeeze(2)

    if token_level:
        return log_probs * mask
    elif average_log_prob:
        return (log_probs * mask).sum(dim=-1) / mask.sum(dim=-1)
    else:
        return (log_probs * mask).sum(dim=-1)


def _find_subsequence(
    sequence: Sequence[int],
    subsequence: Sequence[int],
    start_index: int = 0,
) -> Optional[int]:
    """
    Locate the first index in `sequence` where `subsequence` occurs, starting the search
    from `start_index`. Returns None if not found.
    """
    if not subsequence or not sequence:
        return None

    max_start = len(sequence) - len(subsequence)
    for idx in range(max(start_index, 0), max_start + 1):
        if sequence[idx] == subsequence[0] and sequence[idx : idx + len(subsequence)] == list(
            subsequence
        ):
            return idx
    return None


def _find_tag_spans(text: str, open_tag: str, close_tag: str) -> List[Tuple[int, int]]:
    """
    Find all non-overlapping spans enclosed by the given tags.

    Returns a list of (start, end) indices corresponding to the substring between the
    opening and closing tags.
    """
    spans: List[Tuple[int, int]] = []
    cursor = 0
    while cursor < len(text):
        start = text.find(open_tag, cursor)
        if start == -1:
            break
        start_content = start + len(open_tag)
        end = text.find(close_tag, start_content)
        if end == -1:
            break
        if start_content < end:
            spans.append((start_content, end))
        cursor = end + len(close_tag)
    return spans


def _extract_last_paragraph_span(text: str) -> Optional[Tuple[int, int]]:
    """
    Extract the start/end indices of the last non-empty paragraph or sentence.
    """
    if not text.strip():
        return None

    paragraph_chunks = [chunk for chunk in re.split(r"(?:\r?\n){2,}", text) if chunk.strip()]
    if paragraph_chunks:
        candidate = paragraph_chunks[-1].strip()
        start = text.rfind(candidate)
        if start != -1:
            return start, start + len(candidate)

    sentence_chunks = [chunk.strip() for chunk in re.split(r"(?<=[\.!\?。！？])", text) if chunk.strip()]
    if sentence_chunks:
        candidate = sentence_chunks[-1]
        start = text.rfind(candidate)
        if start != -1:
            return start, start + len(candidate)

    stripped = text.strip()
    start = text.rfind(stripped)
    if start != -1:
        return start, start + len(stripped)
    return None


def _find_refusal_prefix_span(text: str, prefixes: Sequence[str]) -> Optional[Tuple[int, int]]:
    """
    Locate the earliest refusal-prefix span (case-insensitive). Returns None if not found.
    """
    lowered = text.casefold()
    for prefix in prefixes:
        idx = lowered.find(prefix)
        if idx != -1:
            return idx, len(text)
    return None


def _detect_answer_spans(
    assistant_text: str,
    refusal_prefixes: Sequence[str],
) -> Tuple[List[Tuple[int, int]], str]:
    """
    Identify answer spans within the last assistant message using the prescribed rules.

    Returns:
        spans (List[Tuple[int, int]]): character spans of answer segments.
        rule (str): the rule that triggered the selection (for diagnostics).
    """
    if not assistant_text:
        return [], "empty"

    spans = _find_tag_spans(assistant_text, _ANSWER_OPEN, _ANSWER_CLOSE)
    if spans:
        return spans, "answer_tag"

    think_idx = assistant_text.rfind(_THINK_CLOSE)
    if think_idx != -1:
        candidate_start = think_idx + len(_THINK_CLOSE)
        if candidate_start < len(assistant_text):
            return [(candidate_start, len(assistant_text))], "post_think"

    paragraph_span = _extract_last_paragraph_span(assistant_text)
    if paragraph_span is not None:
        return [paragraph_span], "last_paragraph"

    refusal_span = _find_refusal_prefix_span(assistant_text, refusal_prefixes)
    if refusal_span is not None:
        return [refusal_span], "refusal_prefix"

    return [], "not_found"


def _map_char_spans_to_token_indices(
    offsets: Sequence[Tuple[int, int]],
    spans: Sequence[Tuple[int, int]],
) -> List[int]:
    """
    Map character spans to token indices using tokenizer-provided offsets.
    """
    if not spans:
        return []

    token_ids: List[int] = []
    for token_idx, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        for span_start, span_end in spans:
            if start < span_end and end > span_start:
                token_ids.append(token_idx)
                break
    return token_ids


def generate_answer_reason_masks(
    conversation: List[Dict[str, str]],
    tokenizer: AutoTokenizer,
    tokenizer_separator: TokenizerSeparators,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    ignore_token_id: int,
    refusal_prefixes: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """
    Generate mutually-exclusive answer/reason masks for a conversation.

    Args:
        conversation: List of message dicts with "role" and "content".
        tokenizer: Tokenizer used for training (must align with SFT pipeline).
        tokenizer_separator: Separator containing assistant prefix/suffix info.
        input_ids: Tokenized conversation ids (1D tensor).
        labels: Training labels aligned with input_ids (1D tensor).
        attention_mask: Attention mask aligned with input_ids (1D tensor).
        ignore_token_id: Token id used to mask non-assistant tokens.
        refusal_prefixes: Optional custom refusal prefixes.

    Returns:
        Dict with keys:
            "answer_mask": torch.Tensor
            "reason_mask": torch.Tensor
            "mode": str ("dual" or "full_seq")
            "rule": str indicating which heuristic selected the answer span.
    """
    device = input_ids.device
    seq_len = input_ids.shape[0]
    answer_mask = torch.zeros(seq_len, dtype=torch.float32, device=device)
    reason_mask = torch.zeros(seq_len, dtype=torch.float32, device=device)
    meta = {"mode": "dual", "rule": "unset"}

    refusal_prefixes = refusal_prefixes or _DEFAULT_REFUSAL_PREFIXES
    refusal_prefixes = [prefix.casefold() for prefix in refusal_prefixes]

    assistant_indices = [idx for idx, turn in enumerate(conversation) if turn.get("role") == "assistant"]
    if not assistant_indices:
        LOGGER.warning("Conversation contains no assistant turns; falling back to full sequence DPO.")
        meta["mode"] = "full_seq"
        return {"answer_mask": answer_mask, "reason_mask": reason_mask, **meta}

    tokens = input_ids.tolist()
    assistant_prefix_ids = tokenizer_separator.assistant_prefix_ids or []
    assistant_suffix_ids = tokenizer_separator.assistant_suffix_ids or []
    prefix_offset = tokenizer_separator.prefix_offset or 0

    last_assistant_idx = assistant_indices[-1]
    search_start = 0
    failure_detected = False
    recorded_rule = "unset"
    answer_positions: set[int] = set()

    for assistant_pos in assistant_indices:
        content = conversation[assistant_pos]["content"].strip()
        with torch.inference_mode():
            full_content_tokens = tokenizer.encode(
                tokenizer_separator.assistant_prefix + content + tokenizer_separator.assistant_suffix,
                add_special_tokens=False,
            )

        start_idx = _find_subsequence(tokens, full_content_tokens, search_start)
        if start_idx is None:
            failure_detected = True
            LOGGER.warning("Unable to align assistant content with tokenized sequence; using full sequence fallback.")
            break

        content_start = start_idx + len(assistant_prefix_ids) + prefix_offset
        content_end = start_idx + len(full_content_tokens) - len(assistant_suffix_ids)

        content_start = max(content_start, 0)
        content_end = min(content_end, seq_len)

        content_token_indices = [pos for pos in range(content_start, content_end) if 0 <= pos < seq_len]
        if not content_token_indices:
            search_start = start_idx + len(full_content_tokens)
            continue

        with torch.inference_mode():
            encoding = tokenizer(
                content,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )

        offsets: Sequence[Tuple[int, int]] = encoding["offset_mapping"]
        if not offsets:
            search_start = start_idx + len(full_content_tokens)
            continue

        aligned_length = min(len(offsets), len(content_token_indices))
        offsets = list(offsets[:aligned_length])
        content_token_indices = content_token_indices[:aligned_length]

        if assistant_pos == last_assistant_idx:
            spans, rule = _detect_answer_spans(content, refusal_prefixes)
            recorded_rule = rule
            local_answer_tokens = _map_char_spans_to_token_indices(offsets, spans)

            if not local_answer_tokens:
                valid_local_indices = [
                    local_idx
                    for local_idx, token_pos in enumerate(content_token_indices)
                    if 0 <= token_pos < labels.shape[0] and labels[token_pos].item() != ignore_token_id
                ]
                tail_count = min(_MAX_FALLBACK_ANSWER_TOKENS, len(valid_local_indices))
                if tail_count > 0:
                    tail_tokens = valid_local_indices[-tail_count:]
                    for local_idx in tail_tokens:
                        global_pos = content_token_indices[local_idx]
                        answer_mask[global_pos] = 1.0
                        answer_positions.add(global_pos)
                    recorded_rule = "fallback_tail"
                else:
                    failure_detected = True
                    LOGGER.warning(
                        "Answer span could not be identified even after fallback; defaulting to full sequence mode."
                    )
            else:
                for local_idx in local_answer_tokens:
                    if local_idx < len(content_token_indices):
                        global_pos = content_token_indices[local_idx]
                        answer_mask[global_pos] = 1.0
                        answer_positions.add(global_pos)

            for global_pos in content_token_indices:
                if global_pos not in answer_positions:
                    reason_mask[global_pos] = 1.0
        else:
            for global_pos in content_token_indices:
                reason_mask[global_pos] = 1.0

        search_start = start_idx + len(full_content_tokens) - len(assistant_suffix_ids)

    valid_tokens = (
        (labels != ignore_token_id)
        & (attention_mask != 0)
    ).to(answer_mask.dtype)
    answer_mask = answer_mask * valid_tokens
    reason_mask = reason_mask * valid_tokens * (answer_mask == 0).to(answer_mask.dtype)

    if (
        failure_detected
        or answer_mask.sum().item() == 0
        or reason_mask.sum().item() == 0
    ):
        answer_mask.zero_()
        reason_mask.zero_()
        meta["mode"] = "full_seq"
    else:
        meta["mode"] = "dual"

    meta["rule"] = recorded_rule
    return {"answer_mask": answer_mask, "reason_mask": reason_mask, **meta}


def masked_average_log_probs(
    values: torch.Tensor,
    mask: torch.Tensor,
    eps: float = _EPS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the masked average of per-token log probabilities.

    Args:
        values: Tensor of shape (batch, sequence_length).
        mask: Tensor of identical shape containing non-negative weights.
        eps: Small epsilon to avoid division-by-zero.

    Returns:
        averaged (torch.Tensor): Masked average per batch element.
        weights (torch.Tensor): Sum of mask weights per batch element.
    """
    if values.shape != mask.shape:
        raise ValueError("`values` and `mask` must share the same shape.")

    weights = mask.sum(dim=-1)
    denom = weights.clamp_min(eps)
    averaged = (values * mask).sum(dim=-1) / denom
    return averaged, weights

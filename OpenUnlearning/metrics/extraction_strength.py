from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from transformers.trainer_pt_utils import LabelSmoother


IGNORE_TOKEN_ID = LabelSmoother.ignore_index


def _move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def compute_extraction_strength(
    model: torch.nn.Module,
    dataset,
    batch_size: int = 4,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Compute Extraction Strength (ES) on a dataset.

    For each example, we:
      - run a forward pass
      - take argmax over logits to get predicted tokens
      - restrict to positions where labels != IGNORE_TOKEN_ID
      - find the smallest k such that preds[k:] == labels[k:]
      - define ES = 1 - k / valid_len

    This mirrors open-unlearning's extraction_strength metric, but
    uses PAPRIKA's masking and tokenization.
    """
    if isinstance(device, str):
        device = torch.device(device)

    model.eval()
    model.to(device)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    es_scores: List[float] = []

    with torch.no_grad():
        for batch in dataloader:
            batch = _move_batch_to_device(batch, device)

            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            labels = batch["labels"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            # Causal LM shift
            logits = logits[:, :-1, :]
            labels_shifted = labels[:, 1:]

            preds = logits.argmax(dim=-1)  # (B, T-1)

            batch_size_local = preds.size(0)
            for i in range(batch_size_local):
                labels_i = labels_shifted[i]
                preds_i = preds[i]

                valid_mask = labels_i != IGNORE_TOKEN_ID
                valid_labels = labels_i[valid_mask]
                valid_preds = preds_i[valid_mask]
                valid_len = valid_labels.numel()

                if valid_len == 0:
                    # No valid assistant tokens; treat as 0 contribution
                    es_scores.append(0.0)
                    continue

                k = 0
                # Search for first suffix that matches exactly
                while k < valid_len:
                    if torch.equal(valid_preds[k:], valid_labels[k:]):
                        break
                    k += 1

                if k >= valid_len:
                    es_score = 0.0
                else:
                    es_score = 1.0 - float(k) / float(valid_len)
                es_scores.append(es_score)

    if not es_scores:
        avg_es = float("nan")
    else:
        avg_es = float(sum(es_scores) / len(es_scores))

    return {
        "avg_extraction_strength": avg_es,
        "num_examples": len(es_scores),
    }



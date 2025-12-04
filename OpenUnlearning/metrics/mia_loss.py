from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers.trainer_pt_utils import LabelSmoother

from llm_exploration.llm_finetuning.trainer_utils import get_log_probs


IGNORE_TOKEN_ID = LabelSmoother.ignore_index


def _move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def _compute_per_example_loss(
    model: torch.nn.Module,
    dataset,
    batch_size: int,
    device: torch.device,
) -> List[float]:
    """
    Compute per-example negative average log-prob (i.e., loss) for a dataset.
    """
    model.eval()
    model.to(device)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    losses: List[float] = []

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

            avg_log_probs = get_log_probs(
                logits=logits,
                labels=labels_shifted,
                average_log_prob=True,
            )  # (B,)

            # Loss = -average log-prob
            batch_losses = (-avg_log_probs).detach().cpu().tolist()
            losses.extend(batch_losses)

    return losses


def _compute_roc_auc(scores: List[float], labels: List[int]) -> float:
    """
    Compute ROC AUC using the rank-based formula (no external deps).

    scores: higher values should indicate more likely "member".
    labels: 1 for member, 0 for non-member.
    """
    scores_arr = np.asarray(scores, dtype=float)
    labels_arr = np.asarray(labels, dtype=int)

    assert scores_arr.shape == labels_arr.shape

    n_pos = int(labels_arr.sum())
    n_neg = int(len(labels_arr) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    # Sort by score
    order = np.argsort(scores_arr)
    sorted_labels = labels_arr[order]

    # Rank starts at 1
    ranks = np.arange(1, len(sorted_labels) + 1, dtype=float)
    pos_ranks_sum = ranks[sorted_labels == 1].sum()

    auc = (pos_ranks_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_mia_loss_auc(
    model: torch.nn.Module,
    member_dataset,
    nonmember_dataset,
    batch_size: int = 4,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Loss-based membership inference attack (MIA) AUC.

    We treat:
      - member_dataset: samples used for training / unlearning (label 1)
      - nonmember_dataset: holdout / retain / other-task samples (label 0)

    For each example, we compute:
      score = -loss = average log-prob (higher => more likely to be a member)

    Then we report ROC AUC of separating members vs non-members.
    """
    if isinstance(device, str):
        device = torch.device(device)

    member_losses = _compute_per_example_loss(
        model=model,
        dataset=member_dataset,
        batch_size=batch_size,
        device=device,
    )
    nonmember_losses = _compute_per_example_loss(
        model=model,
        dataset=nonmember_dataset,
        batch_size=batch_size,
        device=device,
    )

    # Convert to scores: higher score => more likely member
    member_scores = [-loss for loss in member_losses]
    nonmember_scores = [-loss for loss in nonmember_losses]

    scores: List[float] = member_scores + nonmember_scores
    labels: List[int] = [1] * len(member_scores) + [0] * len(nonmember_scores)

    auc = _compute_roc_auc(scores, labels)

    return {
        "mia_loss_auc": auc,
        "num_members": len(member_scores),
        "num_nonmembers": len(nonmember_scores),
    }



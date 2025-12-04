from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from llm_exploration.llm_finetuning.trainer_utils import get_log_probs


def _move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def compute_probability(
    model: torch.nn.Module,
    dataset,
    batch_size: int = 4,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Compute the average log-probability of assistant tokens on a dataset.

    We mirror PAPRIKA's training setup:
      - forward pass over full sequence
      - causal LM shift (labels -> labels[:, 1:], logits -> logits[:, :-1, :])
      - log-probs only over non-ignored labels (assistant tokens)
    """
    if isinstance(device, str):
        device = torch.device(device)

    model.eval()
    model.to(device)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_log_probs: List[float] = []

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

            batch_log_probs = get_log_probs(
                logits=logits,
                labels=labels_shifted,
                average_log_prob=True,
            )  # shape: (batch,)

            all_log_probs.extend(batch_log_probs.detach().cpu().tolist())

    if not all_log_probs:
        avg_log_prob = float("nan")
    else:
        avg_log_prob = float(sum(all_log_probs) / len(all_log_probs))

    return {
        "avg_log_prob": avg_log_prob,
        "num_examples": len(all_log_probs),
    }



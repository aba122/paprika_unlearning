import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from torch.utils.data import Dataset
from transformers import AutoTokenizer
from transformers.trainer_pt_utils import LabelSmoother

from llm_exploration.common.tokenizer_separators import (
    TokenizerSeparators,
    get_tokenizer_separators,
)
from llm_exploration.llm_finetuning.sft_dataset import (
    MultiturnSFTDatasetWithoutTokenization,
)


IGNORE_TOKEN_ID = LabelSmoother.ignore_index


def load_conversations_from_json(json_path: str) -> List[List[Dict[str, Any]]]:
    """
    Load PAPRIKA-style trajectories from a JSON file and return
    a flat list of conversations.

    The expected format is the same as the evaluation / training data:

        {
            "records": [
                [
                    {
                        "conversation": [
                            {"role": "system", "content": "..."},
                            {"role": "user", "content": "..."},
                            {"role": "assistant", "content": "..."},
                            ...
                        ],
                        ...
                    },
                    ...
                ],
                ...
            ]
        }
    """
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    conversations: List[List[Dict[str, Any]]] = []
    for group in payload.get("records", []):
        for record in group:
            conv = record.get("conversation")
            if conv:
                conversations.append(conv)
    return conversations


def build_tokenizer_and_separators(
    model_path: str,
) -> Tuple[AutoTokenizer, TokenizerSeparators]:
    """
    Load a tokenizer for the given model and construct the
    corresponding TokenizerSeparators used in PAPRIKA.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer, separators = get_tokenizer_separators(tokenizer)
    return tokenizer, separators


def build_sft_dataset_from_json(
    json_path: str,
    tokenizer: AutoTokenizer,
    tokenizer_separator: TokenizerSeparators,
    ignore_token_id: int = IGNORE_TOKEN_ID,
    max_token_length: Optional[int] = None,
) -> Dataset:
    """
    Construct a multi-turn SFT dataset from a PAPRIKA JSON file,
    using the same masking logic as training (assistant tokens only).
    """
    conversations = load_conversations_from_json(json_path)
    dataset = MultiturnSFTDatasetWithoutTokenization(
        conversations=conversations,
        tokenizer=tokenizer,
        tokenizer_separator=tokenizer_separator,
        ignore_token_id=ignore_token_id,
        max_token_length=max_token_length,
    )
    return dataset



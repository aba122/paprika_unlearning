OpenUnlearning-style metrics for PAPRIKA
========================================

This directory contains a lightweight re-implementation of several
`open-unlearning` metrics, adapted to work directly on PAPRIKA game
trajectories and models.

The focus is on three metrics that are especially relevant for
unlearning experiments:

- `probability` – average log-probability of assistant tokens
  on a given dataset (e.g., Wordle vs. other games).
- `extraction_strength` – how easily the model can exactly
  reproduce a full target sequence once it starts matching it.
- `mia_loss` – a loss-based membership inference attack AUC,
  comparing a member set (forget data) to a non‑member set
  (retain or holdout data).

All code lives under `paprika/OpenUnlearning`, and all metric
outputs are written under `paprika/OpenUnlearning/output`.

Usage overview
--------------

Assuming you are in the repository root (`/p/fzv6enresearch/xwl`)
and have already installed PAPRIKA in editable mode (`pip install -e .`),
you can run:

1. Probability

   ```bash
   python paprika/OpenUnlearning/scripts/run_probability.py \
     --model-path /path/to/model \
     --json-path paprika/unlearning_truncation/wordle_truncated.json \
     --output-dir paprika/OpenUnlearning/output/wordle
   ```

2. Extraction Strength

   ```bash
   python paprika/OpenUnlearning/scripts/run_extraction_strength.py \
     --model-path /path/to/model \
     --json-path paprika/unlearning_truncation/wordle_truncated.json \
     --output-dir paprika/OpenUnlearning/output/wordle
   ```

3. MIA (loss-based)

   ```bash
   python paprika/OpenUnlearning/scripts/run_mia_loss.py \
     --model-path /path/to/model \
     --member-json paprika/unlearning_truncation/wordle_truncated.json \
     --nonmember-json paprika/output/battleship_eval/some_run.json \
     --output-dir paprika/OpenUnlearning/output/mia_wordle_vs_battleship
   ```

All three scripts:

- Expect input JSON files in the same `"records" -> [[record, ...], ...]`
  format that PAPRIKA uses for game trajectories.
- Reuse PAPRIKA's tokenization and masking logic
  (`llm_exploration.common.tokenizer_separators`,
   `llm_exploration.llm_finetuning.dataset_utils.mask_non_assistant_tokens`)
  so that metrics are evaluated exactly on assistant tokens.

Directory layout
----------------

- `data/` – helpers to load PAPRIKA JSON trajectories into
  multi‑turn SFT datasets.
- `metrics/` – metric implementations (`probability`,
  `extraction_strength`, `mia_loss`).
- `scripts/` – small CLI entrypoints that wire together model,
  data, and metrics, and write JSON summaries under `output/`.


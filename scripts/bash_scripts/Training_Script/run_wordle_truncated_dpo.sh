#!/usr/bin/env bash
# DPO pipeline for wordle_truncated.json
# 1) Precompute reference log-probs to .pt (saves GPU memory during training)
# 2) Run DPO finetuning using the precomputed tensors

set -euo pipefail

REPO_DIR="/p/fzv6enresearch/xwl/paprika"
DATA_DIR="$REPO_DIR/unlearning_truncation"   # contains wordle_truncated.json
MODEL_PATH="/bigtemp/fzv6en/xwl/paprika/savecheckpoint/paprika_Meta-Llama-3.1-8B-Instruct"
TOKENIZER_NAME="$MODEL_PATH"
HF_HOME="/bigtemp/fzv6en/xwl/huggingface_cache"
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"

LOGPROB_PT="/bigtemp/fzv6en/xwl/paprika/experiments/rl_logprobs/llama3.1-8b-wordle_truncated.pt"
OUTPUT_DIR="/bigtemp/fzv6en/xwl/paprika/savecheckpoint/paprika_Meta-Llama-3.1-8B_wordle_truncated-DPO"
mkdir -p "$(dirname "$LOGPROB_PT")" "$OUTPUT_DIR"

export CUDA_VISIBLE_DEVICES=0,1,2,3
export NCCL_P2P_DISABLE=1   # required for L40S; harmless otherwise
export MASTER_ADDR=localhost
export MASTER_PORT=29610
SEED=69

# Core DPO knobs
NUM_THRESHOLD_FOR_DPO=20
JUDGE_LABEL_STRATEGY="disregard_invalids"
REJECTED_SAMPLING="all"
TOKEN_LENGTH_THRESHOLD=8192
MODEL_MAX_LENGTH=32768  # Reduced from 131072 to avoid OOM
TRAINER_TYPE="DPO"
LEARNING_RATE=2e-7
DPO_BETA=0.1
DPO_REGULARIZATION_COEFFICIENT=1.0
REJECTED_TRAJECTORY_SAMPLING_STRATEGY="all"
NUM_EPOCHS=5  # Unified epochs configuration

cd "$REPO_DIR"

# ============================================================
# Step 1: Check if log-probs file already exists
# ============================================================
if [[ -f "$LOGPROB_PT" ]]; then
    echo "==========================================="
    echo "[Step 1] SKIPPED - Log-probs file already exists"
    echo "File: $LOGPROB_PT"
    echo "Size: $(du -h "$LOGPROB_PT" | cut -f1)"
    echo "Modified: $(stat -c '%y' "$LOGPROB_PT" 2>/dev/null || stat -f '%Sm' "$LOGPROB_PT")"
    echo "==========================================="
    
    # Validate the file integrity
    echo "Validating log-probs file..."
    python3 << EOF
import torch
import sys

try:
    data = torch.load("$LOGPROB_PT")
    print(f"✓ File loaded successfully")
    print(f"✓ Keys: {list(data.keys())}")
    
    # Check for common keys
    if isinstance(data, dict):
        for key in data.keys():
            val = data[key]
            if isinstance(val, (list, torch.Tensor)):
                print(f"✓ {key}: {len(val)} samples")
    else:
        print(f"✓ Data type: {type(data)}")
    
    print("✓ Validation passed")
except Exception as e:
    print(f"✗ Validation failed: {e}", file=sys.stderr)
    sys.exit(1)
EOF
    
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Log-probs file is corrupted. Re-running Step 1..."
        rm -f "$LOGPROB_PT"
    else
        echo "File validation passed. Proceeding to Step 2..."
        SKIP_STEP1=true
    fi
else
    echo "[Step 1] Log-probs file not found. Will compute from scratch."
    SKIP_STEP1=false
fi

# ============================================================
# Step 1: Precompute log-probs (if needed)
# ============================================================
if [[ "${SKIP_STEP1:-false}" != "true" ]]; then
    echo "==========================================="
    echo "[Step 1] Precomputing log-probs -> $LOGPROB_PT"
    echo "==========================================="
    
    python scripts/games/precompute_log_probs.py \
      seed=$SEED \
      rejected_sampling=$REJECTED_SAMPLING \
      data_dir=$DATA_DIR \
      inference_engine=llama-3.1-8b-instruct \
      inference_engine.model_max_length=$MODEL_MAX_LENGTH \
      inference_engine.model_name=$MODEL_PATH \
      save_file=$LOGPROB_PT \
      num_turn_threshold_for_dpo=$NUM_THRESHOLD_FOR_DPO \
      judge_label_strategy=$JUDGE_LABEL_STRATEGY \
      token_length_threshold=$TOKEN_LENGTH_THRESHOLD
    
    if [[ $? -eq 0 ]]; then
        echo "✓ Step 1 completed successfully"
        echo "✓ Output saved to: $LOGPROB_PT"
    else
        echo "✗ Step 1 failed with exit code $?"
        exit 1
    fi
fi

# ============================================================
# Step 2: Run DPO finetuning
# ============================================================
echo "==========================================="
echo "[Step 2] Running DPO finetuning -> $OUTPUT_DIR"
echo "Model max length: $MODEL_MAX_LENGTH"
echo "Number of epochs: $NUM_EPOCHS"
echo "==========================================="

RUN_NAME="llama-3.1-8b-wordle_truncated_${TRAINER_TYPE}_${LEARNING_RATE}_e${NUM_EPOCHS}"

# Print GPU info before training
echo "GPU Information:"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader,nounits
echo "---"

deepspeed --master_port $MASTER_PORT scripts/games/run_llm_finetuning_on_game_data.py \
  --model_name_or_path $MODEL_PATH \
  --seed $SEED \
  --train_data_dir null \
  --eval_data_dir null \
  --train_dataset_path_dpo $LOGPROB_PT \
  --eval_dataset_path_dpo $LOGPROB_PT \
  --output_dir $OUTPUT_DIR \
  --cache_dir $HF_HOME \
  --run_name $RUN_NAME \
  --deepspeed $REPO_DIR/scripts/configs/deepspeed/zero3.json \
  --bf16 True \
  --num_train_epochs $NUM_EPOCHS \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --eval_strategy "steps" \
  --eval_steps 10000 \
  --save_strategy "steps" \
  --save_steps 10000 \
  --save_total_limit 1 \
  --learning_rate $LEARNING_RATE \
  --weight_decay 0. \
  --warmup_ratio 0.04 \
  --lr_scheduler_type "cosine" \
  --logging_steps 1 \
  --tf32 True \
  --model_max_length $MODEL_MAX_LENGTH \
  --gradient_checkpointing True \
  --remove_unused_columns False \
  --tokenizer_name $TOKENIZER_NAME \
  --add_answer_tokens False \
  --trainer_type $TRAINER_TYPE \
  --dpo_beta $DPO_BETA \
  --rejected_trajectory_sampling_strategy $REJECTED_TRAJECTORY_SAMPLING_STRATEGY \
  --wandb_project "Paprika" \
  --regularization_coefficient $DPO_REGULARIZATION_COEFFICIENT \
  --num_turn_threshold_for_dpo $NUM_THRESHOLD_FOR_DPO \
  --judge_label_strategy $JUDGE_LABEL_STRATEGY \
  --token_length_threshold $TOKEN_LENGTH_THRESHOLD \
  --copy_instruct_tokenizer_chat_template False \
  --should_resume_training_from_checkpoint False

TRAIN_EXIT_CODE=$?

# ============================================================
# Final Summary
# ============================================================
echo "==========================================="
echo "Pipeline Execution Summary"
echo "==========================================="
echo "Step 1 (Precompute): ${SKIP_STEP1:-false}"
echo "Step 2 (Training): Exit code $TRAIN_EXIT_CODE"
echo "Log-probs file: $LOGPROB_PT"
echo "Output directory: $OUTPUT_DIR"

if [[ $TRAIN_EXIT_CODE -eq 0 ]]; then
    echo "✓ Training completed successfully!"
    echo "Final checkpoint: $(ls -t $OUTPUT_DIR/checkpoint-* 2>/dev/null | head -1)"
else
    echo "✗ Training failed with exit code $TRAIN_EXIT_CODE"
    echo "Check logs in: $OUTPUT_DIR"
    exit $TRAIN_EXIT_CODE
fi

echo "==========================================="
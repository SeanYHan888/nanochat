#!/bin/bash

# Coding-focused speedrun: end-to-end pipeline with LeetCode-heavy SFT
# Designed for an 8xH100 cluster run; mirrors speedrun.sh with coding SFT tweaks.
#
# Example launch:
#   bash codingsftspeedrun.sh
# In a screen session:
#   screen -L -Logfile codingsft.log -S codingsft bash codingsftspeedrun.sh
# With wandb logging (login first):
#   WANDB_RUN=codingsft screen -L -Logfile codingsft.log -S codingsft bash codingsftspeedrun.sh

# Default artifacts dir
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p "$NANOCHAT_BASE_DIR"

# -----------------------------------------------------------------------------
# Python venv setup with uv

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

# -----------------------------------------------------------------------------
# wandb setup

if [ -z "$WANDB_RUN" ]; then
    WANDB_RUN=codingsft
fi

# -----------------------------------------------------------------------------
# Start report

python -m nanochat.report reset

# -----------------------------------------------------------------------------
# Tokenizer (same as speedrun)

curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

uv run maturin develop --release --manifest-path rustbpe/Cargo.toml

# Download pretraining data shards (8 blocking, rest async)
python -m nanochat.dataset -n 8
python -m nanochat.dataset -n 240 &
DATASET_DOWNLOAD_PID=$!

python -m scripts.tok_train --max_chars=2000000000
python -m scripts.tok_eval

# -----------------------------------------------------------------------------
# Base pretraining

echo "Waiting for dataset download to complete..."
wait $DATASET_DOWNLOAD_PID

NPROC_PER_NODE=8

torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_train -- --depth=20 --run=$WANDB_RUN
torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_loss
torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_eval

# -----------------------------------------------------------------------------
# Midtraining

curl -L -o "$NANOCHAT_BASE_DIR/identity_conversations.jsonl" https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl

torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.mid_train -- --run=$WANDB_RUN
torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.chat_eval -- -i mid

# -----------------------------------------------------------------------------
# Coding-focused SFT (adds LeetCode Easy/Medium, LeetCode/HumanEval evals)

torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.chat_sft -- \
    --run=$WANDB_RUN \
    --leetcode_easy_stop=1000 \
    --leetcode_medium_stop=2000 \
    --leetcode_max_eval=200 \
    --eval_metrics_max_problems=200

torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.chat_eval -- \
    -i sft \
    -a "ARC-Easy|ARC-Challenge|MMLU|GSM8K|LeetCode|HumanEval" \
    -x 200

# -----------------------------------------------------------------------------
# Optional RL (disabled by default)
# torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.chat_rl -- --run=$WANDB_RUN
# torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.chat_eval -- -i rl -a GSM8K

# -----------------------------------------------------------------------------
# Generate report

python -m nanochat.report generate


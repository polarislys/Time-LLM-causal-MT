#!/bin/bash
# =====================================================
# ECL (Electricity) 321变量 - GPT2 6层版本
# 显存目标：40GB
# 优化目标：尽量好的MSE
# =====================================================

cd "$(dirname "$0")/.." || exit 1

export CUDA_VISIBLE_DEVICES=0

# === 缓存路径配置 ===
CACHE_ROOT="$(pwd)/../cache"
export HF_HOME=/home/dmx_MT/LZF/githubProject/models
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$HF_HOME/torch"
export TMPDIR="$CACHE_ROOT/tmp"
export HF_ENDPOINT="https://hf-mirror.com"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$TMPDIR"

# === 模型参数（保持GPT2 6层）===
model_name=TimeLLM
train_epochs=5
learning_rate=0.01
gpt2_layers=6

# === ECL训练配置（作者原版d_model/d_ff + 40GB优化）===
batch_size=32            # 40GB可以用更大batch，有利于MSE
d_model=32              # 保持作者设定
d_ff=128                 # 保持作者设定

comment='TimeLLM-ECL-GPT2'

# === 因果模块参数（ECL 321变量优化）===
use_causal="--use_causal"
use_amp="--use_amp"
causal_cache_dir="./causal_results_ecl"
causal_tau_max=4
causal_pc_alpha=0.01
causal_top_k=5

use_causal_loss="--use_causal_loss"
causal_loss_weight=0.1

# ECL 321变量 - 40GB显存配置
causal_token_k=8       # 40GB可以用24
causal_max_edges=200   # 40GB可以用150

accelerate launch --mixed_precision fp16 --num_processes 1 --num_machines 1 run_main.py \
  --causal_token_k $causal_token_k \
  --causal_max_edges $causal_max_edges \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id ECL_512_96 \
  --model $model_name \
  --data ECL \
  --features M \
  --seq_len 512 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' \
  --itr 1 \
  --d_model $d_model \
  --d_ff $d_ff \
  --batch_size $batch_size \
  --learning_rate $learning_rate \
  --llm_model GPT2 \
  --llm_dim 768 \
  --llm_layers $gpt2_layers \
  --llm_cache_dir $HF_HOME \
  --train_epochs $train_epochs \
  --model_comment $comment \
  --num_workers 0 \
  $use_causal \
  $use_causal_loss \
  $use_amp \
  --causal_cache_dir $causal_cache_dir \
  --causal_tau_max $causal_tau_max \
  --causal_pc_alpha $causal_pc_alpha \
  --causal_top_k $causal_top_k \
  --causal_loss_weight $causal_loss_weight

echo ""
echo "=========================================="
echo "ECL Experiment completed!"
echo "Results saved in ./checkpoints/"
echo "=========================================="

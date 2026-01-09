#!/bin/bash
# 切换到 Time-LLM 目录
cd "$(dirname "$0")/.." || exit 1
# 🔥 指定GPU（修改数字来选择不同的GPU）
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

# === 模型参数 ===
model_name=TimeLLM
train_epochs=30
learning_rate=0.01
gpt2_layers=6

# === 训练配置 ===
master_port=0
num_process=1  # 使用单个GPU
batch_size=8
d_model=32
d_ff=128

comment='TimeLLM-ETTh1-GPT2'

# === 因果模块参数 ===
# use_causal="--use_causal"
use_causal=""
use_amp="--use_amp" 
causal_cache_dir="./causal_results"
causal_tau_max=5
causal_pc_alpha=0.01
causal_top_k=5

# use_causal_loss="--use_causal_loss"
use_causal_loss=""
causal_loss_weight=0.1
# 因果token数量（根据数据集规模调整）
# 小型数据集(7变量): 8-16
# 中型(20-50变量): 16-32
# 大型(100+变量): 32-64
# 配置建议
# 数据集规模	变量数	causal_token_k	causal_max_edges	预期显存
# ETTh1	      7	          8	                50	        10GB
# ECL	       321	        32	              200	        14GB
# Traffic	   862	        48	              300	        16GB
# 自定义大型	100+	      32-48	            150-200	    14-16GB

causal_token_k=8
# 最大边数量
causal_max_edges=50

accelerate launch --mixed_precision fp16 --num_processes 1 --num_machines 1 run_main.py \
  --causal_token_k $causal_token_k \
  --causal_max_edges $causal_max_edges \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_512_96 \
  --model $model_name \
  --data ETTh1 \
  --features M \
  --seq_len 512 \
  --label_len 48 \
  --pred_len 192 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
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
echo "All experiments completed!"
echo "Results saved in ./checkpoints/"
echo "=========================================="

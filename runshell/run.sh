#!/bin/bash

# 默认参数
LOCAL_MODULE="my"
DATASET="CIFAR10"
LR=0.1
MU=7
ALPHA=0.1
GPU_ID=0
SEED=7

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --local_module)
            LOCAL_MODULE="$2"
            shift 2
            ;;
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --lr_local_training)
            LR="$2"
            shift 2
            ;;
        --mu)
            MU="$2"
            shift 2
            ;;
        --alpha)
            ALPHA="$2"
            shift 2
            ;;
        --gpu_id)
            GPU_ID="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

# 自动生成日志文件路径
LOG_DIR="results/${DATASET}/logs"
mkdir -p "$LOG_DIR"

LOG_FILE="${LOG_DIR}/${DATASET}_local=${LOCAL_MODULE}_lr${LR}_alpha=${ALPHA}_seed=${SEED}.log"

# 打印运行信息
echo "============================================"
echo "运行配置："
echo "  Local Module: $LOCAL_MODULE"
echo "  Dataset: $DATASET"
echo "  Learning Rate: $LR"
echo "  Mu: $MU"
echo "  Alpha: $ALPHA"
echo "  GPU ID: $GPU_ID"
echo "  Seed: $SEED"
echo "  Log File: $LOG_FILE"
echo "============================================"

# 运行训练命令
nohup python train.py \
    --local_module="$LOCAL_MODULE" \
    --dataset="$DATASET" \
    --lr_local_training="$LR" \
    --mu="$MU" \
    --alpha="$ALPHA" \
    --gpu_id="$GPU_ID" \
    --seed="$SEED" \
    > "$LOG_FILE" 2>&1 &

# 获取后台进程ID
PID=$!
echo "训练已启动，进程 ID: $PID"

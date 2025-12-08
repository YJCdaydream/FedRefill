#!/bin/bash

# # 实验1
# echo "开始运行实验1: alpha=0.1"  
# # to
# nohup python train.py --dataset='CIFAR10' --local_module=my --lr_local_training=0.02 --alpha=0.1 --gpu_id=0 > results/CIFAR10/logs/CIFAR10_local=fixmatch_lr0.3_alpha=0.1_seed=7.log 2>&1 &
# PID1=$!
# wait $PID1

# # 实验2
# echo "开始运行实验2: alpha=0.1"
# nohup python train.py --dataset='CIFAR10' --local_module=fixmatch --lr_local_training=0.02 --alpha=0.1 --gpu_id=0 > results/CIFAR10/logs/CIFAR10_local=fixmatch_lr0.3_alpha=0.5_seed=7.log 2>&1 &
# # nohup python abioneteacher.py --dataset='CIFAR10' --alpha=0.1 > abioneteacher.log 2>&1 
# PID2=$!
# wait $PID2

# echo "开始运行实验2: alpha=0.1"
# nohup python train.py --dataset='CIFAR10' --local_module=saga  --lr_local_training=0.02 --alpha=0.5 --gpu_id=0  > sage.log 2>&1 &
# nohup python train.py --dataset='CIFAR100' --local_module=sage --lr_local_training=0.1 --alpha=0.1 --gpu_id=0 > results/CIFAR100/logs/CIFAR100_local=sage_lr0.1_alpha=0.1_seed=7.log 2>&1 &
# PID3=$!
# wait $PID3

# echo "所有实验完成!"
# nohup python train.py \
#         --local_module=sage \
#         --dataset='CIFAR100' \
#         --lr_local_training=0.1 \
#         --mu=7  \
#         --alpha=0.1 \
#         --gpu_id=0 \
#         > results/CIFAR100/logs/CIFAR100_local=sage_lr0.1_alpha=0.1_seed=7.log 2>&1 &

#nohup ./1.sh > run_all.log 2>&1 &

# nohup python pfr.py  > ./prf.log 2>&1 &

# nohup python 1.py  > ./1.log 2>&1 &

#!/bin/bash

# # 实验1
# echo "开始运行实验1: alpha=0.1"  
# # to
# nohup python train.py --dataset='CIFAR10' --local_module=my --lr_local_training=0.02 --alpha=0.1 --gpu_id=0 > results/CIFAR10/logs/CIFAR10_local=fixmatch_lr0.3_alpha=0.1_seed=7.log 2>&1 &
# PID1=$!
# wait $PID1

# # 实验2
# echo "开始运行实验2: alpha=0.1"
# nohup python train.py --dataset='CIFAR10' --local_module=fixmatch --lr_local_training=0.02 --alpha=0.1 --gpu_id=0 > results/CIFAR10/logs/CIFAR10_local=fixmatch_lr0.3_alpha=0.5_seed=7.log 2>&1 &
# # nohup python abioneteacher.py --dataset='CIFAR10' --alpha=0.1 > abioneteacher.log 2>&1 
# PID2=$!
# wait $PID2

# echo "开始运行实验2: alpha=0.1"
# nohup python train.py --dataset='CIFAR10' --local_module=saga  --lr_local_training=0.02 --alpha=0.5 --gpu_id=0  > sage.log 2>&1 &
# nohup python train.py --dataset='CIFAR100' --local_module=sage --lr_local_training=0.1 --alpha=0.1 --gpu_id=0 > results/CIFAR100/logs/CIFAR100_local=sage_lr0.1_alpha=0.1_seed=7.log 2>&1 &
# PID3=$!
# wait $PID3

# echo "所有实验完成!"
# nohup python train.py \
#         --local_module=sage \
#         --dataset='CIFAR100' \
#         --lr_local_training=0.1 \
#         --mu=7  \
#         --alpha=0.1 \
#         --gpu_id=0 \
#         > results/CIFAR100/logs/CIFAR100_local=sage_lr0.1_alpha=0.1_seed=7.log 2>&1 &

#nohup ./1.sh > run_all.log 2>&1 &

# nohup python pfr.py  > ./prf.log 2>&1 &

# nohup python 1.py  > ./1.log 2>&1 &


# ============================================
# 模型配置列表 - 直接修改这里添加新模型
# ============================================
declare -a MODELS=("InterLUDE" "sage" "fixmatch")

# 其他配置参数
DATASET='CIFAR100'
LOG_DIR="results/${DATASET}/logs"


echo "========================================="
echo "开始运行联邦学习实验"
echo "数据集: ${DATASET}"
echo "学习率: 0.05"
echo "GPU: 0"
echo "模型数量: ${#MODELS[@]}"
echo "========================================="

# ============================================
# 循环遍历所有模型
# ============================================
for i in "${!MODELS[@]}"; do
    MODEL="${MODELS[$i]}"
    
    # 生成日志文件名
    LOG_FILE="${LOG_DIR}/${MODEL}.log"
    
    # 打印实验信息
    echo ""
    echo "========== 实验 $((i+1))/${#MODELS[@]} =========="
    echo "模型: ${MODEL}"
    echo "日志文件: ${LOG_FILE}"
    echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
    
    # 执行训练
    nohup python train.py \
        --dataset="${DATASET}" \
        --local_module="${MODEL}" \
        > "${LOG_FILE}" 2>&1 &
    
    PID=$!
    echo "进程 ID: ${PID}"
    
    # 等待本次实验完成
    wait $PID
    
    echo "完成时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=========================================="
done

echo ""
echo "========================================="
echo "所有实验完成！"
echo "========================================="

# # ============================================
# # 模型配置列表 - 直接修改这里添加新模型
# # ============================================
# declare -a MODELS=("InterLUDE" "sage" "fixmatch")
# declare -a ALPHAS=("0.1" "0.1" "0.1")

# # 其他配置参数
# DATASET='CIFAR100'
# LR=0.05
# GPU_ID=0
# LOG_DIR="results/${DATASET}/logs"

# # 创建日志目录
# mkdir -p "${LOG_DIR}"

# echo "========================================="
# echo "开始运行联邦学习实验"
# echo "数据集: ${DATASET}"
# echo "学习率: ${LR}"
# echo "GPU: ${GPU_ID}"
# echo "模型数量: ${#MODELS[@]}"
# echo "========================================="

# # ============================================
# # 循环遍历所有模型
# # ============================================
# for i in "${!MODELS[@]}"; do
#     MODEL="${MODELS[$i]}"
#     ALPHA="${ALPHAS[$i]}"
    
#     # 生成日志文件名
#     LOG_FILE="${LOG_DIR}/${DATASET}_local=${MODEL}_alpha=${ALPHA}_seed=7.log"
    
#     # 打印实验信息
#     echo ""
#     echo "========== 实验 $((i+1))/${#MODELS[@]} =========="
#     echo "模型: ${MODEL}"
#     echo "Alpha: ${ALPHA}"
#     echo "日志文件: ${LOG_FILE}"
#     echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
    
#     # 执行训练
#     nohup python train.py \
#         --dataset="${DATASET}" \
#         --local_module="${MODEL}" \
#         --lr_local_training="${LR}" \
#         --alpha="${ALPHA}" \
#         --gpu_id="${GPU_ID}" \
#         > "${LOG_FILE}" 2>&1 &
    
#     PID=$!
#     echo "进程 ID: ${PID}"
    
#     # 等待本次实验完成
#     wait $PID
    
#     echo "完成时间: $(date '+%Y-%m-%d %H:%M:%S')"
#     echo "=========================================="
# done

# echo ""
# echo "========================================="
# echo "所有实验完成！"
# echo "========================================="
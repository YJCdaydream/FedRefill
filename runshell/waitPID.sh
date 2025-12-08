#!/bin/bash

# 等待指定进程结束的函数
wait_for_process() {
    local pid=$1
    echo "开始等待进程 $pid 结束..."
    
    # 循环检查进程是否存在
    while kill -0 $pid 2>/dev/null; do
        sleep 5  # 每 5 秒检查一次
    done
    
    echo "进程 $pid 已结束"
}

# 等待进程 20033（如果存在）
TARGET_PID=20033

if kill -0 $TARGET_PID 2>/dev/null; then
    wait_for_process $TARGET_PID
else
    echo "进程 $TARGET_PID 不存在或已结束"
fi

echo "完成等待时间: $(date '+%Y-%m-%d %H:%M:%S')"

# 启动新的训练任务
echo "启动新的训练任务..."
nohup python train.py \
    --dataset='CIFAR10' \
    --local_module=sage \
    > results/CIFAR10/logs/sage1.log 2>&1 &

PID=$!
echo "新任务已启动，进程 ID: $PID"
echo "启动时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "查看日志: tail -f results/CIFAR10/logs/CIFAR10_local=sage_lr0.1_alpha=0.1_seed=7.log"

import re
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

def parse_log(log_file):
    """从日志文件中解析 round 和 accuracy"""
    rounds, accs = [], []
    pattern = re.compile(r'round\s+(\d+)\s+accuracy:\s*([\d.]+)')

    with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                rounds.append(int(match.group(1)))
                accs.append(float(match.group(2)))

    if len(accs) == 0:
        print(f"[警告] 文件 {log_file} 中没有找到数据")
        return None

    df = pd.DataFrame({'round': rounds, 'acc': accs})
    max_acc = df['acc'].max()
    max_round = df.loc[df['acc'].idxmax(), 'round']
    print(f"文件 {log_file} -> {len(rounds)} 条记录，最大值 round={max_round}, acc={max_acc}")
    return df


if __name__ == '__main__':
    # ========= 配置数据集目录 =========
    dataset_name = 'CIFAR100'  # 可修改为 CIFAR10, CIFAR100 等
    results_base = Path('./results')
    dataset_dir = results_base / dataset_name
    logs_dir = dataset_dir / 'logs'
    
    # 检查目录是否存在
    if not logs_dir.exists():
        raise RuntimeError(f"日志目录不存在: {logs_dir}")
    
    # ========= 自动扫描所有 .log 文件 =========
    log_files = sorted(logs_dir.glob('*.log'))
    
    if not log_files:
        raise RuntimeError(f"在 {logs_dir} 中没有找到任何 .log 文件")
    
    print(f"找到 {len(log_files)} 个日志文件:")
    for log_file in log_files:
        print(f"  - {log_file.name}")
    
    # ========= 解析所有文件 =========
    dfs = []
    labels = []
    for path in log_files:
        df = parse_log(str(path))
        if df is None:
            print(f"[警告] 跳过文件 {path.name}（无有效数据）")
            continue
        dfs.append(df)
        labels.append(path.stem)  # 只在有效数据时添加标签
    
    if not dfs:
        raise RuntimeError("所有日志文件都没有有效数据，请检查正则或日志格式。")

    # ========= 只展示前多少轮 =========
    max_round_to_show = 1500  # 自己改，比如 100, 200, 300 ...

    dfs_show = []
    valid_labels = []
    for i, df in enumerate(dfs):
        df_show = df[df['round'] <= max_round_to_show].copy()
        if df_show.empty:
            print(f"[警告] 文件 {labels[i]} 在 round <= {max_round_to_show} 范围内没有有效数据，跳过")
            continue
        dfs_show.append(df_show)
        valid_labels.append(labels[i])

    # ========= 生成对比图 =========
    plt.figure(figsize=(10, 6))

    for df_show, label in zip(dfs_show, valid_labels):
        plt.plot(df_show['round'], df_show['acc'], label=label, linewidth=1.2)

    plt.title(f'{dataset_name} Accuracy Comparison')
    plt.xlabel('Round')
    plt.ylabel('Accuracy')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()

    # 将图表保存到数据集目录下
    out_file = dataset_dir / 'accuracy_comparison.png'
    plt.savefig(out_file, dpi=300)
    print(f"📌 对比图已保存到：{out_file}")

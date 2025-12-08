import re
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# export PYTHONIOENCODING=utf-8
def parse_log(log_file):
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
        return None, None, None

    max_acc = max(accs)
    max_round = rounds[accs.index(max_acc)]
    print(f"文件 {log_file} -> {len(rounds)} 条记录，最大值 round={max_round}, acc={max_acc}")

    return pd.DataFrame({'round': rounds, 'acc': accs}), max_round, max_acc


if __name__ == '__main__':
    # ========= 配置两个文件路径 =========
    log1 = 'results/CIFAR100/logs/sage.log'
    log2 = 'results/CIFAR100/logs/InterLUDE.log'  # 第二个文件

    # ========= 解析两个文件 =========
    df1, max_round1, max_acc1 = parse_log(log1)
    df2, max_round2, max_acc2 = parse_log(log2)

    if df1 is None or df2 is None:
        raise RuntimeError("日志文件中没有有效数据，请检查正则或日志格式。")

    # ========= 只展示前多少轮（自己指定）=========
    # 改这里就能控制展示轮数，比如 100、200、300...
    max_round_to_show = 1500

    df1_show = df1[df1['round'] <= max_round_to_show].copy()
    df2_show = df2[df2['round'] <= max_round_to_show].copy()

    if df1_show.empty or df2_show.empty:
        raise RuntimeError(f"在 round <= {max_round_to_show} 范围内没有有效数据，请检查日志或 max_round_to_show 设置。")

    # ========= 曲线对比图 =========
    plt.figure(figsize=(10, 6))

    # 绘制曲线（使用裁剪后的数据）
    plt.plot(df1_show['round'], df1_show['acc'], label='Log1', linewidth=1.2)
    plt.plot(df2_show['round'], df2_show['acc'], label='Log2', linewidth=1.2)

    # 在展示范围内，标记各自的最大点
    max_acc1_show = df1_show['acc'].max()
    max_round1_show = df1_show.loc[df1_show['acc'].idxmax(), 'round']
    plt.scatter([max_round1_show], [max_acc1_show], s=10)
    plt.text(max_round1_show, max_acc1_show, f"{max_acc1_show:.4f}")

    max_acc2_show = df2_show['acc'].max()
    max_round2_show = df2_show.loc[df2_show['acc'].idxmax(), 'round']
    plt.scatter([max_round2_show], [max_acc2_show], s=10)
    plt.text(max_round2_show, max_acc2_show, f"{max_acc2_show:.4f}")

    plt.title('Accuracy Comparison')
    plt.xlabel('Round')
    plt.ylabel('Accuracy')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()

    # 保存图片
    out_file = './compare.png'
    plt.savefig(out_file, dpi=300)
    print(f"📌 对比图已保存到：{out_file}")

    # ========= 计算每轮差值并绘制差值图 =========
    # 只对两个日志都存在的 round（且在展示范围内）计算差值
    diff_df = pd.merge(df1_show, df2_show, on='round', how='inner', suffixes=('_1', '_2'))
    diff_df['diff'] = diff_df['acc_1'] - diff_df['acc_2']  # Log1 - Log2

    # 打印前几行看一下
    print("\n每轮 accuracy 差值（Log1 - Log2）前几行：")
    print(diff_df.head())

    # 保存差值到 CSV
    diff_csv = './acc_diff.csv'
    diff_df.to_csv(diff_csv, index=False, encoding='utf-8-sig')
    print(f"📄 每轮差值已保存到：{diff_csv}")

    # 绘制差值曲线
    plt.figure(figsize=(10, 6))
    plt.plot(diff_df['round'], diff_df['diff'], linewidth=1.2)
    plt.axhline(0.0, linestyle='--', alpha=0.6)  # 0 轴参考线

    # 标记差值绝对值最大的点（在展示范围内）
    max_abs_idx = diff_df['diff'].abs().idxmax()
    max_abs_round = diff_df.loc[max_abs_idx, 'round']
    max_abs_diff = diff_df.loc[max_abs_idx, 'diff']

    plt.scatter([max_abs_round], [max_abs_diff], s=60)
    plt.text(max_abs_round, max_abs_diff, f"{max_abs_diff:.4f}")

    plt.title('Accuracy Difference (Log1 - Log2)')
    plt.xlabel('Round')
    plt.ylabel('Accuracy Difference')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    diff_png = './compare_diff.png'
    plt.savefig(diff_png, dpi=300)
    print(f"📌 差值曲线图已保存到：{diff_png}")

    # ========= 打印差值最大的轮次和数值 =========
    print(f"\n✨ 差值绝对值最大出现在 round = {max_abs_round}, diff = {max_abs_diff:.6f} (Log1 - Log2)")

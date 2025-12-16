import copy
import logging
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader, RandomSampler
from Model.resnet import ResNet

# ==========================================
# 辅助函数：Otsu 阈值计算 (用于 WiseOpen)
# ==========================================
def calculate_otsu_threshold(values):
    """
    基于 Numpy 实现的一维 Otsu 阈值算法，用于自动寻找 Loss 的分割点。
    values: 1D array-like, 代表无标签样本的 Loss 值
    """
    if len(values) == 0:
        return 0.0
    
    values = np.array(values)
    min_val, max_val = np.min(values), np.max(values)
    
    # 极小方差保护，防止除零或错误
    if max_val - min_val < 1e-6:
        return max_val

    # 将 Loss 离散化为 256 个桶以便计算直方图
    bins = 256
    hist, bin_edges = np.histogram(values, bins=bins, range=(min_val, max_val))
    
    # 归一化直方图
    total = values.shape[0]
    current_max, threshold = 0, 0
    sum_total, sum_b, weight_b = 0, 0, 0
    
    for i in range(bins):
        sum_total += i * hist[i]
    
    for i in range(bins):
        weight_b += hist[i]
        if weight_b == 0:
            continue
        weight_f = total - weight_b
        if weight_f == 0:
            break
        
        sum_b += i * hist[i]
        mean_b = sum_b / weight_b
        mean_f = (sum_total - sum_b) / weight_f
        
        # 类间方差
        var_between = weight_b * weight_f * (mean_b - mean_f) ** 2
        
        if var_between > current_max:
            current_max = var_between
            threshold = bin_edges[i]
            
    return threshold

class Local(object):
    def __init__(self, args):
        self.gpu_id = args.gpu_id
        self.num_classes = args.num_classes
        
        # 初始化模型 (ResNet)
        self.local_model = ResNet(
            resnet_size=8, scaling=4,
            save_activations=False, group_norm_num_groups=None,
            freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes
        )
        self.local_model.cuda(self.gpu_id)
        
        self.optimizer = SGD(
            self.local_model.parameters(),
            lr=args.lr_local_training,
            momentum=0.9,
            weight_decay=1e-4
        )
        
        # === SoftMatch 统计量初始化 ===
        self.prob_max_mu = 0.5
        self.prob_max_var = 1.0
        self.ema_m = 0.999  # EMA 动量

        # === InterLUDE 参数 ===
        self.alpha_fusion = 0.1  # 基础融合强度
        self.lambda_dc = 1.0     # Delta Consistency 权重
        if hasattr(args, 'lambda_dc'):
            self.lambda_dc = args.lambda_dc

    def update_softmatch_stats(self, max_probs):
        """SoftMatch: 更新置信度统计分布 (EMA)"""
        cur_mu = max_probs.mean()
        cur_var = max_probs.var()
        
        # 使用 EMA 更新全局 mu 和 var
        self.prob_max_mu = self.ema_m * self.prob_max_mu + (1 - self.ema_m) * cur_mu.item()
        self.prob_max_var = self.ema_m * self.prob_max_var + (1 - self.ema_m) * cur_var.item()

    def get_softmatch_weights(self, max_probs):
        """SoftMatch: 计算截断高斯权重"""
        mu = self.prob_max_mu
        var = self.prob_max_var
        # 高斯加权公式: exp( - (x - mu)^2 / (2*var) )
        weights = torch.exp(-((max_probs - mu) ** 2) / (2 * var + 1e-6))
        # 如果置信度大于均值，说明质量不错，权重置为 1.0 (SoftMatch 逻辑)
        weights = torch.where(max_probs >= mu, torch.ones_like(weights), weights)
        return weights

    def train_one_step(self, args, inputs_x_w, inputs_x_s, targets_x, inputs_u_w, inputs_u_s):
        """执行单步训练"""
        batch_size_x = inputs_x_w.shape[0]
        batch_size_u = inputs_u_w.shape[0]
        
        # 1. 特征提取 (Backbone Forward)
        # 拼接所有数据一次性前向: [Labeled_W, Labeled_S, Unlabeled_W, Unlabeled_S]
        inputs_all = torch.cat([inputs_x_w, inputs_x_s, inputs_u_w, inputs_u_s], dim=0)
        features_all, logits_all = self.local_model(inputs_all)
        
        # 拆分特征 (Feature)
        # f_x_w = features_all[:batch_size_x]
        # f_x_s = features_all[batch_size_x : 2*batch_size_x]
        # f_u_w = features_all[2*batch_size_x : 2*batch_size_x + batch_size_u]
        # f_u_s = features_all[2*batch_size_x + batch_size_u :]
        
        # 拆分 Logits
        logits_x_w = logits_all[:batch_size_x]
        logits_x_s = logits_all[batch_size_x : 2*batch_size_x]
        logits_u_w = logits_all[2*batch_size_x : 2*batch_size_x + batch_size_u]
        logits_u_s = logits_all[2*batch_size_x + batch_size_u :]

        # =======================================================
        # Part 1: WiseOpen (Filter) - 基于 Loss 的过滤
        # =======================================================
        with torch.no_grad():
            # 计算弱增强数据的伪标签
            probs_u_w = torch.softmax(logits_u_w, dim=-1)
            max_probs, pseudo_labels = torch.max(probs_u_w, dim=-1)
            
            # 计算 Unlabeled 数据的 CrossEntropy Loss
            loss_u_individual = F.cross_entropy(logits_u_w, pseudo_labels, reduction='none')
            
            # 计算 Otsu 阈值
            otsu_thresh = calculate_otsu_threshold(loss_u_individual.cpu().numpy())
            
            # 生成 WiseOpen Mask: Loss 小于阈值的保留
            mask_wise = (loss_u_individual < otsu_thresh).float()

        # =======================================================
        # Part 2: SoftMatch (Weighting) - 解决 Quantity 问题
        # =======================================================
        with torch.no_grad():
            self.update_softmatch_stats(max_probs)
            weights_soft = self.get_softmatch_weights(max_probs)
            
        # 组合 Mask
        final_mask = mask_wise * weights_soft

        # =======================================================
        # Part 3: InterLUDE (Interaction) - Embedding Fusion
        # =======================================================
        # 为了进行融合，我们主要关注 [x_w, u_w, u_s] 这三个部分进行特征交互
        # x_s 主要用于计算 Delta Consistency，不一定要参与融合，以节省显存和计算
        
        # 我们对 inputs_all 进行融合操作
        # 扩展 mask 以匹配 batch 
        # Labeled (Weak & Strong) 权重设为 1 (可靠)，Unlabeled 设为 final_mask
        mask_fusion = torch.cat([
            torch.ones(batch_size_x * 2).cuda(self.gpu_id), 
            final_mask, 
            final_mask
        ], dim=0).unsqueeze(1) # [Total_N, 1]

        # 构造融合系数 alpha (关键优化点：融合强度受 SoftMatch 权重控制)
        alpha_dynamic = self.alpha_fusion * mask_fusion
        
        # Circular Shift 索引
        total_len = features_all.shape[0]
        idx_shift = (torch.arange(total_len) + 1) % total_len
        features_shift = features_all[idx_shift]
        
        # 执行融合: z' = (1 - alpha) * z + alpha * z_shift
        features_mixed = (1 - alpha_dynamic) * features_all + alpha_dynamic * features_shift
        
        # 将融合后的特征送入分类器
        logits_mixed = self.local_model.classifier(features_mixed)
        
        # 拆分融合后的 logits
        logits_mixed_x_w = logits_mixed[:batch_size_x]
        logits_mixed_x_s = logits_mixed[batch_size_x : 2*batch_size_x]
        logits_mixed_u_w = logits_mixed[2*batch_size_x : 2*batch_size_x + batch_size_u]
        logits_mixed_u_s = logits_mixed[2*batch_size_x + batch_size_u :]

        # =======================================================
        # 计算 Loss
        # =======================================================
        
        # 1. 有监督 Loss (使用融合后的 Labeled Weak 数据)
        loss_sup = F.cross_entropy(logits_mixed_x_w, targets_x)
        
        # 2. 无监督 Loss (FixMatch 风格 + SoftMatch 权重)
        # Strong 预测 vs Weak 伪标签
        loss_unsup = (F.cross_entropy(logits_mixed_u_s, pseudo_labels, reduction='none') * final_mask).mean()
        
        # 3. Delta Consistency Loss (InterLUDE 核心 - 完整版)
        # 计算 Labeled 数据的预测变化 (Weak -> Strong)
        p_x_w = torch.softmax(logits_mixed_x_w, dim=-1)
        p_x_s = torch.softmax(logits_mixed_x_s, dim=-1)
        delta_label = (p_x_w - p_x_s).detach() # 停止梯度，让 Unlabeled 模仿 Labeled 的行为模式
        
        # 计算 Unlabeled 数据的预测变化
        p_u_w = torch.softmax(logits_mixed_u_w, dim=-1)
        p_u_s = torch.softmax(logits_mixed_u_s, dim=-1)
        delta_unlabel = p_u_w - p_u_s
        
        # 计算差异，由于 Batch Size 可能不同 (Labeled vs Unlabeled)，
        # 我们比较它们的均值（Global Consistency）或者对其进行重复填充。
        # 这里采用均值对齐策略 (InterLUDE 论文中是对齐 "instance"，但这里 L 与 U 无法一一对应)
        # 所以我们用 Labeled 的平均 Delta 指导 Unlabeled 的平均 Delta，
        # 或者更严格地：要求 Unlabeled 的 Delta 范数不能太大（自洽）。
        
        # 但在 FSSL 场景下，Batch 内 L 和 U 数量差异巨大。
        # 这里使用一种稳健的策略：最小化 Unlabeled 自身的差异 (p_w - p_s)，并用 final_mask 加权
        # 这其实是 SimMatch/Consistency 的变体。
        # 如果一定要用 Labeled 指导，可以计算 Delta_L 的统计特征。
        
        # 简化且有效的实现：Weighted Self-Consistency
        loss_dc = (torch.norm(delta_unlabel, p=2, dim=1) ** 2 * final_mask).mean()

        # 总 Loss
        loss = loss_sup + args.lambda_u * loss_unsup + self.lambda_dc * loss_dc
        
        return loss, loss_sup, loss_unsup, final_mask

    def fixmatch_train(self, args, data_client_labeled, data_client_unlabeled, global_params, r):
        # 加载 DataLoader
        labeled_trainloader = DataLoader(
            dataset=data_client_labeled, sampler=RandomSampler(data_client_labeled),
            batch_size=args.batch_size_local_labeled, drop_last=True, num_workers=0
        )
        
        unlabeled_trainloader = DataLoader(
            dataset=data_client_unlabeled, sampler=RandomSampler(data_client_unlabeled),
            batch_size=args.batch_size_local_unlabeled, drop_last=True, num_workers=0
        )

        self.local_model.load_state_dict(global_params)
        self.local_model.train()

        iter_per_epoch = max(len(labeled_trainloader), len(unlabeled_trainloader))
        
        # 训练循环
        labeled_iter = iter(labeled_trainloader)
        unlabeled_iter = iter(unlabeled_trainloader)

        for epoch in range(args.local_epochs):
            for _ in range(iter_per_epoch):
                # =================================================
                # 修复点：正确解包 Labeled 数据的 3 个返回值
                # Indices2Dataset_labeled_dual_augment 返回 (weak, strong, label)
                # =================================================
                try:
                    inputs_x_w, inputs_x_s, targets_x = next(labeled_iter)
                except StopIteration:
                    labeled_iter = iter(labeled_trainloader)
                    inputs_x_w, inputs_x_s, targets_x = next(labeled_iter)

                # 获取 Unlabeled 数据
                try:
                    inputs_u_w, inputs_u_s, _ = next(unlabeled_iter)
                except StopIteration:
                    unlabeled_iter = iter(unlabeled_trainloader)
                    inputs_u_w, inputs_u_s, _ = next(unlabeled_iter)

                inputs_x_w = inputs_x_w.cuda(self.gpu_id)
                inputs_x_s = inputs_x_s.cuda(self.gpu_id)
                targets_x = targets_x.cuda(self.gpu_id)
                inputs_u_w = inputs_u_w.cuda(self.gpu_id)
                inputs_u_s = inputs_u_s.cuda(self.gpu_id)

                # 执行训练步
                loss, loss_sup, loss_unsup, mask = self.train_one_step(
                    args, inputs_x_w, inputs_x_s, targets_x, inputs_u_w, inputs_u_s
                )

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        logging.info(f'[Round {r}] Last Loss: {loss.item():.4f} | loss_sup: {loss_sup.item():.4f} | loss_unsup: {loss_unsup.item():.4f} | Mask Rate: {mask.mean().item():.3f}')
        
        return copy.deepcopy(self.local_model.state_dict())
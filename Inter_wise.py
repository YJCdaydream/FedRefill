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

# 版本一，使用的local model来计算unlabelled data的predicate
# 版本二，-》本地两个model（local， global） global 来预测
# 判断混合数据是否有效
# 判断增量一致性是否有效


# ==========================================
# 辅助函数：Otsu 阈值计算 (WiseOpen 核心)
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
        
        # === InterLUDE 参数 ===
        self.alpha_fusion = 0.1  # 基础融合强度
        self.lambda_dc = 1.0     # Delta Consistency 权重
        if hasattr(args, 'lambda_dc'):
            self.lambda_dc = args.lambda_dc

        # === 移除 SoftMatch 相关的统计变量 ===

    def train_one_step(self, args, inputs_x_w, inputs_x_s, targets_x, inputs_u_w, inputs_u_s):
        """执行单步训练"""
        batch_size_x = inputs_x_w.shape[0]
        batch_size_u = inputs_u_w.shape[0]
        
        # 1. 特征提取 (Backbone Forward)
        # 拼接所有数据一次性前向: [Labeled_W, Labeled_S, Unlabeled_W, Unlabeled_S]
        inputs_all = torch.cat([inputs_x_w, inputs_x_s, inputs_u_w, inputs_u_s], dim=0)
        features_all, logits_all = self.local_model(inputs_all)
        
        # 拆分 Logits 用于计算 Mask
        logits_u_w = logits_all[2*batch_size_x : 2*batch_size_x + batch_size_u]

        # =======================================================
        # Part 1: WiseOpen (Filter) - 基于 Loss 的硬过滤
        # =======================================================
        with torch.no_grad():
            # 计算弱增强数据的伪标签
            probs_u_w = torch.softmax(logits_u_w, dim=-1)
            max_probs, pseudo_labels = torch.max(probs_u_w, dim=-1)
            
            # 计算 Unlabeled 数据的 CrossEntropy Loss (作为不确定性/OOD 指标)
            loss_u_individual = F.cross_entropy(logits_u_w, pseudo_labels, reduction='none')
            
            # 计算 Otsu 阈值 (WiseOpen 核心逻辑)
            otsu_thresh = calculate_otsu_threshold(loss_u_individual.cpu().numpy())
            
            # 生成 WiseOpen Mask: Loss 小于阈值的保留 (认为是 Clean 数据)
            # 大于阈值的认为是 OOD 或 错误标签，mask 置为 0
            mask_wise = (loss_u_individual < otsu_thresh).float()

        # =======================================================
        # Part 2: InterLUDE (Interaction) - Embedding Fusion
        # =======================================================
        # 这里的 final_mask 直接等于 WiseOpen 的 mask，没有 SoftMatch 的加权
        final_mask = mask_wise 

        # 扩展 mask 以匹配 batch 
        # Labeled (Weak & Strong) 权重设为 1 (可靠)，Unlabeled 设为 final_mask
        # 如果 mask 为 0，说明数据不干净，alpha 将变为 0，不参与特征混合
        mask_fusion = torch.cat([
            torch.ones(batch_size_x * 2).cuda(self.gpu_id), 
            final_mask, 
            final_mask
        ], dim=0).unsqueeze(1) # [Total_N, 1]

        # 构造融合系数 alpha
        alpha_dynamic = self.alpha_fusion * mask_fusion
        
        # Circular Shift 索引 (特征错位混合)
        total_len = features_all.shape[0]
        idx_shift = (torch.arange(total_len) + 1) % total_len
        features_shift = features_all[idx_shift]
        
        # 执行融合: z' = (1 - alpha) * z + alpha * z_shift
        # 如果 alpha 为 0，则 z' = z (无变化)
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
        
        # 2. 无监督 Loss (FixMatch 风格)
        # Strong 预测 vs Weak 伪标签，只计算通过 WiseOpen 筛选的数据
        loss_unsup = (F.cross_entropy(logits_mixed_u_s, pseudo_labels, reduction='none') * final_mask).mean()
        
        # 3. Delta Consistency Loss (InterLUDE 核心)
        # 计算 Unlabeled 数据的预测变化 (Weak -> Strong)
        p_u_w = torch.softmax(logits_mixed_u_w, dim=-1)
        p_u_s = torch.softmax(logits_mixed_u_s, dim=-1)
        delta_unlabel = p_u_w - p_u_s
        
        # InterLUDE Delta Loss: 最小化 Unlabeled 数据在强弱增强下的预测差异
        # 仅对通过 WiseOpen 筛选的数据生效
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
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

# Otsu 阈值计算 (保持不变)
def calculate_otsu_threshold(values):
    if len(values) == 0: return 0.0
    values = np.array(values)
    min_val, max_val = np.min(values), np.max(values)
    if max_val - min_val < 1e-6: return max_val
    bins = 256
    hist, bin_edges = np.histogram(values, bins=bins, range=(min_val, max_val))
    total = values.shape[0]
    current_max, threshold = 0, 0
    sum_total, sum_b, weight_b = 0, 0, 0
    for i in range(bins):
        sum_total += i * hist[i]
    for i in range(bins):
        weight_b += hist[i]
        if weight_b == 0: continue
        weight_f = total - weight_b
        if weight_f == 0: break
        sum_b += i * hist[i]
        mean_b = sum_b / weight_b
        mean_f = (sum_total - sum_b) / weight_f
        var_between = weight_b * weight_f * (mean_b - mean_f) ** 2
        if var_between > current_max:
            current_max = var_between
            threshold = bin_edges[i]
    return threshold

class Local(object):
    def __init__(self, args):
        self.gpu_id = args.gpu_id
        self.num_classes = args.num_classes
        
        # 初始化模型
        self.local_model = ResNet(
            resnet_size=8, scaling=4, save_activations=False, 
            group_norm_num_groups=None, freeze_bn=False, freeze_bn_affine=False, 
            num_classes=args.num_classes
        )
        self.local_G = ResNet(
            resnet_size=8, scaling=4, save_activations=False, 
            group_norm_num_groups=None, freeze_bn=False, freeze_bn_affine=False, 
            num_classes=args.num_classes
        )
        
        self.local_model.cuda(self.gpu_id)
        self.local_G.cuda(self.gpu_id)
        self.criterion = CrossEntropyLoss().cuda(args.gpu_id)
        
        self.optimizer = SGD(
            self.local_model.parameters(),
            lr=args.lr_local_training,
            momentum=0.9,
            weight_decay=1e-4
        )
        
        # Mixup 参数
        self.mixup_alpha = 0.75 

    def train_one_step(self, args, inputs_x_w, inputs_x_s, targets_x, inputs_u_w, inputs_u_s):
        batch_size_x = inputs_x_w.shape[0]
        batch_size_u = inputs_u_w.shape[0]

        # =======================================================
        # Part 1: WiseOpen 筛选 & 计算 Global Loss
        # =======================================================
        with torch.no_grad():
            _, logits_u_w_global = self.local_G(inputs_u_w)
            probs_u_w_global = torch.softmax(logits_u_w_global, dim=-1)
            _, pseudo_labels_global = torch.max(probs_u_w_global, dim=-1)
            
            # 获取每个样本的 Loss
            loss_u_individual_global = F.cross_entropy(logits_u_w_global, pseudo_labels_global, reduction='none')
            
            # 计算阈值
            otsu_thresh = calculate_otsu_threshold(loss_u_individual_global.cpu().numpy())
            
            # Mask=1 (Clean/Retain), Mask=0 (Dirty/Discard)
            mask_wise = (loss_u_individual_global < otsu_thresh).float()

        # =======================================================
        # Part 2: 安全填充 (Safe Filling with Hard Mixup)
        # 用 "Clean Hard" + "Labeled" 填补 "Dirty" 的坑
        # =======================================================
        
        # 1. 识别索引
        dirty_indices = (mask_wise == 0).nonzero(as_tuple=True)[0]
        clean_indices = (mask_wise == 1).nonzero(as_tuple=True)[0]
        
        num_dirty = len(dirty_indices)
        num_clean = len(clean_indices)
        
        # 准备修改 inputs_u_s (这是实际用于训练输入的数据)
        inputs_u_s_filled = inputs_u_s.clone()
        
        # 只有当既有空坑，又有干净素材，还有有标签数据时，才进行填充
        if num_dirty > 0 and num_clean > 0 and batch_size_x > 0:
            
            # --- 步骤 A: 挑选 Clean Hard Samples (难样本挖掘) ---
            # 获取 Clean 样本的 Loss
            clean_losses = loss_u_individual_global[clean_indices]
            # 对 Loss 排序 (从大到小)，取前 k 个 (k = num_dirty)
            # 如果 num_dirty > num_clean，则需要重复采样
            
            if num_dirty <= num_clean:
                # 够用：选 Loss 最大的前 num_dirty 个
                _, topk_idx = torch.topk(clean_losses, k=num_dirty)
                hard_clean_indices = clean_indices[topk_idx]
            else:
                # 不够用：先全拿，剩下随机补
                # 或者简单点：直接随机重复采样，但按 Loss 概率加权
                # 这里为了性能，直接用 replacement=True 的随机采样
                rand_select = torch.randint(0, num_clean, (num_dirty,)).cuda(self.gpu_id)
                hard_clean_indices = clean_indices[rand_select]
                
            # --- 步骤 B: 挑选 Labeled Samples ---
            rand_labeled_indices = torch.randint(0, batch_size_x, (num_dirty,)).cuda(self.gpu_id)
            
            # --- 步骤 C: Mixup 制作填充物 ---
            # Mixup 系数
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            lam = max(lam, 1 - lam) # 确保 lam >= 0.5, 让 Labeled 占主导
            
            inputs_hard_clean = inputs_u_s[hard_clean_indices] # 用 Strong Aug
            inputs_labeled = inputs_x_w[rand_labeled_indices]  # 用 Weak Aug (标准做法)
            
            # 混合
            mixed_inputs = lam * inputs_labeled + (1 - lam) * inputs_hard_clean
            
            # --- 步骤 D: 填坑 ---
            inputs_u_s_filled[dirty_indices] = mixed_inputs
            
            # --- 步骤 E: 记录填充位置对应的 Target (用于算 Loss) ---
            # 我们记录 Labeled 数据的 Target
            targets_for_filled = targets_x[rand_labeled_indices]
            
        # =======================================================
        # Part 3: 正向传播
        # =======================================================
        inputs_all = torch.cat([inputs_x_w, inputs_x_s, inputs_u_w, inputs_u_s_filled], dim=0)
        _, logits_all = self.local_model(inputs_all)
        
        logits_x_w = logits_all[:batch_size_x]
        logits_u_w = logits_all[2*batch_size_x : 2*batch_size_x + batch_size_u]
        logits_u_s = logits_all[2*batch_size_x + batch_size_u :] # 包含正常 clean 和 填充的 mixed

        # =======================================================
        # Part 4: 计算 Loss
        # =======================================================
        
        # 1. 监督 Loss
        loss_sup = F.cross_entropy(logits_x_w, targets_x)

        # 2. 无监督 Loss (分流处理)
        
        # 2.1 正常 Clean 部分 (Mask=1) -> 标准 FixMatch Loss
        with torch.no_grad():
            probs_u_w = torch.softmax(logits_u_w, dim=-1)
            _, pseudo_labels = torch.max(probs_u_w, dim=-1)
            # 这里的伪标签只对 Clean 部分有效
        
        loss_u_all = F.cross_entropy(logits_u_s, pseudo_labels, reduction='none')
        # 只取 mask=1 的部分
        loss_clean = (loss_u_all * mask_wise).sum()
        
        # 2.2 填充 Mixed 部分 (Mask=0) -> Guided Mixup Loss
        loss_filled = 0.0
        if num_dirty > 0 and num_clean > 0 and batch_size_x > 0:
            # 提取填充位置的预测值
            logits_filled = logits_u_s[dirty_indices]
            
            # 计算 Loss: 逼近 Labeled 数据的真实标签
            # 也可以是: lam * CE(True) + (1-lam) * CE(Pseudo)
            # 这里简化为只逼近 True Label (因为 Clean Hard 的 Pseudo 可能不准)
            loss_filled = F.cross_entropy(logits_filled, targets_for_filled, reduction='sum')
            
            # 加上 Mixup 权重调整 (可选，通常 Mixup Loss 会乘 lam)
            # 但既然我们希望它像普通数据一样贡献梯度，直接加和即可
            
        # 平均化
        loss_unsup = (loss_clean + loss_filled) / batch_size_u

        loss = loss_sup + args.lambda_u * loss_unsup

        # 统计无标签样本筛选比例
        num_dirty = int((mask_wise == 0).sum().item())
        num_clean = batch_size_u - num_dirty

        return loss, loss_sup, loss_unsup, mask_wise, float(otsu_thresh), num_dirty, num_clean
    
    
    def fixmatch_train(self, args, data_client_labeled, data_client_unlabeled, global_params, r):
        # ... DataLoader 初始化 ...
        labeled_trainloader = DataLoader(
            dataset=data_client_labeled,
            sampler=RandomSampler(data_client_labeled),
            batch_size=args.batch_size_local_labeled,
            drop_last=True,
            num_workers=0
        )
        unlabeled_trainloader = DataLoader(
            dataset=data_client_unlabeled,
            sampler=RandomSampler(data_client_unlabeled),
            batch_size=args.batch_size_local_unlabeled,
            drop_last=True,
            num_workers=0
        )

        # 重置统计量（每次本地训练单独统计）
        self._otsu_thresholds = []
        self._filtered_count = 0
        self._kept_count = 0
        self._total_unlabeled = 0

        # 加载参数
        self.local_model.load_state_dict(global_params)
        self.local_model.train()

        self.local_G.load_state_dict(global_params)
        self.local_G.eval()
        for param in self.local_G.parameters():
            param.requires_grad = False

        iter_per_epoch = max(len(labeled_trainloader), len(unlabeled_trainloader))
        labeled_iter = iter(labeled_trainloader)
        unlabeled_iter = iter(unlabeled_trainloader)

        for epoch in range(args.local_epochs):
            for _ in range(iter_per_epoch):
                try: inputs_x_w, inputs_x_s, targets_x = next(labeled_iter)
                except StopIteration: labeled_iter = iter(labeled_trainloader); inputs_x_w, inputs_x_s, targets_x = next(labeled_iter)

                try: inputs_u_w, inputs_u_s, _ = next(unlabeled_iter)
                except StopIteration: unlabeled_iter = iter(unlabeled_trainloader); inputs_u_w, inputs_u_s, _ = next(unlabeled_iter)

                inputs_x_w = inputs_x_w.cuda(self.gpu_id)
                inputs_x_s = inputs_x_s.cuda(self.gpu_id)
                targets_x = targets_x.cuda(self.gpu_id)
                inputs_u_w = inputs_u_w.cuda(self.gpu_id)
                inputs_u_s = inputs_u_s.cuda(self.gpu_id)

                loss, loss_sup, loss_unsup, mask, otsu_thresh, num_dirty, num_clean = self.train_one_step(
                    args, inputs_x_w, inputs_x_s, targets_x, inputs_u_w, inputs_u_s
                )

                # 累积阈值与过滤比例统计
                thresholds = getattr(self, "_otsu_thresholds", [])
                thresholds.append(otsu_thresh)
                self._otsu_thresholds = thresholds

                filtered = getattr(self, "_filtered_count", 0)
                kept = getattr(self, "_kept_count", 0)
                self._filtered_count = filtered + num_dirty
                self._kept_count = kept + num_clean
                self._total_unlabeled = getattr(self, "_total_unlabeled", 0) + (num_dirty + num_clean)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        total_u = getattr(self, "_total_unlabeled", 0)
        filtered = getattr(self, "_filtered_count", 0)
        kept = getattr(self, "_kept_count", 0)
        thresholds = getattr(self, "_otsu_thresholds", [])

        avg_thresh = float(np.mean(thresholds)) if len(thresholds) > 0 else 0.0
        filtered_ratio = (filtered / total_u) if total_u > 0 else 0.0
        kept_ratio = (kept / total_u) if total_u > 0 else 0.0

        logging.info(
            f'[Round {r}] Last Loss: {loss.item():.4f} | '
            f'loss_sup: {loss_sup.item():.4f} | loss_unsup: {loss_unsup.item():.4f} | '
            f'Mask Rate: {mask.mean().item():.3f} | '
            f'Otsu Threshold(avg): {avg_thresh:.4f} | '
            f'Filtered Unlabeled: {filtered_ratio:.3f} | '
            f'Kept Unlabeled: {kept_ratio:.3f} | '
            f'Total Unlabeled: {total_u}'
        )
        
        return copy.deepcopy(self.local_model.state_dict())
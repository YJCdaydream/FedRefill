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
# 辅助函数：Otsu 阈值计算 (保留)
# ==========================================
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
        
        # === 1. 初始化两个模型 (保留 Global Model 用于计算 Mask) ===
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
        
        # === [消融] 移除 InterLUDE 相关参数 (alpha, lambda_dc) ===

    def train_one_step(self, args, inputs_x_w, inputs_x_s, targets_x, inputs_u_w, inputs_u_s):
        batch_size_x = inputs_x_w.shape[0]
        batch_size_u = inputs_u_w.shape[0]

        # =======================================================
        # Part 1: WiseOpen (保留)
        # =======================================================
        with torch.no_grad():
            _, logits_u_w_global = self.local_G(inputs_u_w)
            probs_u_w_global = torch.softmax(logits_u_w_global, dim=-1)
            _, pseudo_labels_global = torch.max(probs_u_w_global, dim=-1)
            loss_u_individual_global = F.cross_entropy(logits_u_w_global, pseudo_labels_global, reduction='none')
            otsu_thresh = calculate_otsu_threshold(loss_u_individual_global.cpu().numpy())
            # 生成 Mask：Global Model 认为安全的样本
            mask_wise = (loss_u_individual_global < otsu_thresh).float()

        # =======================================================
        # Part 2: Local Model 正向传播
        # =======================================================
        inputs_all = torch.cat([inputs_x_w, inputs_x_s, inputs_u_w, inputs_u_s], dim=0)
        # === [消融] 移除特征混合逻辑，直接前向传播 ===
        _, logits_all = self.local_model(inputs_all)
        
        logits_x_w = logits_all[:batch_size_x]
        logits_u_w_local = logits_all[2*batch_size_x : 2*batch_size_x + batch_size_u]
        logits_u_s_local = logits_all[2*batch_size_x + batch_size_u :]

        # 重新计算 Local 的伪标签
        with torch.no_grad():
            probs_u_w_local = torch.softmax(logits_u_w_local, dim=-1)
            _, pseudo_labels_local = torch.max(probs_u_w_local, dim=-1)

        # =======================================================
        # 计算 Loss (去除 Delta Consistency)
        # =======================================================
        # 1. 有监督 Loss
        loss_sup = F.cross_entropy(logits_x_w, targets_x)
        
        # 2. 无监督 Loss (FixMatch 风格) - 依然受 WiseOpen Mask 控制
        # 只有通过 Global 筛选的样本才计算 Loss
        loss_unsup = (F.cross_entropy(logits_u_s_local, pseudo_labels_local, reduction='none') * mask_wise).mean()
        
        # === [消融] 移除 loss_dc ===
        loss = loss_sup + args.lambda_u * loss_unsup

        # 统计筛掉/保留数量
        num_dirty = int((mask_wise == 0).sum().item())
        num_clean = batch_size_u - num_dirty
        
        return loss, loss_sup, loss_unsup, mask_wise, float(otsu_thresh), num_dirty, num_clean

    def fixmatch_train(self, args, data_client_labeled, data_client_unlabeled, global_params, r):
        # ... DataLoader 初始化 ...
        labeled_trainloader = DataLoader(
            dataset=data_client_labeled, sampler=RandomSampler(data_client_labeled),
            batch_size=args.batch_size_local_labeled, drop_last=True, num_workers=0
        )
        unlabeled_trainloader = DataLoader(
            dataset=data_client_unlabeled, sampler=RandomSampler(data_client_unlabeled),
            batch_size=args.batch_size_local_unlabeled, drop_last=True, num_workers=0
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
            f'[Round {r} - WiseOpen Only] Last Loss: {loss.item():.4f} | '
            f'loss_sup: {loss_sup.item():.4f} | loss_unsup: {loss_unsup.item():.4f} | '
            f'Mask Rate: {mask.mean().item():.3f} | '
            f'Otsu Threshold(avg): {avg_thresh:.4f} | '
            f'Filtered Unlabeled: {filtered_ratio:.3f} | '
            f'Kept Unlabeled: {kept_ratio:.3f} | '
            f'Total Unlabeled: {total_u}'
        )
        return copy.deepcopy(self.local_model.state_dict())
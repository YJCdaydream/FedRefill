# local_model.py
import copy
import logging

import torch
import torch.nn.functional as F
from torch.optim import SGD
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader, RandomSampler

from Model.resnet import ResNet


class Local(object):
    def __init__(self, args):
        self.local_model = ResNet(
            resnet_size=8, scaling=4,
            save_activations=False, group_norm_num_groups=None,
            freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes
        )

        # === 单教师：本地 EMA teacher ===
        self.local_G = ResNet(
            resnet_size=8, scaling=4,
            save_activations=False, group_norm_num_groups=None,
            freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes
        )

        self.gpu_id = args.gpu_id
        self.num_classes = args.num_classes

        self.local_model.cuda(self.gpu_id)
        self.local_G.cuda(self.gpu_id)
        self.criterion = CrossEntropyLoss().cuda(self.gpu_id)

                # teacher 不参与梯度更新，只用 EMA 更新参数
        for p in self.local_G.parameters():
            p.requires_grad = False

        self.optimizer = SGD(
            self.local_model.parameters(),
            lr=args.lr_local_training,
            momentum=0.9,
            weight_decay=1e-4
        )

        # === EMA 动量 & 类别级伪标签计数（用于自适应阈值） ===
        self.ema_m = getattr(args, 'ema_m', 0.95)

        # 存在 GPU 上，方便和 targets_u_local 一起计算
        self.classwise_pseudo_count = torch.zeros(
            self.num_classes, dtype=torch.float32
        ).cuda(self.gpu_id)

    # === EMA 更新函数 ===
    @staticmethod
    def update_ema(ema_model, student_model, alpha):
        for ema_param, param in zip(ema_model.parameters(), student_model.parameters()):
            ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)
        # θ_ema ← α·θ_ema + (1−α)·θ_student

    def fixmatch_train(self, args, data_client_labeled, data_client_unlabeled, global_params, r):

        self.labeled_trainloader = DataLoader(
            dataset=data_client_labeled,
            sampler=RandomSampler(data_client_labeled),
            batch_size=args.batch_size_local_labeled_fixmatch,
            drop_last=False,
            num_workers=2,
            pin_memory=True
        )
        self.unlabeled_trainloader = DataLoader(
            dataset=data_client_unlabeled,
            sampler=RandomSampler(data_client_unlabeled),
            batch_size=args.batch_size_local_labeled_fixmatch * args.mu,
            drop_last=False,
            num_workers=2,
            pin_memory=True
        )

        # ===== 每个客户端 / 每一轮开始：用全局参数初始化 student & teacher =====
        self.local_model.load_state_dict(global_params)  # 学生模型
        self.local_model.train()

        self.local_G.load_state_dict(global_params)  # EMA teacher 初始等于全局
        self.local_G.eval()

        # 重置类级别伪标签计数（CPL 统计从本轮重新开始）
        self.classwise_pseudo_count.zero_()

        for local_epoch in range(args.local_epochs):

            labeled_iter = iter(self.labeled_trainloader)
            unlabeled_iter = iter(self.unlabeled_trainloader)
            
            local_iter = int(
                len(data_client_unlabeled)
                / (args.batch_size_local_labeled_fixmatch * args.mu)
            )

            for epoch in range(local_iter):
                # ===== 取一个 batch 的有标注数据 =====
                try:
                    inputs_x, targets_x = next(labeled_iter)
                except StopIteration:
                    labeled_iter = iter(self.labeled_trainloader)
                    inputs_x, targets_x = next(labeled_iter)

                # ===== 取一个 batch 的无标注数据（弱增强 + 强增强）=====
                try:
                    inputs_u_w, inputs_u_s, _ = next(unlabeled_iter)  # groundtruth 不再使用
                except StopIteration:
                    unlabeled_iter = iter(self.unlabeled_trainloader)
                    inputs_u_w, inputs_u_s, _ = next(unlabeled_iter)

                inputs_x = inputs_x.cuda(self.gpu_id)
                inputs_u_w = inputs_u_w.cuda(self.gpu_id)
                inputs_u_s = inputs_u_s.cuda(self.gpu_id)
                targets_x = targets_x.cuda(self.gpu_id)

                # ==================== Student 前向 ====================
                _, logits_x = self.local_model(inputs_x)
                _, logits_u_w_student = self.local_model(inputs_u_w)  # 虽然暂时不用，可以保留
                _, logits_u_s = self.local_model(inputs_u_s)

                # 监督损失
                Lx = F.cross_entropy(logits_x, targets_x, reduction='mean')

                # ===== 伪标签：单教师（本地 EMA teacher）+ 类别自适应阈值 =====
                with torch.no_grad():
                    _, logits_u_w_teacher = self.local_G(inputs_u_w)
                    pseudo_label_local = torch.softmax(
                        logits_u_w_teacher / args.T, dim=-1
                    )
                    max_probs_local, targets_u_local = torch.max(
                        pseudo_label_local, dim=-1
                    )

                    # === 类别级自适应阈值（CPL 简化版） ===
                    base_tau = args.threshold   # 如 0.9
                    high_conf_base = max_probs_local.ge(base_tau)  # [B_u]

                    if high_conf_base.any():
                        selected_classes = targets_u_local[high_conf_base]
                        self.classwise_pseudo_count.scatter_add_(
                            dim=0,
                            index=selected_classes,
                            src=torch.ones_like(
                                selected_classes,
                                dtype=self.classwise_pseudo_count.dtype
                            )
                        )

                    max_count = self.classwise_pseudo_count.max()
                    if max_count > 0:
                        ratio = self.classwise_pseudo_count / (max_count + 1e-6)
                    else:
                        ratio = torch.ones_like(self.classwise_pseudo_count)

                    ratio_clamped = ratio.clamp(max=0.999)
                    M_ratio = ratio_clamped / (2.0 - ratio_clamped)

                    class_thresholds = (base_tau * M_ratio).clamp(0.5, base_tau)  # [C]
                    per_sample_threshold = class_thresholds[targets_u_local]      # [B_u]

                    mask_local = max_probs_local.ge(per_sample_threshold).float()

                    # one-hot 伪标签（单教师）
                    targets_u_local_one_hot = F.one_hot(
                        targets_u_local, args.num_classes
                    ).float()

                    final_targets_u = targets_u_local_one_hot
                    mask_valid = mask_local

                # ===== 无监督损失（student 在强增强上一致性）=====
                logits_u_s_probs = torch.softmax(logits_u_s, dim=-1) + 1e-10
                final_targets_u = final_targets_u + 1e-10

                Lu = (
                    F.kl_div(
                        logits_u_s_probs.log(),
                        final_targets_u,
                        reduction='none'
                    ).sum(-1) * mask_valid
                ).mean()

                loss = Lx + args.lambda_u * Lu

                logging.info(
                    f'Round {r},  Local Epoch {local_epoch}, '
                    f'Batch {epoch}: Lx = {Lx.item():.4f}, Lu = {Lu.item():.4f}'
                )

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # === 每个 step 后，更新本地 EMA teacher ===
                self.update_ema(self.local_G, self.local_model, self.ema_m)

        # 返回本地模型参数
        return copy.deepcopy(self.local_model.state_dict())

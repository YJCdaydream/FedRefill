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
        # =========================================================================
        # 初始化：双模型架构 (SAGE Style)
        # =========================================================================
        self.local_model = ResNet(
            resnet_size=8, scaling=4,
            save_activations=False, group_norm_num_groups=None,
            freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes
        )
        self.local_G = ResNet(
            resnet_size=8, scaling=4,
            save_activations=False, group_norm_num_groups=None,
            freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes
        )
        
        self.gpu_id = args.gpu_id
        self.num_classes = args.num_classes
        
        # Hyperparameters
        self.lambda_dc = getattr(args, 'lambda_dc', 1.0)       # InterLUDE Delta Consistency weight
        self.alpha = getattr(args, 'fusion_strength', 0.1)     # InterLUDE Embedding Fusion strength [cite: 228]
        self.T = args.T
        self.threshold = args.threshold
        self.lambda_u = args.lambda_u

        self.local_model.cuda(self.gpu_id)
        self.local_G.cuda(self.gpu_id)
        self.criterion = CrossEntropyLoss().cuda(args.gpu_id)
        
        self.optimizer = SGD(
            self.local_model.parameters(),
            lr=args.lr_local_training,
            momentum=0.9,
            weight_decay=1e-4
        )

    # =========================================================================
    # InterLUDE 核心组件：Interleave & Fusion [cite: 1118]
    # =========================================================================
    def interleave_batch(self, labeled, unlabeled, B, mu):
        """将有标签和无标签数据编织在一起，用于特征融合"""
        if labeled.size(0) != B: return None
        shape_rest = labeled.shape[1:]
        l_reshaped = labeled.view(B, 1, *shape_rest)
        u_reshaped = unlabeled.view(B, mu, *shape_rest)
        combined = torch.cat([l_reshaped, u_reshaped], dim=1)
        return combined.view(-1, *shape_rest)

    def deinterleave_batch(self, combined, B, mu):
        """还原数据结构"""
        shape_rest = combined.shape[1:]
        combined_view = combined.view(B, 1 + mu, *shape_rest)
        labeled = combined_view[:, 0, ...]
        unlabeled = combined_view[:, 1:, ...].reshape(B * mu, *shape_rest)
        return labeled, unlabeled

    def circular_shift_fusion(self, embeddings):
        """Embedding Fusion: Z' = (1-alpha)Z + alpha * Roll(Z)"""
        shifted = torch.roll(embeddings, shifts=1, dims=0)
        return (1.0 - self.alpha) * embeddings + self.alpha * shifted

    # =========================================================================
    # 训练主循环：Fed-InterLUDE-SAGE
    # =========================================================================
    def fixmatch_train(self, args, data_client_labeled, data_client_unlabeled, global_params, r):
        
        # 1. 准备 DataLoader
        # 注意：InterLUDE 需要 drop_last=True 以保证 interleave 形状对齐
        self.labeled_trainloader = DataLoader(
            dataset=data_client_labeled, sampler=RandomSampler(data_client_labeled),
            batch_size=args.batch_size_local_labeled_fixmatch, drop_last=True,
            num_workers=2, pin_memory=True
        )
        self.unlabeled_trainloader = DataLoader(
            dataset=data_client_unlabeled, sampler=RandomSampler(data_client_unlabeled),
            batch_size=args.batch_size_local_labeled_fixmatch * args.mu, drop_last=True,
            num_workers=2, pin_memory=True
        )

        # 2. 加载模型权重
        self.local_model.load_state_dict(global_params)
        self.local_model.train()
        
        # 加载并冻结全局模型 (SAGE Requirement)
        self.local_G.load_state_dict(global_params)
        self.local_G.eval() 
        for param in self.local_G.parameters():
            param.requires_grad = False

        classifier_head = self.local_model.classifier
        
        # SAGE sensitivity parameter calculation [cite: 888]
        # exp(-kappa * 0.05) = 0.5 -> kappa approx 13.86
        kappa = torch.log(torch.tensor(2.0)) / 0.05 

        local_iter = int(len(data_client_unlabeled) / (args.batch_size_local_labeled_fixmatch * args.mu))

        for local_epoch in range(args.local_epochs):
            labeled_iter = iter(self.labeled_trainloader)
            unlabeled_iter = iter(self.unlabeled_trainloader)

            for epoch in range(local_iter):
                # --- 数据获取 ---
                try:
                    inputs_x_w, inputs_x_s, targets_x = next(labeled_iter)
                except StopIteration:
                    labeled_iter = iter(self.labeled_trainloader)
                    inputs_x_w, inputs_x_s, targets_x = next(labeled_iter)

                try:
                    inputs_u_w, inputs_u_s, _ = next(unlabeled_iter)
                except StopIteration:
                    unlabeled_iter = iter(self.unlabeled_trainloader)
                    inputs_u_w, inputs_u_s, _ = next(unlabeled_iter)

                B = inputs_x_w.size(0)
                mu = args.mu

                # Move to GPU
                inputs_x_w, inputs_x_s = inputs_x_w.cuda(args.gpu_id), inputs_x_s.cuda(args.gpu_id)
                inputs_u_w, inputs_u_s = inputs_u_w.cuda(args.gpu_id), inputs_u_s.cuda(args.gpu_id)
                targets_x = targets_x.cuda(args.gpu_id)

                # =============================================================
                # 步骤 1: SAGE 全局视角预处理 (获取全局伪标签和置信度)
                # =============================================================
                with torch.no_grad():
                    _, logits_u_w_global = self.local_G(inputs_u_w)
                    pseudo_label_global = torch.softmax(logits_u_w_global / self.T, dim=-1)
                    max_probs_global, targets_u_global = torch.max(pseudo_label_global, dim=-1)
                    targets_u_global_one_hot = F.one_hot(targets_u_global, self.num_classes).float()

                # =============================================================
                # 步骤 2: InterLUDE 特征前向 (Interleave -> Fusion)
                # =============================================================
                # 构造穿插 Batch
                batch_w = self.interleave_batch(inputs_x_w, inputs_u_w, B, mu)
                batch_s = self.interleave_batch(inputs_x_s, inputs_u_s, B, mu)
                if batch_w is None or batch_s is None: continue

                # 提取特征
                feats_w, _ = self.local_model(batch_w)
                feats_s, _ = self.local_model(batch_s)

                # 执行 Embedding Fusion [cite: 1210]
                feats_w_fused = self.circular_shift_fusion(feats_w)
                feats_s_fused = self.circular_shift_fusion(feats_s)

                # 分类头输出
                logits_w_fused = classifier_head(feats_w_fused)
                logits_s_fused = classifier_head(feats_s_fused)

                # 还原数据
                logits_x_w, logits_u_w = self.deinterleave_batch(logits_w_fused, B, mu)
                logits_x_s, logits_u_s = self.deinterleave_batch(logits_s_fused, B, mu)

                # =============================================================
                # 步骤 3: 损失计算 (SAGE + InterLUDE Fusion)
                # =============================================================

                # A. 监督损失 (Supervised Loss)
                Lx = F.cross_entropy(logits_x_w, targets_x, reduction='mean')

                # B. SAGE 增强的无监督损失 (Confidence-Driven Soft Correction)
                # 计算本地置信度
                probs_u_w_local = torch.softmax(logits_u_w.detach() / self.T, dim=-1)
                max_probs_local, targets_u_local = torch.max(probs_u_w_local, dim=-1)
                targets_u_local_one_hot = F.one_hot(targets_u_local, self.num_classes).float()

                # 计算置信度差距 Delta C [cite: 209]
                delta_c = torch.abs(max_probs_local - max_probs_global)
                
                # 计算动态权重 lambda [cite: 215]
                # delta_c 越大，lambda 越小，越倾向于全局模型
                lambda_dynamic = torch.exp(-kappa * delta_c)
                lambda_dynamic = torch.clamp(lambda_dynamic, min=1e-6, max=1.0)

                # 生成 Mask
                mask_local = max_probs_local.ge(self.threshold).float()
                mask_global = max_probs_global.ge(self.threshold).float()
                # 只要有一方置信度高，我们就纳入计算，但标签源动态调整
                mask_valid = torch.max(mask_local, mask_global)

                # 生成软标签 (Soft Target) [cite: 228]
                # 注意：这里我们广播 lambda_dynamic 以匹配 one_hot 维度
                lambda_unsqueezed = lambda_dynamic.unsqueeze(1)
                
                # 如果本地置信度高，融合本地和全局；如果本地置信度低但全局高，完全信全局
                final_targets_u = torch.where(
                    mask_local.unsqueeze(1).bool(),
                    lambda_unsqueezed * targets_u_local_one_hot + (1 - lambda_unsqueezed) * targets_u_global_one_hot,
                    targets_u_global_one_hot
                ).detach()

                # 计算 Lu (使用 KL 散度以适应软标签)
                logits_u_s_probs = torch.softmax(logits_u_s, dim=-1) + 1e-10
                Lu = (F.kl_div(logits_u_s_probs.log(), final_targets_u, reduction='none').sum(-1) * mask_valid).mean()

                # C. 置信度加权的增量一致性损失 (Weighted Delta Consistency) [Fed-InterLUDE-SAGE Core]
                # 计算有标签 Delta
                probs_x_w = torch.softmax(logits_x_w, dim=-1)
                probs_x_s = torch.softmax(logits_x_s, dim=-1)
                delta_L = (probs_x_w - probs_x_s).detach() # 阻断梯度回传到有标签样本，InterLUDE 原文通常也这么做

                # 计算无标签 Delta
                probs_u_w_all = torch.softmax(logits_u_w, dim=-1)
                probs_u_s_all = torch.softmax(logits_u_s, dim=-1)
                delta_U_all = probs_u_w_all - probs_u_s_all

                # 计算每组无标签数据的平均 Delta [cite: 1292]
                delta_U_avg = delta_U_all.view(B, mu, -1).mean(dim=1) # [B, C]

                # --- 创新点: 使用 SAGE 的 Gap 对 L_dc 进行加权 ---
                # 我们希望：只有当 Labeled Sample 的本地表现和全局共识一致时，才让 Unlabeled 模仿它的 Delta。
                # 由于 delta_L 是基于 Labeled Data 的，我们需要 Labeled Data 的 Delta_C。
                # 但这里有一个 Hack：delta_U_avg 是要模仿 delta_L。
                # 我们可以基于 Unlabeled 数据的置信度 Gap 来决定是否执行这个模仿。
                # 这里采用平均 Gap 来加权整个 Batch 的 MSE
                
                # Reshape delta_c to [B, mu] and mean to [B]
                delta_c_avg = delta_c.view(B, mu).mean(dim=1) 
                
                # 权重: 如果该组 Unlabeled 数据与全局差异大，说明本地模型此时在瞎猜，不要强行一致性
                w_dc = torch.exp(-kappa * delta_c_avg).detach() # [B]
                
                # 计算 Instance-wise MSE
                mse_per_sample = F.mse_loss(delta_U_avg, delta_L, reduction='none').mean(dim=1) # [B]
                
                # 加权平均
                L_dc = (mse_per_sample * w_dc).mean()

                # 总损失
                loss = Lx + self.lambda_u * Lu + self.lambda_dc * L_dc

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                logging.info(
                    f'[Round {r}] Ep {local_epoch} It {epoch} | '
                    f'Lx={Lx.item():.4f} Lu={Lu.item():.4f} Ldc={L_dc.item():.4f} '
                    f'Avg_Gap={delta_c.mean().item():.4f}'
                )

        return copy.deepcopy(self.local_model.state_dict())
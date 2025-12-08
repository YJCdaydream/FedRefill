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
        self.gpu_id = args.gpu_id
        self.num_classes = args.num_classes
        
        # InterLUDE Hyperparameters
        self.lambda_dc = getattr(args, 'lambda_dc', 1.0) # Delta Consistency weight [cite: 228]
        self.alpha = getattr(args, 'fusion_strength', 0.1) # Embedding Fusion strength [cite: 228]

        self.local_model.cuda(self.gpu_id)
        self.criterion = CrossEntropyLoss().cuda(args.gpu_id)
        self.optimizer = SGD(
            self.local_model.parameters(),
            lr=args.lr_local_training,
            momentum=0.9,
            weight_decay=1e-4
        )

    def interleave_batch(self, labeled, unlabeled, B, mu):
        """
        实现 Interdigitated Layout 
        将 1 个有标签样本和 mu 个无标签样本编排在一起
        labeled: [B, ...]
        unlabeled: [B*mu, ...]
        Returns: [B*(1+mu), ...]
        """
        if labeled.size(0) != B:
            return None # Handle drop_last edge cases simply
            
        shape_rest = labeled.shape[1:]
        
        # Reshape labeled to [B, 1, ...]
        l_reshaped = labeled.view(B, 1, *shape_rest)
        
        # Reshape unlabeled to [B, mu, ...]
        u_reshaped = unlabeled.view(B, mu, *shape_rest)
        
        # Concatenate: [B, 1+mu, ...]
        combined = torch.cat([l_reshaped, u_reshaped], dim=1)
        
        # Flatten: [B*(1+mu), ...]
        return combined.view(-1, *shape_rest)

    def deinterleave_batch(self, combined, B, mu):
        """
        将融合后的数据还原为 labeled 和 unlabeled 两部分
        """
        shape_rest = combined.shape[1:]
        combined_view = combined.view(B, 1 + mu, *shape_rest)
        
        labeled = combined_view[:, 0, ...]       # [B, ...]
        unlabeled = combined_view[:, 1:, ...].reshape(B * mu, *shape_rest) # [B*mu, ...]
        
        return labeled, unlabeled

    def circular_shift_fusion(self, embeddings):
        """
        Embedding Fusion via Circular Shift 
        Z' = (1 - alpha) * Z + alpha * Roll(Z)
        由于 Batch 是穿插排列的，这保证了有标签和无标签特征的混合。
        """
        # torch.roll 实现循环移位
        shifted = torch.roll(embeddings, shifts=1, dims=0)
        return (1.0 - self.alpha) * embeddings + self.alpha * shifted

    def fixmatch_train(self, args, data_client_labeled, data_client_unlabeled, global_params, r):
        # 保持 train.py 的接口调用名称不变，但内部逻辑替换为 InterLUDE

        self.labeled_trainloader = DataLoader(
            dataset=data_client_labeled,
            sampler=RandomSampler(data_client_labeled),
            batch_size=args.batch_size_local_labeled_fixmatch,
            drop_last=True, # InterLUDE 需要对齐 Batch 结构，建议 drop_last=True
            num_workers=2,
            pin_memory=True
        )

        self.unlabeled_trainloader = DataLoader(
            dataset=data_client_unlabeled,
            sampler=RandomSampler(data_client_unlabeled),
            batch_size=args.batch_size_local_labeled_fixmatch * args.mu,
            drop_last=True,
            num_workers=2,
            pin_memory=True
        )

        self.local_model.load_state_dict(global_params)
        self.local_model.train()

        # 根据 ResNet 实现，分类头是 self.classifier
        classifier_head = self.local_model.classifier

        local_iter = int(len(data_client_unlabeled) / (args.batch_size_local_labeled_fixmatch * args.mu))

        for local_epoch in range(args.local_epochs):
            labeled_iter = iter(self.labeled_trainloader)
            unlabeled_iter = iter(self.unlabeled_trainloader)

            for epoch in range(local_iter):
                try:
                    inputs_x, targets_x = next(labeled_iter)
                except StopIteration:
                    labeled_iter = iter(self.labeled_trainloader)
                    inputs_x, targets_x = next(labeled_iter)

                try:
                    inputs_u_w, inputs_u_s, _ = next(unlabeled_iter)
                except StopIteration:
                    unlabeled_iter = iter(self.unlabeled_trainloader)
                    inputs_u_w, inputs_u_s, _ = next(unlabeled_iter)

                B = inputs_x.size(0)
                mu = args.mu

                # Move to GPU
                inputs_x = inputs_x.cuda(args.gpu_id)
                inputs_u_w = inputs_u_w.cuda(args.gpu_id)
                inputs_u_s = inputs_u_s.cuda(args.gpu_id)
                targets_x = targets_x.cuda(args.gpu_id)

                # =============================================================
                # 1. 构造 Interdigitated Batch (弱增强组 & 强增强组)
                # InterLUDE 要求有标签数据也有弱强两种增强 [cite: 87]
                # 由于 Dataset 只返回了一个 inputs_x (通常是弱增强)，
                # 这里我们假设 inputs_x_w = inputs_x。
                # 对于 inputs_x_s (有标签强增强)，理想情况应在 Dataset 中应用 RandAugment。
                # 为保持代码运行，这里暂时复用 inputs_x，但标记应使用强增强。
                # =============================================================
                inputs_x_w = inputs_x
                inputs_x_s = inputs_x.clone() # 在实际应用中应应用强增强变换

                # 构造穿插批次: [L, U, U...], [L, U, U...]
                batch_w = self.interleave_batch(inputs_x_w, inputs_u_w, B, mu)
                batch_s = self.interleave_batch(inputs_x_s, inputs_u_s, B, mu)
                
                if batch_w is None or batch_s is None: continue # Skip if drop_last issues

                # =============================================================
                # 2. 提取特征 (Feature Extraction)
                # 假设 local_model 返回 (features, logits)
                # =============================================================
                feats_w, _ = self.local_model(batch_w)
                feats_s, _ = self.local_model(batch_s)

                # =============================================================
                # 3. 嵌入融合 (Embedding Fusion) [cite: 101, 117]
                # =============================================================
                feats_w_fused = self.circular_shift_fusion(feats_w)
                feats_s_fused = self.circular_shift_fusion(feats_s)

                # =============================================================
                # 4. 通过分类头获取预测 (Classification)
                # =============================================================
                logits_w_fused = classifier_head(feats_w_fused)
                logits_s_fused = classifier_head(feats_s_fused)

                # =============================================================
                # 5. 还原数据结构 (De-interleave)
                # =============================================================
                logits_x_w, logits_u_w = self.deinterleave_batch(logits_w_fused, B, mu)
                logits_x_s, logits_u_s = self.deinterleave_batch(logits_s_fused, B, mu)

                # =============================================================
                # 6. 计算损失
                # =============================================================
                
                # A. 监督损失 (Supervised Loss) [cite: 196]
                # 使用融合后的弱增强有标签特征
                Lx = F.cross_entropy(logits_x_w, targets_x, reduction='mean')

                # B. 无监督一致性损失 (Standard Unlabeled Loss) [cite: 196]
                with torch.no_grad():
                    # 伪标签生成 (基于弱增强)
                    probs_u_w = torch.softmax(logits_u_w / args.T, dim=-1)
                    max_probs, targets_u = probs_u_w.max(dim=-1)
                    mask = max_probs.ge(args.threshold).float()

                # 强增强预测 vs 伪标签
                Lu = (F.cross_entropy(logits_u_s, targets_u, reduction='none') * mask).mean()

                # C. 跨实例增量一致性损失 (Cross-Instance Delta Consistency Loss) 
                # 计算有标签的 Delta
                probs_x_w = torch.softmax(logits_x_w, dim=-1)
                probs_x_s = torch.softmax(logits_x_s, dim=-1)
                delta_L = probs_x_w - probs_x_s # [B, C]

                # 计算无标签的 Delta
                probs_u_w_all = torch.softmax(logits_u_w, dim=-1)
                probs_u_s_all = torch.softmax(logits_u_s, dim=-1)
                delta_U_all = probs_u_w_all - probs_u_s_all # [B*mu, C]

                # 计算每组无标签数据的平均 Delta [cite: 183]
                # Reshape to [B, mu, C] then mean over dim 1
                delta_U_avg = delta_U_all.view(B, mu, -1).mean(dim=1) # [B, C]

                # MSE Loss between delta_L and delta_U_avg
                L_dc = F.mse_loss(delta_L, delta_U_avg)

                # 总损失 
                loss = Lx + args.lambda_u * Lu + self.lambda_dc * L_dc

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                logging.info(
                    f'[Round {r}] LocalEpoch {local_epoch} Iter {epoch} | '
                    f'Lx={Lx.item():.4f} Lu={Lu.item():.4f} Ldc={L_dc.item():.4f} '
                    f'mask={(mask.mean().item() if mask.numel() > 0 else 0):.3f}'
                )

        return copy.deepcopy(self.local_model.state_dict())
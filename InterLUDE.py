# InterLUDElocal.py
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
        # 1. 本地训练模型
        self.local_model = ResNet(
            resnet_size=8, scaling=4,
            save_activations=False, group_norm_num_groups=None,
            freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes
        )
        
        # 2. 全局指导模型 (用于计算 Global Delta，不参与反向传播)
        self.server_model = ResNet(
            resnet_size=8, scaling=4,
            save_activations=False, group_norm_num_groups=None,
            freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes
        )

        self.gpu_id = args.gpu_id
        self.num_classes = args.num_classes
        
        # InterLUDE Hyperparameters
        self.lambda_dc = getattr(args, 'lambda_dc', 1.0) # Delta Consistency weight [cite: 228]
        self.alpha_fusion = getattr(args, 'fusion_strength', 0.1) # Embedding Fusion strength [cite: 228]

        self.local_model.cuda(self.gpu_id)
        self.server_model.cuda(self.gpu_id)
        
        self.criterion = CrossEntropyLoss().cuda(args.gpu_id)
        self.optimizer = SGD(
            self.local_model.parameters(),
            lr=args.lr_local_training,
            momentum=0.9,
            weight_decay=1e-4
        )

    def interleave_batch(self, labeled, unlabeled, B, mu):
        """
        [cite_start]实现 Interdigitated Layout [cite: 98]
        将 1 个有标签样本和 mu 个无标签样本编排在一起
        """
        if labeled.size(0) != B:
            return None 
            
        shape_rest = labeled.shape[1:]
        l_reshaped = labeled.view(B, 1, *shape_rest)
        u_reshaped = unlabeled.view(B, mu, *shape_rest)
        combined = torch.cat([l_reshaped, u_reshaped], dim=1)
        return combined.view(-1, *shape_rest)

    def deinterleave_batch(self, combined, B, mu):
        """
        将融合后的数据还原为 labeled 和 unlabeled 两部分
        """
        shape_rest = combined.shape[1:]
        combined_view = combined.view(B, 1 + mu, *shape_rest)
        labeled = combined_view[:, 0, ...]
        unlabeled = combined_view[:, 1:, ...].reshape(B * mu, *shape_rest)
        return labeled, unlabeled

    def circular_shift_fusion(self, embeddings):
        """
        [cite_start]Embedding Fusion via Circular Shift [cite: 114]
        Z' = (1 - alpha) * Z + alpha * Roll(Z)
        """
        shifted = torch.roll(embeddings, shifts=1, dims=0)
        return (1.0 - self.alpha_fusion) * embeddings + self.alpha_fusion * shifted

    def fixmatch_train(self, args, data_client_labeled, data_client_unlabeled, global_params, r):
        
        self.labeled_trainloader = DataLoader(
            dataset=data_client_labeled,
            sampler=RandomSampler(data_client_labeled),
            batch_size=args.batch_size_local_labeled_fixmatch,
            drop_last=True, 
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

        # 1. 加载参数到本地模型 (用于训练)
        self.local_model.load_state_dict(global_params)
        self.local_model.train()

        # 2. 加载参数到服务端模型 (用于指导，设置为 eval 模式)
        self.server_model.load_state_dict(global_params)
        self.server_model.eval()
        # 冻结 server_model 参数，节省显存和计算资源
        for param in self.server_model.parameters():
            param.requires_grad = False

        classifier_head = self.local_model.classifier
        local_iter = int(len(data_client_unlabeled) / (args.batch_size_local_labeled_fixmatch * args.mu))

        for local_epoch in range(args.local_epochs):
            labeled_iter = iter(self.labeled_trainloader)
            unlabeled_iter = iter(self.unlabeled_trainloader)

            for epoch in range(local_iter):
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
                inputs_x_w = inputs_x_w.cuda(args.gpu_id)
                inputs_x_s = inputs_x_s.cuda(args.gpu_id)
                inputs_u_w = inputs_u_w.cuda(args.gpu_id)
                inputs_u_s = inputs_u_s.cuda(args.gpu_id)
                targets_x = targets_x.cuda(args.gpu_id)

                # =============================================================
                # A. 本地模型前向传播 (InterLUDE 流程)
                # =============================================================
                
                # [cite_start]构造穿插批次 [cite: 98]
                batch_w = self.interleave_batch(inputs_x_w, inputs_u_w, B, mu)
                batch_s = self.interleave_batch(inputs_x_s, inputs_u_s, B, mu)
                
                if batch_w is None or batch_s is None: continue

                # 提取特征
                feats_w, _ = self.local_model(batch_w)
                feats_s, _ = self.local_model(batch_s)

                # [cite_start]嵌入融合 [cite: 101]
                feats_w_fused = self.circular_shift_fusion(feats_w)
                feats_s_fused = self.circular_shift_fusion(feats_s)

                # 分类预测
                logits_w_fused = classifier_head(feats_w_fused)
                logits_s_fused = classifier_head(feats_s_fused)

                # 还原数据结构
                logits_x_w, logits_u_w_local = self.deinterleave_batch(logits_w_fused, B, mu)
                logits_x_s, logits_u_s_local = self.deinterleave_batch(logits_s_fused, B, mu)

                # =============================================================
                # B. 服务端模型前向传播 (用于获取 Global Delta)
                # 注意：为了获取纯粹的全局知识，我们这里不进行 Embedding Fusion，
                # 而是直接输入无标签数据的弱增强和强增强版本。
                # =============================================================
                with torch.no_grad():
                    # ResNet forward 返回 (features, logits)，我们只需要 logits (index 1)
                    _, logits_u_w_global = self.server_model(inputs_u_w)
                    _, logits_u_s_global = self.server_model(inputs_u_s)

                # =============================================================
                # C. 计算损失
                # =============================================================
                
                # [cite_start]1. 监督损失 (Supervised Loss) [cite: 196]
                Lx = F.cross_entropy(logits_x_w, targets_x, reduction='mean')

                # [cite_start]2. 无监督一致性损失 (Standard Unlabeled Loss) [cite: 196]
                with torch.no_grad():
                    probs_u_w_local = torch.softmax(logits_u_w_local / args.T, dim=-1)
                    max_probs, targets_u = probs_u_w_local.max(dim=-1)
                    mask = max_probs.ge(args.threshold).float()

                Lu = (F.cross_entropy(logits_u_s_local, targets_u, reduction='none') * mask).mean()

                # 3. 改进的跨实例增量一致性损失 (Improved Delta Consistency)
                
                # [cite_start]3.1 计算 Labeled Delta (作为 Target) [cite: 182]
                probs_x_w = torch.softmax(logits_x_w, dim=-1)
                probs_x_s = torch.softmax(logits_x_s, dim=-1)
                delta_L = probs_x_w - probs_x_s # [B, C]

                # 3.2 计算 Local Unlabeled Delta
                probs_u_w_local_all = torch.softmax(logits_u_w_local, dim=-1)
                probs_u_s_local_all = torch.softmax(logits_u_s_local, dim=-1)
                delta_U_local = probs_u_w_local_all - probs_u_s_local_all # [B*mu, C]

                # 3.3 计算 Global Unlabeled Delta
                probs_u_w_global = torch.softmax(logits_u_w_global, dim=-1)
                probs_u_s_global = torch.softmax(logits_u_s_global, dim=-1)
                delta_U_global = probs_u_w_global - probs_u_s_global # [B*mu, C]

                # 3.4 计算置信度与动态权重 alpha (Dynamic Weighting)
                # alpha = conf_local / (conf_local + conf_global)
                conf_local, _ = probs_u_w_local_all.max(dim=-1, keepdim=True)  # [B*mu, 1]
                conf_global, _ = probs_u_w_global.max(dim=-1, keepdim=True)   # [B*mu, 1]
                
                # 防止除以零，加一个极小值 eps
                weight_alpha = conf_local / (conf_local + conf_global + 1e-7)

                # 3.5 融合 Delta
                # Delta_Fused = alpha * Delta_Local + (1-alpha) * Delta_Global
                delta_U_fused = weight_alpha * delta_U_local + (1.0 - weight_alpha) * delta_U_global

                # [cite_start]3.6 计算每组的平均 Delta (Reshape and Mean) [cite: 183]
                # 将 [B*mu, C] 转换为 [B, mu, C] 然后对 mu 维度求平均
                delta_U_avg_fused = delta_U_fused.view(B, mu, -1).mean(dim=1) # [B, C]

                # 3.7 计算 MSE Loss
                L_dc = F.mse_loss(delta_L, delta_U_avg_fused)

                # 总损失
                loss = Lx + args.lambda_u * Lu + self.lambda_dc * L_dc

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                logging.info(
                    f'[Round {r}] LocalEpoch {local_epoch} Iter {epoch} | '
                    f'Lx={Lx.item():.4f} Lu={Lu.item():.4f} Ldc={L_dc.item():.4f} '
                    f'AvgAlpha={weight_alpha.mean().item():.3f}'
                )

        return copy.deepcopy(self.local_model.state_dict())
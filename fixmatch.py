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
        # 只保留一个本地可训练模型
        self.local_model = ResNet(
            resnet_size=8, scaling=4,
            save_activations=False, group_norm_num_groups=None,
            freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes
        )
        self.gpu_id = args.gpu_id
        self.num_classes = args.num_classes

        self.local_model.cuda(self.gpu_id)
        self.criterion = CrossEntropyLoss().cuda(args.gpu_id)
        self.optimizer = SGD(
            self.local_model.parameters(),
            lr=args.lr_local_training,
            momentum=0.9,
            weight_decay=1e-4
        )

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

        # 从全局模型拷贝权重
        self.local_model.load_state_dict(global_params)
        self.local_model.train()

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

                inputs_x = inputs_x.cuda(args.gpu_id)
                inputs_u_w = inputs_u_w.cuda(args.gpu_id)
                inputs_u_s = inputs_u_s.cuda(args.gpu_id)
                targets_x = targets_x.cuda(args.gpu_id)

                # ========= 三次单独前向 =========
                _, logits_x = self.local_model(inputs_x)
                _, logits_u_w = self.local_model(inputs_u_w)
                _, logits_u_s = self.local_model(inputs_u_s)

                # 1) 有标注损失
                Lx = F.cross_entropy(logits_x, targets_x, reduction='mean')

                # 2) 无标注（标准 FixMatch）
                # weak 上得伪标签（硬标签 + 置信度 mask）
                with torch.no_grad():
                    probs_u_w = torch.softmax(logits_u_w / args.T, dim=-1)
                    conf_u, targets_u = probs_u_w.max(dim=-1)      # 硬标签
                    mask = conf_u.ge(args.threshold).float()       # 置信度过滤

                # strong 上一致性（对硬标签做 CE，再乘 mask）
                Lu = (F.cross_entropy(logits_u_s, targets_u, reduction='none') * mask).mean()

                loss = Lx + args.lambda_u * Lu

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                logging.info(
                    f'[Round {r}] LocalEpoch {local_epoch} Iter {epoch} | '
                    f'Lx={Lx.item():.4f} Lu={Lu.item():.4f} '
                    f'mask={(mask.mean().item() if mask.numel() > 0 else 0):.3f}'
                )

        return copy.deepcopy(self.local_model.state_dict())



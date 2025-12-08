import time
from torchvision import datasets
from torchvision.transforms import transforms
from options import args_parser
from Dataset.dataset import (
    classify_label, show_clients_data_distribution,
    Indices2Dataset_labeled, Indices2Dataset_unlabeled_fixmatch,
    partition_train
)
from Dataset.sample_dirichlet import clients_indices, clients_indices_homo
import numpy as np
import pandas as pd
from torch import max, eq, no_grad
from Dataset.CINIC10 import CINIC10
from torch.optim import SGD
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F
from Model.resnet import ResNet
from tqdm import tqdm
import copy
import torch
import torch.nn as nn           # ===== NEW: for WeightNet =====
import random
from torch.utils.data import DataLoader, RandomSampler
import logging
import os

worker_num = 4


# ===== NEW: 权重网络（MW-Net 的简化版） =====
class WeightNet(nn.Module):
    """
    输入：每个样本的 loss（标量），shape: (B,) 或 (B,1)
    输出：每个样本的权重 w \in (0,1)，shape: (B,)
    """
    def __init__(self, hidden_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, losses):
        # losses: (B,) or (B,1)
        if losses.dim() == 1:
            losses = losses.unsqueeze(1)
        w = self.net(losses)
        return w.squeeze(1)


# ===== NEW: 计算 Class-Balanced 权重（CB-Loss） =====
def build_cb_weight(num_classes, cls_num_list, beta=0.9999, device=None):
    """
    cls_num_list: 每个类别在标注数据中的样本数 [n_0, n_1, ..., n_{C-1}]
    返回: Tensor shape (num_classes,)
    """
    cls_num = np.array(cls_num_list, dtype=np.float32)  # (C,)
    effective_num = 1.0 - np.power(beta, cls_num)
    # 避免除零：若某类没有样本，则权重设为 0
    effective_num = np.where(cls_num > 0, effective_num, 1.0)
    weights = (1.0 - beta) / effective_num
    # 可选：归一化，让平均权重约为 1
    weights = weights / np.mean(weights)
    cb_weight = torch.tensor(weights, dtype=torch.float32)
    if device is not None:
        cb_weight = cb_weight.to(device)
    return cb_weight


class Global(object):
    def __init__(self, args):
        self.model = ResNet(
            resnet_size=8, scaling=4,
            save_activations=False, group_norm_num_groups=None,
            freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes
        )

        self.model.cuda(args.gpu_id)
        self.num_classes = args.num_classes

    # 合并全局模型
    def initialize_for_model_fusion(self, list_dicts_local_params: list, list_nums_local_data: list):
        # FedAvg
        fedavg_global_params = copy.deepcopy(list_dicts_local_params[0])  # 拷贝第一个客户端的参数
        for name_param in list_dicts_local_params[0]:                     # 遍历每个参数名
            list_values_param = []
            for dict_local_params, num_local_data in zip(list_dicts_local_params, list_nums_local_data):
                list_values_param.append(dict_local_params[name_param] * num_local_data)
            value_global_param = sum(list_values_param) / sum(list_nums_local_data)
            fedavg_global_params[name_param] = value_global_param
        return fedavg_global_params                                       # 返回联邦平均

    # 全局模型参数字典、 测试数据集、 batchsize
    def fedavg_eval(self, fedavg_params, data_test, batch_size_test):
        self.model.load_state_dict(fedavg_params)
        self.model.eval()
        with no_grad():
            test_loader = DataLoader(data_test, batch_size_test)
            num_corrects = 0
            for data_batch in test_loader:
                images, labels = data_batch
                images, labels = images.cuda(args.gpu_id), labels.cuda(args.gpu_id)
                _, outputs = self.model(images)
                _, predicts = max(outputs, -1)
                num_corrects += sum(eq(predicts.cpu(), labels.cpu())).item()
            accuracy = num_corrects / len(data_test)
        return accuracy

    def download_params(self):
        return self.model.state_dict()


class Local(object):
    # ===== 修改：增加 cls_num_list，用于 CB-Loss =====
    def __init__(self, args, cls_num_list):
        device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

        # 本地可训练模型
        self.local_model = ResNet(
            resnet_size=8, scaling=4,
            save_activations=False, group_norm_num_groups=None,
            freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes
        ).to(device)

        # ===== NEW: meta_model，用于 MW-FixMatch-Lite 的虚拟更新 =====
        self.meta_model = ResNet(
            resnet_size=8, scaling=4,
            save_activations=False, group_norm_num_groups=None,
            freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes
        ).to(device)

        # ===== NEW: 权重网络（WeightNet）=====
        self.weight_net = WeightNet(hidden_dim=100).to(device)

        self.criterion = CrossEntropyLoss().to(device)

        self.optimizer = SGD(
            self.local_model.parameters(),
            lr=args.lr_local_training,
            momentum=0.9,
            weight_decay=1e-4
        )

        # ===== NEW: 权重网络的优化器 =====
        lr_w = getattr(args, "lr_weight_net", 1e-3)
        self.optimizer_w = torch.optim.Adam(
            self.weight_net.parameters(),
            lr=lr_w,
            betas=(0.9, 0.999),
            weight_decay=1e-4
        )

        # ===== NEW: 预计算 Class-Balanced 权重 =====
        beta_cb = getattr(args, "cb_beta", 0.9999)
        self.cb_weight = build_cb_weight(
            num_classes=args.num_classes,
            cls_num_list=cls_num_list,
            beta=beta_cb,
            device=device
        )

        self.device = device

    def fixmatch_train(self, args, data_client_labeled, data_client_unlabeled, global_params, r):
        """
        MW-FixMatch-Lite 版本地训练：
        1) 用 meta_model + meta-loss 更新权重网络（WeightNet）
        2) 用更新后的权重网络，对 Lx / Lu 加权，训练 local_model
        """

        # 加载客户端数据
        self.labeled_trainloader = DataLoader(
            dataset=data_client_labeled,
            sampler=RandomSampler(data_client_labeled),
            batch_size=args.batch_size_local_labeled_fixmatch,
            drop_last=False, num_workers=2, pin_memory=True, worker_init_fn=worker_init_fn
        )
        self.unlabeled_trainloader = DataLoader(
            dataset=data_client_unlabeled,
            sampler=RandomSampler(data_client_unlabeled),
            batch_size=args.batch_size_local_labeled_fixmatch * args.mu,  # mu 倍无标注
            drop_last=False, num_workers=2, pin_memory=True, worker_init_fn=worker_init_fn
        )

        # 从全局模型拷贝权重
        self.local_model.load_state_dict(global_params)
        self.meta_model.load_state_dict(global_params)
        self.local_model.train()
        self.meta_model.train()

        for local_epoch in range(args.local_epochs):
            labeled_iter = iter(self.labeled_trainloader)
            unlabeled_iter = iter(self.unlabeled_trainloader)

            # 以无标注批次数为主
            local_iter = int(len(data_client_unlabeled) / (args.batch_size_local_labeled_fixmatch * args.mu))

            for step in range(local_iter):
                # ---- 有标注：weak ----
                try:
                    inputs_x, targets_x = next(labeled_iter)
                except StopIteration:
                    labeled_iter = iter(self.labeled_trainloader)
                    inputs_x, targets_x = next(labeled_iter)

                # ---- 无标注：weak/strong ----
                try:
                    inputs_u_w, inputs_u_s, _ = next(unlabeled_iter)
                except StopIteration:
                    unlabeled_iter = iter(self.unlabeled_trainloader)
                    inputs_u_w, inputs_u_s, _ = next(unlabeled_iter)

                inputs_x = inputs_x.to(self.device)
                inputs_u_w = inputs_u_w.to(self.device)
                inputs_u_s = inputs_u_s.to(self.device)
                targets_x = targets_x.to(self.device)

                batch_size = inputs_x.shape[0]

                # ==========================================================
                # Step 1: 用 meta_model + meta-loss 更新权重网络（MW-FixMatch-Lite）
                # ==========================================================
                # 保证 meta_model 的参数从当前 local_model 同步
                self.meta_model.load_state_dict(self.local_model.state_dict())
                self.meta_model.train()

                # 1.1 meta-loss: 用同一个 batch 当 meta-batch（简单实现）
                with torch.no_grad():  # 先前向一遍用于 L_M(theta)，不需要梯度
                    _, logits_meta_theta = self.meta_model(inputs_x)
                    L_M_theta = F.cross_entropy(logits_meta_theta, targets_x, reduction='mean')

                # 1.2 在 meta_model 上计算训练损失 Lx_meta / Lu_meta
                inputs_all_meta = self.interleave(
                    torch.cat((inputs_x, inputs_u_w, inputs_u_s)),
                    2 * args.mu + 1
                ).to(self.device)
                _, logits_all_meta = self.meta_model(inputs_all_meta)
                logits_all_meta = self.de_interleave(logits_all_meta, 2 * args.mu + 1)

                logits_x_meta = logits_all_meta[:batch_size]
                logits_u_w_meta, logits_u_s_meta = logits_all_meta[batch_size:].chunk(2)

                # 有监督 per-sample loss
                Lx_meta = F.cross_entropy(logits_x_meta, targets_x, reduction='none')

                # 无监督 per-sample loss
                with torch.no_grad():
                    probs_u_w_meta = torch.softmax(logits_u_w_meta / args.T, dim=-1)
                    conf_u_meta, targets_u_meta = probs_u_w_meta.max(dim=-1)  # 硬标签
                    mask_meta = conf_u_meta.ge(args.threshold).float()        # 置信度过滤

                Lu_meta = F.cross_entropy(logits_u_s_meta, targets_u_meta, reduction='none')
                Lu_meta = Lu_meta * mask_meta  # (B*mu,)

                # 1.3 用旧的 φ 计算样本权重（但不对 φ 求梯度）
                with torch.no_grad():
                    # CB 权重
                    cb_weight_batch = self.cb_weight[targets_x]  # (B,)

                    w_l_star = self.weight_net(Lx_meta.detach())
                    w_l_star = w_l_star * cb_weight_batch

                    w_u_star = self.weight_net(Lu_meta.detach())

                L_main_star = (Lx_meta * w_l_star).mean() + args.lambda_u * (Lu_meta * w_u_star).mean()

                # 1.4 对 meta_model 做一步“虚拟更新”以得到 theta*
                grads_meta = torch.autograd.grad(
                    L_main_star, self.meta_model.parameters(), create_graph=False, retain_graph=False
                )

                # 手动 SGD 更新一次 meta_model 参数： theta* = theta - lr * grad
                meta_state_dict = self.meta_model.state_dict()
                lr_inner = getattr(args, "lr_meta", args.lr_local_training)

                with torch.no_grad():
                    for (name, param), grad in zip(self.meta_model.named_parameters(), grads_meta):
                        if grad is not None:
                            meta_state_dict[name] = param - lr_inner * grad
                        else:
                            meta_state_dict[name] = param
                self.meta_model.load_state_dict(meta_state_dict)

                # 1.5 用更新后的 meta_model 计算 L_M(theta*)
                with torch.no_grad():
                    _, logits_meta_theta_star = self.meta_model(inputs_x)
                    L_M_theta_star = F.cross_entropy(logits_meta_theta_star, targets_x, reduction='mean')

                diff_meta = (L_M_theta_star - L_M_theta).detach()  # 标量

                # 1.6 用近似目标 L_W(phi) = (L_M(theta*) - L_M(theta)) * mean(w)
                #      来更新权重网络 φ
                Lx_detach = Lx_meta.detach()
                Lu_detach = Lu_meta.detach()
                cb_weight_batch = self.cb_weight[targets_x]

                w_l_phi = self.weight_net(Lx_detach)
                w_l_phi = w_l_phi * cb_weight_batch

                w_u_phi = self.weight_net(Lu_detach)

                weights_mean = w_l_phi.mean() + w_u_phi.mean()
                L_W = diff_meta * weights_mean

                self.optimizer_w.zero_grad()
                L_W.backward()
                self.optimizer_w.step()

                # ==========================================================
                # Step 2: 用更新后的权重网络 φ 训练 local_model（真正更新 θ）
                # ==========================================================
                inputs_all = self.interleave(
                    torch.cat((inputs_x, inputs_u_w, inputs_u_s)),
                    2 * args.mu + 1
                ).to(self.device)
                _, logits_all = self.local_model(inputs_all)
                logits_all = self.de_interleave(logits_all, 2 * args.mu + 1)

                logits_x = logits_all[:batch_size]
                logits_u_w, logits_u_s = logits_all[batch_size:].chunk(2)

                Lx = F.cross_entropy(logits_x, targets_x, reduction='none')

                with torch.no_grad():
                    probs_u_w = torch.softmax(logits_u_w / args.T, dim=-1)
                    conf_u, targets_u = probs_u_w.max(dim=-1)
                    mask = conf_u.ge(args.threshold).float()

                Lu = F.cross_entropy(logits_u_s, targets_u, reduction='none')
                Lu = Lu * mask

                # 用最新的 φ 计算权重，但不对 φ 回传梯度（仅更新 θ）
                with torch.no_grad():
                    cb_weight_batch = self.cb_weight[targets_x]
                    w_l = self.weight_net(Lx.detach())
                    w_l = w_l * cb_weight_batch

                    w_u = self.weight_net(Lu.detach())

                Lx_final = (Lx * w_l).mean()
                Lu_final = (Lu * w_u).mean()
                loss = Lx_final + args.lambda_u * Lu_final

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # 可选日志
                logging.info(
                    f'[Round {r}] Epoch {local_epoch} Step {step} | '
                    f'Lx={Lx_final.item():.4f} Lu={Lu_final.item():.4f} '
                    f'mask={(mask.mean().item() if mask.numel()>0 else 0):.3f} '
                    f'L_M(theta)={L_M_theta.item():.4f} L_M(theta*)={L_M_theta_star.item():.4f}'
                )

        return copy.deepcopy(self.local_model.state_dict())

    # 交错工具（保持你原来的实现）
    def interleave(self, x, size):
        s = list(x.shape)
        return x.reshape([-1, size] + s[1:]).transpose(0, 1).reshape([-1] + s[1:])

    def de_interleave(self, x, size):
        s = list(x.shape)
        return x.reshape([size, -1] + s[1:]).transpose(0, 1).reshape([-1] + s[1:])


def fixmatch(alpha):
    args = args_parser()

    log_dir = f'./results/{args.dataset}/log/fixmatch'
    os.makedirs(log_dir, exist_ok=True)

    log_file = os.path.join(log_dir, f'fixmatch_{alpha}.log')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filename=log_file
    )

    if args.dataset == 'CIFAR10':
        args.num_classes = 10
        args.num_labeled = 500
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2023, 0.1994, 0.2010)),
        ])
        data_local_training = datasets.CIFAR10(args.path_cifar10, train=True, download=True, transform=None)
        data_global_test = datasets.CIFAR10(args.path_cifar10, train=False, transform=transform_test)

    elif args.dataset == 'CIFAR100':
        args.num_classes = 100
        args.num_labeled = 50
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408),
                                 (0.2675, 0.2565, 0.2761)),
        ])
        data_local_training = datasets.CIFAR100(args.path_cifar100, train=True, download=True, transform=None)
        data_global_test = datasets.CIFAR100(args.path_cifar100, train=False, transform=transform_test)

    elif args.dataset == 'SVHN':
        args.num_classes = 10
        args.num_labeled = 460
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728),
                                 (0.1980, 0.2010, 0.1970)),
        ])
        data_local_training = datasets.SVHN(args.path_svhn, split='train', download=True, transform=None)
        data_global_test = datasets.SVHN(args.path_svhn, split='test', transform=transform_test, download=True)

    elif args.dataset == 'CINIC10':
        args.num_classes = 10
        args.num_labeled = 900
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4789, 0.4723, 0.4305),
                                 (0.2421, 0.2383, 0.2587)),
        ])
        data_local_training = CINIC10(root=args.path_cinic10, split='train', transform=None)
        data_global_test = CINIC10(root=args.path_cinic10, split='test', transform=transform_test)

    else:
        print(
            f"Error: Unsupported dataset {args.dataset}. Please specify one of the following: CIFAR10, CIFAR100, CINIC10 or SVHN.")
        exit(1)

    print(
        'dataset:{dataset}\n'
        'num_classes:{num_classes}\n'
        'num_labeled:{num_labeled}\n'
        'non_iid:{alpha}\n'
        'mu:{mu}\n'
        'num_rounds:{num_rounds}\n'
        'batch_label:{batch_label}, batch_unlabel:{batch_unlabel}'.format(
            dataset=args.dataset,
            num_classes=args.num_classes,
            num_labeled=args.num_labeled,
            alpha=alpha,
            mu=args.mu,
            num_rounds=args.num_rounds,
            batch_label=args.batch_size_local_labeled,
            batch_unlabel=args.batch_size_local_labeled * args.mu,
        ))

    random_state = np.random.RandomState(args.seed)

    # 不同类别的索引
    list_label2indices = classify_label(data_local_training, args.num_classes)

    # 划分标记数据和未标记数据
    list_label2indices_labeled, list_label2indices_unlabeled = partition_train(
        list_label2indices, args.num_labeled
    )

    # ===== NEW: 统计每个类别标注样本数，用于 CB-Loss =====
    cls_num_list = [len(idxs) for idxs in list_label2indices_labeled]

    # IID
    if alpha == 0:
        list_client2indices_labeled = clients_indices_homo(
            list_label2indices=list_label2indices_labeled,
            num_classes=args.num_classes,
            num_clients=args.num_clients
        )
        list_client2indices_unlabeled = clients_indices_homo(
            list_label2indices=list_label2indices_unlabeled,
            num_classes=args.num_classes,
            num_clients=args.num_clients
        )
    # Non-IID
    else:
        list_client2indices_labeled = clients_indices(
            list_label2indices=list_label2indices_labeled,
            num_classes=args.num_classes,
            num_clients=args.num_clients,
            non_iid_alpha=alpha, seed=0
        )

        list_client2indices_unlabeled = clients_indices(
            list_label2indices=list_label2indices_unlabeled,
            num_classes=args.num_classes,
            num_clients=args.num_clients,
            non_iid_alpha=alpha, seed=0
        )

    # Show data distribubution
    show_clients_data_distribution(
        data_local_training,
        list_client2indices_labeled,
        list_client2indices_unlabeled,
        args.num_classes
    )

    # 把有标签样本无标签化加入无标签集合
    for client in range(args.num_clients):
        list_client2indices_unlabeled[client].extend(list_client2indices_labeled[client])

    global_model = Global(args)
    # ===== 修改：Local 需要 cls_num_list，用于 CB-Loss =====
    local_model = Local(args, cls_num_list)

    total_clients = list(range(args.num_clients))

    indices2data_labeled = Indices2Dataset_labeled(data_local_training)
    indices2data_unlabeled = Indices2Dataset_unlabeled_fixmatch(data_local_training)

    fedavg_acc = []

    # FL training
    for r in tqdm(range(1, args.num_rounds + 1), desc='Server'):
        t0 = time.time()

        dict_global_params = global_model.download_params()

        online_clients = random_state.choice(total_clients, args.num_online_clients, replace=False)
        list_dicts_local_params = []
        list_nums_local_data = []

        # client training
        for client in online_clients:
            indices2data_labeled.load(list_client2indices_labeled[client])
            data_client_labeled = indices2data_labeled

            indices2data_unlabeled.load(list_client2indices_unlabeled[client])
            data_client_unlabeled = indices2data_unlabeled

            # 该客户端总数据数（标注 + 未标注）
            list_nums_local_data.append(len(data_client_labeled) + len(data_client_unlabeled))

            local_params = local_model.fixmatch_train(
                args, data_client_labeled, data_client_unlabeled,
                copy.deepcopy(dict_global_params), r
            )
            list_dicts_local_params.append(copy.deepcopy(local_params))

        fedavg_params = global_model.initialize_for_model_fusion(
            list_dicts_local_params, list_nums_local_data
        )
        global_acc = global_model.fedavg_eval(
            copy.deepcopy(fedavg_params), data_global_test, args.batch_size_test
        )
        fedavg_acc.append(global_acc)
        print('round {round} accuracy:{global_acc}'.format(
            round=r,
            global_acc=global_acc))

        result_dir = f'./results/{args.dataset}'
        os.makedirs(result_dir, exist_ok=True)
        result_file = f'{result_dir}/SAGE={alpha}.csv'
        acc_num_pseudo_label_csv_index = list(range(1, len(fedavg_acc) + 1))
        acc_num_pseudo_label_csv_df = pd.DataFrame(
            {'acc': fedavg_acc},
            index=acc_num_pseudo_label_csv_index
        )
        acc_num_pseudo_label_csv_df.to_csv(result_file, encoding='utf-8-sig')


def set_seed(seed):
    torch.manual_seed(seed)  # CPU
    torch.cuda.manual_seed(seed)  # GPU
    torch.cuda.manual_seed_all(seed)  # 多 GPU
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id):
    seed = 7 + worker_id
    np.random.seed(seed)
    random.seed(seed)


if __name__ == '__main__':
    set_seed(7)
    args = args_parser()
    fixmatch(args.alpha)

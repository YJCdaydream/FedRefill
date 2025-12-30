# train_fixmatch.py
from torchvision import datasets
from torchvision.transforms import transforms
from options import args_parser
from Dataset.dataset import (
    classify_label, show_clients_data_distribution,
    Indices2Dataset_labeled, Indices2Dataset_labeled_dual_augment, 
    Indices2Dataset_unlabeled_fixmatch, partition_train
)
from Dataset.sample_dirichlet import clients_indices, clients_indices_homo
import numpy as np
import pandas as pd
from Dataset.CINIC10 import CINIC10
from tqdm import tqdm
import copy
import torch
import random
from torch.utils.data import DataLoader
import logging
import os
import importlib
from global_model import Global

def fixmatch(args):
    alpha = args.alpha

    # ========= 动态导入 Local 类（根据 --local_module）=========
    # 如：--local_module local      -> local.py 里的 Local
    #     --local_module local_v2   -> local_v2.py 里的 Local
    local_mod = importlib.import_module(args.local_module)
    LocalClass = getattr(local_mod, 'Local')

    log_dir = f'./results/{args.dataset}/logs'
    os.makedirs(log_dir, exist_ok=True)

    module_tag = args.local_module.replace('.', '_')  # 防止有包名导致路径问题
    log_name = f'{args.dataset}_local={module_tag}_alpha={alpha}_seed={args.seed}.log'
    log_file = os.path.join(log_dir, log_name)

    
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        filename=log_file
                        )

    # ========== 数据集选择 ==========
    if args.dataset == 'CIFAR10':
        args.num_classes = 10
        args.num_labeled = 200
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2023, 0.1994, 0.2010)),
        ])
        data_local_training = datasets.CIFAR10(
            args.path_cifar10, train=True, download=True, transform=None
        )
        data_global_test = datasets.CIFAR10(
            args.path_cifar10, train=False, transform=transform_test
        )

    elif args.dataset == 'CIFAR100':
        args.num_classes = 100
        args.num_labeled = 50
        #args.num_rounds = 500
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408),
                                 (0.2675, 0.2565, 0.2761)),
        ])
        data_local_training = datasets.CIFAR100(
            args.path_cifar100, train=True, download=True, transform=None
        )
        data_global_test = datasets.CIFAR100(
            args.path_cifar100, train=False, transform=transform_test
        )

    elif args.dataset == 'SVHN':
        args.num_classes = 10
        args.num_labeled = 250
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728),
                                 (0.1980, 0.2010, 0.1970)),
        ])
        data_local_training = datasets.SVHN(
            args.path_svhn, split='train', download=True, transform=None
        )
        data_global_test = datasets.SVHN(
            args.path_svhn, split='test', transform=transform_test, download=True
        )

    elif args.dataset == 'CINIC10':
        args.num_classes = 10
        args.num_labeled = 900
        args.num_rounds = 1000
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4789, 0.4723, 0.4305),
                                 (0.2421, 0.2383, 0.2587)),
        ])
        data_local_training = CINIC10(
            root=args.path_cinic10, split='train', transform=None
        )
        data_global_test = CINIC10(
            root=args.path_cinic10, split='test', transform=transform_test
        )

    else:
        print(
            f"Error: Unsupported dataset {args.dataset}. "
            f"Please specify one of: CIFAR10, CIFAR100, CINIC10 or SVHN."
        )
        exit(1)

    print(
        'local_module:{local_module}\n'
        'lr:{lr_local_training}\n'
        'dataset:{dataset}\n'
        'num_classes:{num_classes}\n'
        'num_labeled:{num_labeled}\n'
        'non_iid:{alpha}\n'
        'mu:{mu}\n'
        'num_rounds:{num_rounds}\n'
        'batch_label:{batch_label}, batch_unlabel:{batch_unlabel}'.format(
            local_module=args.local_module,
            lr_local_training=args.lr_local_training,
            dataset=args.dataset,
            num_classes=args.num_classes,
            num_labeled=args.num_labeled,
            alpha=alpha,
            mu=args.mu,
            num_rounds=args.num_rounds,
            batch_label=args.batch_size_local_labeled,
            batch_unlabel=args.batch_size_local_unlabeled,
        )
    )

    random_state = np.random.RandomState(args.seed)

    # === 按 label 分类索引 ===
    list_label2indices = classify_label(data_local_training, args.num_classes)

    # === 取出 labeled / unlabeled 索引 ===
    list_label2indices_labeled, list_label2indices_unlabeled = partition_train(
        list_label2indices, args.num_labeled
    )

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
            non_iid_alpha=alpha,
            seed=0
        )
        list_client2indices_unlabeled = clients_indices(
            list_label2indices=list_label2indices_unlabeled,
            num_classes=args.num_classes,
            num_clients=args.num_clients,
            non_iid_alpha=alpha,
            seed=0
        )

    # 显示数据分布
    show_clients_data_distribution(
        data_local_training,
        list_client2indices_labeled,
        list_client2indices_unlabeled,
        args.num_classes
    )

    # === 初始化全局 / 本地模型 ===
    global_model = Global(args)
    local_model = LocalClass(args)

    total_clients = list(range(args.num_clients))

    # 根据 local_module 选择合适的 Dataset 类
    # InterLUDE 系列需要双增强，其他算法使用单增强
    if args.local_module not in ['sage', 'fixmatch']:
        indices2data_labeled = Indices2Dataset_labeled_dual_augment(data_local_training)
    else:
        indices2data_labeled = Indices2Dataset_labeled(data_local_training)
    
    indices2data_unlabeled = Indices2Dataset_unlabeled_fixmatch(data_local_training)

    fedavg_acc = []

    # ========== 联邦训练 ==========
    for r in tqdm(range(1, args.num_rounds + 1), desc='Server'):

        # =========================================================================
        # [Trick] 动态衰减 Fusion Strength (Alpha Annealing)
        # 针对 InterLUDE3point，在后期降低噪声以解决乏力问题
        # =========================================================================
        # if args.local_module in  ['InterLUDE', 'interlude', 'InterLUDE3point', 'Inter_wise_soft']:
        #     # 策略：前1000轮从 0.1 线性衰减到 0.01，之后保持 0.01
        #     decay_steps = 1000
        #     initial_alpha = 0.1
        #     min_alpha = 0.01
            
        #     if r <= decay_steps:
        #         current_alpha = initial_alpha * (1 - r / decay_steps)
        #         current_alpha = max(min_alpha, current_alpha)
        #     else:
        #         current_alpha = min_alpha
            
        #     # 直接更新本地模型实例的属性，确保当次训练生效
        #     if hasattr(local_model, 'alpha_fusion'):
        #         local_model.alpha_fusion = current_alpha
            
            # (可选) 打印一下 alpha 值确认衰减生效
            # if r % 100 == 0:
            #     print(f"\n[Round {r}] Dynamic Fusion Strength: {current_alpha:.4f}")
        # =========================================================================

        dict_global_params = global_model.download_params()

        online_clients = random_state.choice(
            total_clients, args.num_online_clients, replace=False
        )
        list_dicts_local_params = []
        list_nums_local_data = []

        # client training
        for client in online_clients:
            indices2data_labeled.load(list_client2indices_labeled[client])
            data_client_labeled = indices2data_labeled

            indices2data_unlabeled.load(list_client2indices_unlabeled[client])
            data_client_unlabeled = indices2data_unlabeled

            list_nums_local_data.append(
                len(data_client_labeled) + len(data_client_unlabeled)
            )
            
            local_params = local_model.fixmatch_train(
                args,
                data_client_labeled,
                data_client_unlabeled,
                copy.deepcopy(dict_global_params),
                r
                # current_alpha
            )
            list_dicts_local_params.append(copy.deepcopy(local_params))

        fedavg_params = global_model.initialize_for_model_fusion(
            list_dicts_local_params, list_nums_local_data
        )

        global_acc = global_model.fedavg_eval(
            copy.deepcopy(fedavg_params), data_global_test, args.batch_size_test
        )
        fedavg_acc.append(global_acc)

        # 同时使用 logging 和 print 确保输出
        acc_msg = f' round {r} accuracy: {global_acc:.4f}'
        # logging.info(acc_msg)
        print(acc_msg, flush=True)  # flush=True 立即刷新输出缓冲区

        result_dir = f'./results/{args.dataset}'
        os.makedirs(result_dir, exist_ok=True)
        result_file = f'{result_dir}/SAGE={alpha}.csv'
        acc_num_pseudo_label_csv_index = list(range(1, len(fedavg_acc) + 1))
        acc_num_pseudo_label_csv_df = pd.DataFrame(
            {'acc': fedavg_acc}, index=acc_num_pseudo_label_csv_index
        )
        acc_num_pseudo_label_csv_df.to_csv(result_file, encoding='utf8')


if __name__ == '__main__':
    torch.manual_seed(7)        # cpu
    torch.cuda.manual_seed(7)   # gpu
    np.random.seed(7)           # numpy
    random.seed(7)
    torch.backends.cudnn.deterministic = True  # cudnn

    args = args_parser()
    fixmatch(args)

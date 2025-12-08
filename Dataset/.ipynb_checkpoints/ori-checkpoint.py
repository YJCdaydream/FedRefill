import numpy as np
from torch.utils.data.dataset import Dataset
import copy
import math

import numpy as np
from PIL import Image
from torchvision import datasets
from torchvision import transforms

from .randaugment import RandAugmentMC
from Dataset.sample_dirichlet import clients_indices, clients_indices_unlabel  # 现在可以不用也没关系

import time


def classify_label(dataset, num_classes: int):
    list1 = [[] for _ in range(num_classes)]
    for idx, datum in enumerate(dataset):
        list1[datum[1]].append(idx)
    return list1


def show_clients_data_distribution(dataset, clients_indices_labeled, clients_indices_unlabeled, num_classes):
    dict_per_client_labeled = []

    for client, indices in enumerate(zip(clients_indices_labeled, clients_indices_unlabeled)):
        nums_data_labeled = [0 for _ in range(num_classes)]
        nums_data_unlabeled = [0 for _ in range(num_classes)]
        idx_labeled, idx_unlabeled = indices
        for idx in idx_labeled:
            label = dataset[idx][1]
            nums_data_labeled[label] += 1
        dict_per_client_labeled.append(nums_data_labeled)
        for idx in idx_unlabeled:
            label = dataset[idx][1]
            nums_data_unlabeled[label] += 1
        print(f'client {client} labeled number per class : {nums_data_labeled}')
        print(f'client {client} unlabeled number per class  : {nums_data_unlabeled}')
    return dict_per_client_labeled


def partition_train(list_label2indices: list, ipc):
    """
    按类先切出 labeled / unlabeled：
      - 每类前 ipc 个作为 labeled
      - 其余作为 unlabeled
    """
    list_label2indices_labeled = []
    list_label2indices_unlabeled = []

    for indices in list_label2indices:
        idx_shuffle = np.random.permutation(indices)
        list_label2indices_labeled.append(idx_shuffle[:ipc])
        list_label2indices_unlabeled.append(idx_shuffle[ipc:])
    return list_label2indices_labeled, list_label2indices_unlabeled


def compute_clients_labeled_data_distribution(dataset, clients_indices_labeled, num_classes):
    dict_per_client_labeled = []
    nums_data_labeled = [0 for _ in range(num_classes)]
    for idx in clients_indices_labeled:
        label = dataset[idx][1]
        nums_data_labeled[label] += 1
    dict_per_client_labeled.append(nums_data_labeled)
    return dict_per_client_labeled


def partition_train_teach(list_label2indices: list, ipc, seed=None):
    random_state = np.random.RandomState(0)
    list_label2indices_teach = []

    for indices in list_label2indices:
        random_state.shuffle(indices)
        list_label2indices_teach.append(indices[:ipc])

    return list_label2indices_teach


def partition_unlabel(list_label2indices: list, num_data_train: int):
    random_state = np.random.RandomState(0)
    list_label2indices_unlabel = []

    for indices in list_label2indices:
        random_state.shuffle(indices)
        list_label2indices_unlabel.append(indices[:num_data_train // 100])
    return list_label2indices_unlabel


def label_indices2indices(list_label2indices):
    indices_res = []
    for indices in list_label2indices:
        indices_res.extend(indices)
    return indices_res


# ===================== Dataset 封装 =====================

class Indices2Dataset_labeled(Dataset):
    """
    监督数据集封装：
      - MNIST (灰度图, mode='L')：Resize 到 32，复制到 3 通道，使用 MNIST 的 mean/std
      - CIFAR 风格数据：使用标准 CIFAR augment + normalize
    """
    def __init__(self, dataset):
        self.dataset = dataset
        self.indices = None

    def load(self, indices: list):
        self.indices = indices
        self.client_dataset = [self.dataset[i] for i in indices]

    def __getitem__(self, idx):
        image, label = self.dataset[self.indices[idx]]

        # ===== MNIST（灰度图）分支 =====
        if isinstance(image, Image.Image) and image.mode == "L":
            mnist_mean = (0.1307, 0.1307, 0.1307)
            mnist_std = (0.3081, 0.3081, 0.3081)

            label_trans = transforms.Compose([
                transforms.Resize(32),
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(
                    size=32,
                    padding=int(32 * 0.125),
                    padding_mode='reflect'
                ),
                transforms.ToTensor(),
                # 灰度扩展到 3 通道
                transforms.Lambda(lambda x: x.expand(3, -1, -1)),
                transforms.Normalize(mnist_mean, mnist_std),
            ])

        # ===== 其它数据集（CIFAR10/100, SVHN, CINIC10 等） =====
        else:
            label_trans = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(
                    size=32,
                    padding=int(32 * 0.125),
                    padding_mode='reflect'
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.4914, 0.4822, 0.4465),
                    std=(0.2471, 0.2435, 0.2616)
                ),
            ])

        image = label_trans(image)
        return image, label

    def __len__(self):
        return len(self.indices)


class Indices2Dataset_unlabeled_fixmatch(Dataset):
    """
    未标记数据封装，用于 FixMatch：
      - 返回 (weak_aug, strong_aug, label)（label 只用于统计/可视化，可忽略）
    """
    def __init__(self, dataset):
        self.dataset = dataset
        self.indices = None

    def load(self, indices: list):
        self.indices = indices
        self.client_dataset = [self.dataset[i] for i in self.indices]
        self.client_dataset_len = len(self.client_dataset)

    def fixmatch(self, image):
        # ===== MNIST（灰度图） =====
        if isinstance(image, Image.Image) and image.mode == "L":
            mnist_mean = (0.1307, 0.1307, 0.1307)
            mnist_std = (0.3081, 0.3081, 0.3081)

            weak = transforms.Compose([
                transforms.Resize(32),
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(
                    size=32,
                    padding=int(32 * 0.125),
                    padding_mode='reflect'
                ),
                transforms.ToTensor(),
                transforms.Lambda(lambda x: x.expand(3, -1, -1)),
                transforms.Normalize(mnist_mean, mnist_std),
            ])(image)

            strong = transforms.Compose([
                transforms.Resize(32),
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(
                    size=32,
                    padding=int(32 * 0.125),
                    padding_mode='reflect'
                ),
                RandAugmentMC(n=2, m=10),     # 在 PIL 上做
                transforms.ToTensor(),
                transforms.Lambda(lambda x: x.expand(3, -1, -1)),
                transforms.Normalize(mnist_mean, mnist_std),
            ])(image)

            return weak, strong

        # ===== CIFAR 风格（3 通道） =====
        self.weak = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(
                size=32,
                padding=int(32 * 0.125),
                padding_mode='reflect'
            ),
        ])

        self.strong = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(
                size=32,
                padding=int(32*0.125),
                padding_mode='reflect'
            ),
            RandAugmentMC(n=2, m=10),
        ])

        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2471, 0.2435, 0.2616)
            )
        ])

        weak = self.weak(image)
        strong = self.strong(image)
        return self.normalize(weak), self.normalize(strong)

    def __getitem__(self, idx):
        image, label = self.dataset[self.indices[idx]]
        image1, image2 = self.fixmatch(image)
        return image1, image2, label

    def __len__(self):
        return len(self.indices)


# ===================== 关键修改：标准 Dirichlet 划分函数 =====================

def clients_indices_dirichlet(list_label2indices, num_classes, num_clients, alpha, seed=0):
    """
    标准 Dirichlet(non_iid_alpha = alpha) 划分：
      - 输入：按类别分好的 indices：list_label2indices[c] = 该类所有样本 index
      - 输出：list_client2indices[k] = 第 k 个 client 的所有样本 index（含所有类）
    alpha 小 -> 更 non-IID；alpha 大 -> 更接近 IID。
    """
    rng = np.random.RandomState(seed)
    list_client2indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idx_c = np.array(list_label2indices[c])
        if len(idx_c) == 0:
            continue

        # 打乱该类的所有样本
        rng.shuffle(idx_c)

        # 对该类样本的 client 占比 ~ Dir(alpha)
        proportions = rng.dirichlet([alpha] * num_clients)
        # 用累计和来决定切分点
        proportions_cumsum = np.cumsum(proportions)
        proportions_cumsum[-1] = 1.0  # 避免浮点误差导致最后一段丢样本
        split_points = (proportions_cumsum * len(idx_c)).astype(int)

        idx_splits = np.split(idx_c, split_points[:-1])

        for k in range(num_clients):
            list_client2indices[k].extend(idx_splits[k].tolist())

    return list_client2indices


# ===================== IID & non-IID 划分接口 =====================

def list_IID_clients(list_label2indices_labeled, list_label2indices_unlabeled, num_classes, num_clients):
    """
    完全 IID：每个类均匀切成 num_clients 份，再按类拼起来。
    """
    labeled_per_client = int(len(list_label2indices_labeled[0]) / num_clients)
    unlabeled_per_client = int(len(list_label2indices_unlabeled[0]) / num_clients)

    random_state = np.random.RandomState(0)
    for class_id, data_all in enumerate(zip(list_label2indices_labeled, list_label2indices_unlabeled)):
        labeled_data, unlabeled_data = data_all
        # 打乱（虽然不影响均匀切）
        random_state.shuffle(labeled_data)
        random_state.shuffle(unlabeled_data)

        list_label2indices_labeled[class_id] = [
            labeled_data[i:i + labeled_per_client]
            for i in range(0, len(labeled_data), labeled_per_client)
        ]
        list_label2indices_unlabeled[class_id] = [
            unlabeled_data[i:i + unlabeled_per_client]
            for i in range(0, len(unlabeled_data), unlabeled_per_client)
        ]

    list_clients_labeled = [[] for _ in range(num_clients)]
    list_clients_unlabeled = [[] for _ in range(num_clients)]
    for client_id in range(num_clients):
        for class_id in range(num_classes):
            list_clients_labeled[client_id].extend(
                list(list_label2indices_labeled[class_id][client_id])
            )
            list_clients_unlabeled[client_id].extend(
                list(list_label2indices_unlabeled[class_id][client_id])
            )

    return list_clients_labeled, list_clients_unlabeled


def sampling_labeled_data_non_iid(args, data_local_training, list_label2indices_labeled,
                                  num_labeled_client, alpha, seed=0):
    """
    【重写】带 Dirichlet 的 labeled 划分：
      - 原来这块做了非常复杂的两段式采样，现在直接用标准 Dirichlet。
      - 一般情况下你传 num_labeled_client = args.num_clients 即可。
    """
    return clients_indices_dirichlet(
        list_label2indices=list_label2indices_labeled,
        num_classes=args.num_classes,
        num_clients=num_labeled_client,
        alpha=alpha,
        seed=seed
    )


def sampling_unlabeled_data_non_iid(args, list_label2indices_unlabeled,
                                    num_unlabeled_client, alpha, seed=0):
    """
    【重写】带 Dirichlet 的 unlabeled 划分：
      - 不再硬编码 [2000]*10 / 9+10 客户端那种奇怪拆法。
    """
    return clients_indices_dirichlet(
        list_label2indices=list_label2indices_unlabeled,
        num_classes=args.num_classes,
        num_clients=num_unlabeled_client,
        alpha=alpha,
        seed=seed
    )

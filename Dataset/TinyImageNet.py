import os
from torch.utils.data import Dataset
from PIL import Image


class TinyImageNet(Dataset):
    """
    假定目录结构是官方 tiny-imagenet-200 解压后的样子：

    tiny-imagenet-200/
        train/
            n01443537/
                images/
                    xxx.JPEG
                ...
        val/
            images/
                val_xxx.JPEG
            val_annotations.txt
        test/   # 可有可无，这里不使用
    """
    def __init__(self, root, split='train', transform=None):
        self.root = root
        self.split = split
        self.transform = transform

        self.samples = []
        self.targets = []

        if split == 'train':
            train_dir = os.path.join(root, 'train')
            wnids = sorted(os.listdir(train_dir))
            self.class_to_idx = {wnid: i for i, wnid in enumerate(wnids)}

            for wnid in wnids:
                img_dir = os.path.join(train_dir, wnid, 'images')
                for fname in os.listdir(img_dir):
                    if not fname.endswith('.JPEG'):
                        continue
                    path = os.path.join(img_dir, fname)
                    label = self.class_to_idx[wnid]
                    self.samples.append(path)
                    self.targets.append(label)

        elif split == 'val':
            # 官方的 val 只有一个 images 目录 + val_annotations.txt
            val_dir = os.path.join(root, 'val')
            img_dir = os.path.join(val_dir, 'images')
            anno_path = os.path.join(val_dir, 'val_annotations.txt')

            # 先解析所有 wnid，构建 class_to_idx
            wnids = set()
            with open(anno_path, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) < 2:
                        continue
                    wnids.add(parts[1])
            wnids = sorted(list(wnids))
            self.class_to_idx = {wnid: i for i, wnid in enumerate(wnids)}

            # 再根据 annotations 收集 image 路径和 label
            with open(anno_path, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) < 2:
                        continue
                    fname, wnid = parts[0], parts[1]
                    path = os.path.join(img_dir, fname)
                    label = self.class_to_idx[wnid]
                    self.samples.append(path)
                    self.targets.append(label)
        else:
            raise ValueError(f"Unknown split: {split}, only support 'train' or 'val'.")

        assert len(self.samples) == len(self.targets)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path = self.samples[index]
        target = self.targets[index]

        img = Image.open(path).convert('RGB')  # Tiny-ImageNet 是 64x64 RGB

        if self.transform is not None:
            img = self.transform(img)

        return img, target

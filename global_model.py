# global_model.py
import copy

import torch
from torch import max, eq, no_grad
from torch.utils.data import DataLoader

from Model.resnet import ResNet


class Global(object):
    def __init__(self, args):
        self.model = ResNet(
            resnet_size=8, scaling=4,
            save_activations=False, group_norm_num_groups=None,
            freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes
        )

        self.model.cuda(args.gpu_id)
        self.num_classes = args.num_classes
        self.gpu_id = args.gpu_id    # 不再依赖全局 args

    def initialize_for_model_fusion(self, list_dicts_local_params: list, list_nums_local_data: list):
        """FedAvg 聚合"""
        fedavg_global_params = copy.deepcopy(list_dicts_local_params[0])
        for name_param in list_dicts_local_params[0]:
            list_values_param = []
            for dict_local_params, num_local_data in zip(list_dicts_local_params, list_nums_local_data):
                list_values_param.append(dict_local_params[name_param] * num_local_data)
            value_global_param = sum(list_values_param) / sum(list_nums_local_data)
            fedavg_global_params[name_param] = value_global_param
        return fedavg_global_params

    def fedavg_eval(self, fedavg_params, data_test, batch_size_test):
        """在测试集上评估聚合后的模型"""
        self.model.load_state_dict(fedavg_params)
        self.model.eval()
        with no_grad():
            test_loader = DataLoader(data_test, batch_size_test)
            num_corrects = 0
            for images, labels in test_loader:
                images, labels = images.cuda(self.gpu_id), labels.cuda(self.gpu_id)
                _, outputs = self.model(images)
                _, predicts = max(outputs, -1)
                num_corrects += sum(eq(predicts.cpu(), labels.cpu())).item()
            accuracy = num_corrects / len(data_test)
        return accuracy

    def download_params(self):
        return self.model.state_dict()

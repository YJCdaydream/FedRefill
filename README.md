# SAGE

<div align="center">

<!-- Center-No-Ver-Bar-H1-H2 for GitHub, fork from https://gist.github.com/CodeByAidan/bb43bdb1c07c0933d8b67c23515fb912 -->
<div id="toc">
	<ul align="center" style="list-style: none">
		<summary>
			<h2> Mind the Gap: Confidence Discrepancy Can Guide Federated Semi-Supervised Learning
            Across Pseudo-Mismatch </h2>
			<h3> —— CVPR 2025 —— </h3>
		</summary>
	</ul>
</div>



[![arXiv](https://img.shields.io/badge/arXiv-2503.13227-b31b1b.svg)](https://arxiv.org/abs/2503.13227)
[![cvpr](https://img.shields.io/badge/CVPR-HomePage-blue)](https://cvpr.thecvf.com/virtual/2025/poster/33062)

*Original Title: Federated Semi-Supervised Learning via Pseudo-Correction utilizing Confidence Discrepancy.*

![pipeline.png](pipeline.png)

</div>

python 3.py \
    --path_bloodcell /root/workspace/sage/data/dataset2-master/images \
    --gpu_id 0 \
    --batch_size 32 \
    --epochs 20

### Abstract
Federated Semi-Supervised Learning (FSSL) aims to leverage unlabeled data across clients with limited labeled data to train a global model with strong generalization ability. Most FSSL methods rely on consistency regularization with pseudo-labels, converting predictions from local or global models into hard pseudo-labels as supervisory signals. However, we discover that the quality of pseudo-label is largely deteriorated by data heterogeneity, an intrinsic facet of federated learning. In this paper, we study the problem of FSSL in-depth and show that (1) heterogeneity exacerbates pseudo-label mismatches, further degrading model performance and convergence, and (2) local and global models' predictive tendencies diverge as heterogeneity increases. Motivated by these findings, we propose a simple and effective method called **S**emi-supervised **A**ggregation for **G**lobally-Enhanced **E**nsemble (SAGE), that can flexibly correct pseudo-labels based on confidence discrepancies. This strategy effectively mitigates performance degradation caused by incorrect pseudo-labels and enhances consensus between local and global models. Experimental results demonstrate that SAGE outperforms existing FSSL methods in both performance and convergence.

### Setup

1. Create a new Python environment:

   ```bash
   conda create --name sage python=3.8.18 
   conda activate sage
   ```

2. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

### Dataset

Supported datasets:

* CIFAR-10
* CIFAR-100
* CINIC-10
* SVHN

Before running, please ensure the dataset paths are correctly set in `options.py`.

### Usage

Here is an example shell script to run SAGE on CIFAR-100 :

```bash
python SAGE.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0
```
python fixmatch.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0
nohup python fixmatch.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > fixmatch.log 2>&1 &

Please replace `--dataset`, `--alpha`, and `--gpu_id` with appropriate values to customize the training configuration.


nohup python SAGE.py --dataset='CIFAR100' --alpha=0.1 --gpu_id=0
nohup python SAGE.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > sage1lr0.05.log 2>&1 &

nohup python SAGE.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=1 > sage1lr0.01.log 2>&1 &

nohup python fixmatch.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > fixmatchlr0.05.log 2>&1 &
nohup python fixmatch.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=1 > fixmatchlr0.01.log 2>&1 &

nohup python SAGE.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > sage1lr0.01local3.log 2>&1 &

nohup python feddb.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0

python feddb.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0

nohup python SAGE.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > sage/lr0.03_cli20_batch128.log 2>&1 &

nohup python feddb.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > feddb/lr0.03_cli20_batch128.log 2>&1 &

nohup python sage.py --dataset='CIFAR10' --lr_local_training=0.02 --alpha=0.1 --gpu_id=0 > sage/lr0.02_cli20_batch128.log 2>&1 & //525

nohup python sage.py --dataset='CIFAR10' --lr_local_training=0.01 --alpha=0.1 --gpu_id=1 > sage/lr0.01_cli20_batch128.log 2>&1 & //621

nohup python proto.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=1 > protolr0.03_cli20_batch128.log 2>&1 &

nohup python feddb.py --dataset='CIFAR10' --lr_local_training=0.02 --alpha=0.1 --gpu_id=0 > feddb/lr0.02_cli20_batch128.log 2>&1 &

nohup python feddb.py --dataset='CIFAR10' --lr_local_training=0.01 --alpha=0.1 --gpu_id=1 > feddb/lr0.01_cli20_batch128.log 2>&1 &

nohup python fixmatch.py --dataset='CIFAR10' --lr_local_training=0.01 --alpha=0.1 --gpu_id=1 > feddb/lr0.01_cli20_batch128.log 2>&1 &

nohup python sage1.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > sage/lr0.02_cli20_batch256.log 2>&1 &

nohup python fixmatch.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > fixmatch/lr0.02_cli20_batch256.log 2>&1 &


nohup python sage1.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > sage/ori_lr0.02_cli20_batch256.log 2>&1 &
nohup python sage.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > sage/ori_lr0.02_cli20_batch256.log 2>&1 &

nohup python sage.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > sage.log 2>&1 &

nohup python fixmatch.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > fixmatch/ori_lr0.02_cli20_batch256.log 2>&1 &


python proto.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0
nohup python proto.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > 2.log 2>&1 &

nohup python fixmatch1.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > fixmatch.log 2>&1 &

nohup python my.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > my1.log 2>&1 &

nohup python my.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > my.log 2>&1 &

nohup python st1t2.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > st1t2.log 2>&1 &
nohup python proto.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > cg.log 2>&1 &

nohup python abioneteacher.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > abioneteacher.log 2>&1 &

nohup python my.py --dataset='CINIC10' --alpha=0.1 --gpu_id=0 > my.log 2>&1 &

nohup python fixmatch.py --dataset='CIFAR100' --alpha=0.1 --gpu_id=0 > 100fixmatch.log 2>&1 &
nohup python my.py --dataset='CIFAR100' --alpha=0.1 --gpu_id=0 > 100my.log 2>&1 &
nohup python SAGE.py --dataset='CIFAR100' --alpha=0.1 --gpu_id=0 > 100sage.log 2>&1 &

python fixmatch.py --dataset='MNIST' --alpha=0.1 --gpu_id=0

nohup python fixmatch.py --dataset='MNIST' --alpha=0.1 --gpu_id=0 > 100MNISTfixmatch.log 2>&1 &

nohup python SAGE.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > 100MNISTsage.log 2>&1 &

nohup python my.py --dataset='MNIST' --alpha=0.1 --gpu_id=0 > 100MNISTmy.log 2>&1 &


nohup python sage.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > lastmy.log 2>&1 &

nohup python train.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > my.log 2>&1 &

nohup python abioneteacher.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > test.log 2>&1 &
nohup python SAGE.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > sage.log 2>&1 &
nohup python mynew.py --dataset='CIFAR100' --alpha=0.1 --gpu_id=0 > my.log 2>&1 &

nohup python my.py --dataset='CIFAR10' --alpha=0.1 --gpu_id=0 > my.log 2>&1 &\

nohup python test.py --dataset CIFAR10 --use_consistency --lambda_consistency 0.1 > test.log 2>&1 &

nohup python test.py --dataset CIFAR10 --use_mixup --mixup_alpha 0.75 > test1.log 2>&1 &

  --use_entropy_min --lambda_entropy 0.01 \
  

nohup python sage.py --dataset CIFAR10 > sage.log 2>&1 &
.py
nohup python abioneteacher.py --dataset SVHN > my.log 2>&1 &
nohup python sage.py --dataset SVHN > sage.log 2>&1 &

nohup python train.py --dataset CIFAR10 > sage.log 2>&1 &

python train.py --local_module my --dataset CIFAR10
python train.py --local_module sage --dataset CIFAR10
python train.py --local_module fixmatch --dataset CIFAR10

nohup python train.py --local_module sage --dataset SVHN > ./res1/svhn/sage_01.log 2>&1 &
nohup python train.py --local_module my --dataset CIFAR100 > ./res1/cifar100/my.log 2>&1 &
nohup python train.py --local_module my --dataset CIFAR10 > ./res1/cifar10/my.log 2>&1 &

nohup python train.py --local_module my --dataset CIFAR100 --alpha 1.0 > ./res1/cifar100/my10.log 2>&1 &


nohup python train.py --local_module fixmatch --dataset SVHN > ./res1/svhn/fixmatch01.log 2>&1 &

nohup python feddb_train.py --local_module feddb --dataset CIFAR10 > ./res1/svhn/feddb01.log 2>&1 &
## 原本的作者对这个项目的可读性非常差，因此写了这份文档来记录
# PhysMamba: 基于状态空间模型的生理信号监测系统

本项目是一个集成了多种深度学习（如 PhysMamba, PhysNet, PhysFormer）和传统无监督算法的生理信号（rPPG）提取与分析框架。项目核心在于利用 Mamba (State Space Models) 架构来提升从视频中恢复心率及血氧等生理指标的效率和准确性。
## ⚙️ 主要功能
多模型支持：包含最新的 PhysMamba 及其它经典模型（DeepPhys, TS-CAN, PhysNet 等）。

无监督算法库：集成了 GREEN, ICA, POS, CHROM 等经典传统 rPPG 算法。

自动化流水线：涵盖了数据预处理、模型训练、验证以及测试全流程。

多数据集兼容：支持 UBFC-rPPG, PURE, MMPD, COHFACE, BP4D+ 等主流公开数据集。
## 📂 项目结构简述
neural_methods/: 存放深度学习模型架构（model/）、损失函数（loss/）和训练器（trainer/）。

unsupervised_methods/: 存放传统的非深度学习生理信号提取方法。

configs/: 存放训练和推理的配置文件（.yaml）。

dataset/: 数据加载器逻辑，包括人脸检测（Haarcascade）。

mamba/ & causal-conv1d/: Mamba 模型的核心底层实现（C++/CUDA 扩展）。

evaluation/: 性能指标计算（MAE, RMSE, Pearson 相关系数）及 Bland-Altman 图绘制。
.
├── =1.2.0
├── Miniconda3-latest-Linux-x86_64.sh
├── Training_Log
├── __pycache__
│   ├── config.cpython-312.pyc
│   └── config.cpython-38.pyc
├── causal-conv1d
│   ├── AUTHORS
│   ├── LICENSE
│   ├── README.md
│   ├── build
│   │   ├── bdist.linux-x86_64
│   │   ├── lib.linux-x86_64-cpython-312
│   │   ├── lib.linux-x86_64-cpython-38
│   │   ├── temp.linux-x86_64-cpython-312
│   │   └── temp.linux-x86_64-cpython-38
│   ├── causal_conv1d
│   │   ├── __init__.py
│   │   └── causal_conv1d_interface.py
│   ├── causal_conv1d.egg-info
│   │   ├── PKG-INFO
│   │   ├── SOURCES.txt
│   │   ├── dependency_links.txt
│   │   ├── requires.txt
│   │   └── top_level.txt
│   ├── csrc
│   │   ├── causal_conv1d.cpp
│   │   ├── causal_conv1d.h
│   │   ├── causal_conv1d_bwd.cu
│   │   ├── causal_conv1d_common.h
│   │   ├── causal_conv1d_fwd.cu
│   │   ├── causal_conv1d_update.cu
│   │   └── static_switch.h
│   ├── dist
│   │   └── causal_conv1d-1.0.0-py3.8-linux-x86_64.egg
│   ├── setup.py
│   └── tests
│       └── test_causal_conv1d.py
├── config.py
├── configs
│   ├── infer_configs
│   │   ├── MMPD_INTRO_PHYSMAMBA.yaml
│   │   ├── PURE_INTRO_PHYSMAMBA.yaml
│   │   ├── PURE_MMPD_PHYSMAMBA.yaml
│   │   ├── PURE_UBFC-rPPG_PHYSMAMBA_BASIC.yaml
│   │   ├── UBFC-rPPG_MMPD_PHYSMAMBA_BASIC.yaml
│   │   ├── UBFC-rPPG_PURE_PHYSMAMBA_BASIC.yaml
│   │   └── UBFC_INTRO_PHYSMAMBA.yaml
│   └── train_configs
│       ├── MMPD_INTRO_PHYSMAMBA.yaml
│       ├── PURE_INTRO_PHYSMAMBA.yaml
│       ├── PURE_PURE_UBFC-rPPG_PHYSMAMBA_BASIC.yaml
│       ├── UBFC-rPPG_UBFC-rPPG_PURE_PHYSMAMBA.yaml
│       └── UBFC_INTRO_PHYSMAMBA.yaml
├── data
│   ├── PreprocessedData
│   │   └── experienment0
│   └── UBFC-rPPG
│       ├── Agreement.xlsx
│       ├── DATASET_1
│       ├── DATASET_2
│       ├── UBFC_DATASET.m
│       └── readme.txt
├── dataset
│   ├── __init__.py
│   ├── __pycache__
│   │   ├── __init__.cpython-312.pyc
│   │   └── __init__.cpython-38.pyc
│   ├── data_loader
│   │   ├── BP4DPlusBigSmallLoader.py
│   │   ├── BP4DPlusLoader.py
│   │   ├── BaseLoader.py
│   │   ├── COHFACELoader.py
│   │   ├── MMPDLoader.py
│   │   ├── PURELoader.py
│   │   ├── SCAMPSLoader.py
│   │   ├── UBFCPHYSLoader.py
│   │   ├── UBFCrPPGLoader.py
│   │   ├── __init__.py
│   │   └── __pycache__
│   └── haarcascade_frontalface_default.xml
├── demo_atTime.py
├── demo_video.py
├── evaluation
│   ├── BlandAltmanPy.py
│   ├── __pycache__
│   │   ├── BlandAltmanPy.cpython-38.pyc
│   │   ├── bigsmall_multitask_metrics.cpython-38.pyc
│   │   ├── metrics.cpython-38.pyc
│   │   └── post_process.cpython-38.pyc
│   ├── bigsmall_multitask_metrics.py
│   ├── metrics.py
│   └── post_process.py
├── figures
│   └── Pipeline.png
├── logs
├── main.py
├── mamba
│   ├── AUTHORS
│   ├── LICENSE
│   ├── README.md
│   ├── assets
│   │   └── selection.png
│   ├── benchmarks
│   │   └── benchmark_generation_mamba_simple.py
│   ├── build
│   │   ├── bdist.linux-x86_64
│   │   ├── lib.linux-x86_64-cpython-38
│   │   └── temp.linux-x86_64-cpython-38
│   ├── csrc
│   │   └── selective_scan
│   ├── dist
│   │   └── mamba_ssm-1.0.1-py3.8-linux-x86_64.egg
│   ├── evals
│   │   └── lm_harness_eval.py
│   ├── mamba_ssm
│   │   ├── __init__.py
│   │   ├── models
│   │   ├── modules
│   │   ├── ops
│   │   └── utils
│   ├── mamba_ssm.egg-info
│   │   ├── PKG-INFO
│   │   ├── SOURCES.txt
│   │   ├── dependency_links.txt
│   │   ├── requires.txt
│   │   └── top_level.txt
│   ├── setup.py
│   ├── test_mamba_module.py
│   └── tests
│       └── ops
├── neural_methods
│   ├── __init__.py
│   ├── __pycache__
│   │   └── __init__.cpython-38.pyc
│   ├── loss
│   │   ├── NegPearsonLoss.py
│   │   ├── PhysFormerLossComputer.py
│   │   ├── PhysNetNegPearsonLoss.py
│   │   ├── TorchLossComputer.py
│   │   ├── __init__.py
│   │   └── __pycache__
│   ├── model
│   │   ├── BigSmall.py
│   │   ├── DeepPhys.py
│   │   ├── EfficientPhys.py
│   │   ├── PhysFormer.py
│   │   ├── PhysMamba.py
│   │   ├── PhysNet.py
│   │   ├── TS_CAN.py
│   │   ├── __init__.py
│   │   └── __pycache__
│   └── trainer
│       ├── BaseTrainer.py
│       ├── BigSmallTrainer.py
│       ├── DeepPhysTrainer.py
│       ├── EfficientPhysTrainer.py
│       ├── PhysFormerTrainer.py
│       ├── PhysMambaTrainer.py
│       ├── PhysnetTrainer.py
│       ├── TscanTrainer.py
│       ├── __init__.py
│       └── __pycache__
├── output_image
├── project_structure.txt
├── python环境安装教程.txt
├── readme.md
├── requirements.txt
├── unsupervised_methods
│   ├── __init__.py
│   ├── __pycache__
│   │   ├── __init__.cpython-312.pyc
│   │   ├── __init__.cpython-38.pyc
│   │   ├── unsupervised_predictor.cpython-38.pyc
│   │   ├── utils.cpython-312.pyc
│   │   └── utils.cpython-38.pyc
│   ├── methods
│   │   ├── CHROME_DEHAAN.py
│   │   ├── GREEN.py
│   │   ├── ICA_POH.py
│   │   ├── LGI.py
│   │   ├── PBV.py
│   │   ├── POS_WANG.py
│   │   └── __pycache__
│   ├── unsupervised_predictor.py
│   └── utils.py
├── wip
│   └── label
│       ├── COHFACE_Comparison.csv
│       ├── COHFACE_Comparison.xlsx
│       ├── PURE_Comparison.csv
│       ├── PURE_Comparison.xlsx
│       ├── UBFC_Comparison.csv
│       ├── UBFC_Comparison.xlsx
│       ├── __init__.py
│       ├── comparision_PURE.csv
│       ├── comparison_COHFACE.csv
│       ├── comparison_UBFC.csv
│       └── read_gt_hr.py
└── 开始训练.md

65 directories, 135 files

## 🚀 快速开始
1. 环境准备
项目依赖于 Python 3.8+ 及 CUDA 环境。

Bash
### 安装基础依赖
pip install -r requirements.txt

### 安装 Mamba 相关扩展 (需 CUDA 环境)
cd causal-conv1d && python setup.py install
cd ../mamba && python setup.py install
2. 数据准备
将数据集放置在 data/ 目录下。例如，对于 UBFC-rPPG：

Plaintext
data/UBFC-rPPG/
├── DATASET_1
├── DATASET_2
└── ...
3. 运行训练
使用 main.py 并指定相应的配置文件：

Bash
python main.py --config configs/train_configs/UBFC-rPPG_UBFC-rPPG_PURE_PHYSMAMBA.yaml
4. 演示与测试
视频演示: 运行 python demo_video.py 查看实时提取效果。

性能评估: 运行 python evaluation/metrics.py 分析预测结果。

## 📊 性能指标
项目支持以下维度的评估：

Mean Absolute Error (MAE)

Root Mean Square Error (RMSE)

Pearson Correlation (ρ)

Bland-Altman Analysis (见 evaluation/BlandAltmanPy.py)
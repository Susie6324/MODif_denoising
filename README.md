# MODif: 使用扩散模型的多目标旅行商问题求解器

一个基于 PyTorch 的多目标旅行商问题（MO-TSP）求解器实现，使用扩散模型和图神经网络。该支持 2 目标和 3 目标 TSP 变体，具有多种解码策略。

## 功能特性

- **多目标支持**：解决具有 2 个或 3 个目标的 TSP 问题
- **扩散模型架构**：使用类别扩散生成路径边
- **图神经网络**：实现了带有 FiLM（特征线性调制）的 GNN 编码器，用于条件生成
- **多种解码策略**：
  - 直接解码用于 Pareto 前沿探索
  - 带自适应采样的多解码
  - 基于树的解码，用于高效生成 Pareto 前沿
- **局部搜索优化**：2-opt 算法用于路径优化
- **分布式训练**：PyTorch Lightning 与 DDP 支持
- **实验跟踪**：Weights & Biases 集成

## 项目结构

```
MODif/
├── solver/
│   ├── models/              # GNN 架构和模型组件
│   │   ├── mo_gnn_pp_film.py    # FiLM 调制的 GNN 编码器
│   │   ├── mo_gnn_encoder.py    # 基本 GNN 编码器
│   │   └── ...
│   ├── utils/               # 工具函数
│   │   ├── diffusion_schedulers.py  # 扩散调度
│   │   ├── tsp_utils.py          # TSP 评估和 2-opt
│   │   └── cython_merge/         # Cython 优化的合并操作
│   ├── co_datasets/          # 数据加载器
│   │   ├── pp_motsp_graph_dataset.py
│   │   └── pw_motsp_graph_dataset.py
│   ├── mo_train_pp.py       # PP（点到点）变体的训练脚本
│   ├── mo_train_pw.py       # PW（点到权重）变体的训练脚本
│   ├── pp_mometa_model.py   # PP 变体的元模型
│   └── pp_motsp_model.py    # PP 变体的 MO-TSP 模型
├── storage/                 # 模型检查点和日志
├── three/                   # 3 目标 TSP 变体
└── data/                    # 训练和测试数据集
```

## 安装

### 前置要求

- Python 3.7+
- CUDA 11.3+（用于 GPU 支持）

### 依赖项

```bash
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0+cu113 -f https://download.pytorch.org/whl/torch_stable.html
pip install pytorch-lightning==1.7.7
pip install torch-geometric==2.3.1
pip install numpy scipy networkx
pip install wandb tensorboard
pip install tsplib95
pip install cython==0.29.23
```

### 构建 Cython 扩展

```bash
cd solver/utils/cython_merge
python setup.py build_ext --inplace
cd ../../..
```

## 使用方法

### 训练

训练 2 目标 TSP 模型：

```bash
python3 solver/mo_train_pp.py \
    --task motsp \
    --wandb_logger_name 2_train_film \
    --do_train \
    --hidden_dim 128 \
    --learning_rate 0.0002 \
    --weight_decay 0.0001 \
    --lr_scheduler cosine-decay \
    --storage_path storage \
    --training_split data/2p/train_100_128000.txt \
    --validation_split data/2p/pic_100.txt \
    --test_split data/2p/pic_100.txt \
    --batch_size 16 \
    --num_epochs 50 \
    --validation_examples 1 \
    --inference_schedule cosine \
    --inference_diffusion_steps 50
```

### 推理/测试

使用多种解码策略运行推理：

```bash
python3 solver/mo_train_pp.py \
    --task motsp \
    --wandb_logger_name 2_test_film \
    --do_test \
    --hidden_dim 128 \
    --storage_path storage \
    --training_split data/2p/train_100_128000.txt \
    --test_split data/2p/pic_100.txt \
    --batch_size 2 \
    --inference_schedule cosine \
    --inference_diffusion_steps 50 \
    --mu_num 51 \
    --multi_decode 2 \
    --tree_decode True \
    --expand True \
    --ckpt_path storage/models/2_train_film/last.ckpt
```

### 3 目标 TSP

对于 3 目标 TSP，使用 `three/` 目录：

```bash
python3 three/solver/mo_train_p3.py \
    --task motsp \
    --wandb_logger_name 3_train \
    --do_train \
    --learning_rate 0.0002 \
    --storage_path three/storage \
    --training_split data/3p/train_100_25600.txt \
    --validation_split data/3p/pic_100.txt \
    --test_split data/3p/pic_500_32.txt \
    --batch_size 32 \
    --num_epochs 50
```

## 主要参数

### 训练参数
- `--task`：任务类型（例如：`motsp`）
- `--storage_path`：存储模型和日志的路径
- `--training_split`：训练数据路径
- `--batch_size`：训练批大小（默认：64）
- `--num_epochs`：训练轮数（默认：50）
- `--learning_rate`：学习率（默认：1e-4）
- `--hidden_dim`：GNN 的隐藏维度（默认：256）
- `--n_layers`：GNN 层数（默认：12）

### 扩散参数
- `--diffusion_type`：扩散类型（`categorical` 或 `gaussian`）
- `--diffusion_steps`：扩散步数（默认：1000）
- `--inference_diffusion_steps`：推理步数（默认：1000）
- `--inference_schedule`：推理调度（`linear`、`cosine`）

### 推理参数
- `--do_train`：启用训练模式
- `--do_test`：启用测试模式
- `--mu_num`：折中参数值数量（默认：15）
- `--multi_decode`：启用多解码策略
- `--tree_decode`：启用基于树的解码
- `--expand`：启用密集 Pareto 前沿的扩展模式
- `--two_opt_iterations`：2-opt 迭代次数（默认：1000）

## 模型架构

该模型使用基于扩散的方法，包含以下组件：

1. **GNN 编码器**：带有 FiLM 调制的图神经网络，用于整合折中参数
2. **扩散过程**：类别扩散，逐步去噪边概率
3. **路径构建**：贪心解码后接 2-opt 局部搜索
4. **多目标处理**：使用由参数 μ 控制的加权标量化方法

### FiLM 调制

模型使用特征线性调制（FiLM）来根据折中参数 μ 条件化 GNN：

```
γ, β = FiLM(μ)
h' = γ ⊙ h + β
```

这使模型能够为不同的目标权重生成优化的路径。

## 输出格式

模型生成以下格式的路径：

```
μ1
[路径中的城市顺序]
μ2
[路径中的城市顺序]
...
```

其中 μ 是平衡两个目标的折中参数（0-1）。

## 性能

模型在多目标 TSP 基准测试中取得了有竞争力的结果：
- 支持最多 500 个城市的问题
- 高效的 Pareto 前沿近似
- 使用 DDIM 采样的快速推理

## 引用

如果在您的研究中使用此代码，请引用：

```bibtex
@article{modif2024,
  title={MODif: Multi-Objective TSP Solver using Diffusion Models},
  author={[您的姓名]},
  journal={[期刊/会议]},
  year={2024}
}
```

## 许可证

[您的许可证]

## 致谢

- PyTorch Lightning 框架
- Torch Geometric 用于 GNN 操作
- Weights & Biases 用于实验跟踪
- 扩散模型社区的基础研究

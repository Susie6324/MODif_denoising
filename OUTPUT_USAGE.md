# MODif 输出功能使用说明

## 概述

MODif 项目已更新，现在支持通过命令行参数配置输出路径，并自动创建格式化的输出文件夹。

## 新增功能

1. **输出路径配置**：通过 `--output_path` 参数指定输出目录
2. **自动目录创建**：自动创建 "问题规模_HD" 格式的文件夹
3. **分离的输出结构**：不同解码模式的输出分别保存
4. **PyTorch Lightning 集成**：通过回调系统处理输出数据

## 使用方法

### 基本用法

```bash
# 使用默认输出路径（/home/ytanaz/MODif/output）
python3 solver/mo_train_pp.py --task motsp --storage_path storage --do_test

# 指定自定义输出路径
python3 solver/mo_train_pp.py --task motsp --storage_path storage --output_path /my/output/path --do_test
```

### 输出目录结构

输出目录将按以下结构组织：

```
output/
├── 100_HD256/
│   ├── 1/                    # Direct decoding mode
│   │   ├── tours_0.txt
│   │   ├── tours_1.txt
│   │   └── 2_tours_0.txt    # 2-opt refined
│   ├── ls_1/                # 2-opt results for direct mode
│   ├── t/                   # Tree decoding mode
│   ├── ls_t/                # 2-opt results for tree mode
│   ├── B2/                  # B2 decoding mode
│   ├── B2_ls/               # 2-opt results for B2 mode
│   ├── multi_2/             # Multi-decode mode k=2
│   ├── ls_2/                # 2-opt results for multi-decode k=2
│   ├── tree2/               # Tree2 decoding mode
│   └── ls_t2/               # 2-opt results for tree2 mode
├── 200_HD128/               # Problem size 200 with default hidden dim
│   └── ...                  # Same structure as above
└── 50/                     # Problem size 50 with no HD suffix
    └── ...                  # Same structure as above
```

### 文件命名规则

- 基础 tours 文件：`tours_{batch_idx}.txt`
- 2-opt 优化文件：`2_tours_{batch_idx}.txt`
- Multi-decode 文件：`multi_{k}_{batch_idx}.txt`
- Tree2 文件：`tree2_{batch_idx}.txt`

### 文件格式

每个 tours 文件包含：
- μ 值（trade-off parameter）
- 对应的路径（城市顺序，空格分隔）

示例：
```
0.0
1 2 3 4 5 6 7 8 9 10
0.2
10 9 8 7 6 5 4 3 2 1
0.4
1 3 5 7 9 2 4 6 8 10
...
```

## 主要参数

### 输出相关参数

- `--output_path`: 输出目录路径（默认：/home/ytanaz/MODif/output）
- `--do_test`: 启用测试模式以生成输出
- `--batch_size`: 批大小（影响文件数量）
- `--mu_num`: μ 值数量
- `--direct_d`: 启用直接解码模式
- `--multi_decode`: 多解码模式的数量
- `--tree_decode`: 启用树解码模式

### 训练参数（影响输出）

- `--hidden_dim`: 隐藏维度（影响文件夹名称中的 HD 后缀）
- `--problem_size`: 问题规模（影响文件夹名称）

## 实现细节

### 代码修改

1. **mo_train_pp.py**:
   - 添加了 `--output_path` 参数
   - 创建了 `TestOutputCallback` 类处理输出
   - 添加了输出目录创建和文件保存逻辑

2. **pp_motsp_model.py**:
   - 移除了直接输出相关的函数
   - 修改了所有解码函数，返回输出数据而非直接保存
   - 添加了 `collect_output_data` 函数收集输出信息

### 输出处理流程

1. 测试时，模型收集所有输出数据
2. 使用回调系统在批次结束时处理数据
3. 自动创建所需的目录结构
4. 将结果保存到相应的文件

## 注意事项

1. **权限要求**：确保输出目录有写入权限
2. **磁盘空间**：大规模问题可能产生大量输出文件
3. **并行处理**：分布式训练时确保输出目录可被所有节点访问
4. **文件覆盖**：不同批次的输出文件不会相互覆盖

## 故障排除

### 常见问题

1. **目录创建失败**
   - 检查输出路径的写入权限
   - 确保父目录存在

2. **文件为空**
   - 检查模型是否正确运行
   - 验证批处理参数

3. **输出格式不正确**
   - 检查 μ 值生成逻辑
   - 验证路径编码格式

### 调试方法

1. 使用较小的 `--batch_size` 进行测试
2. 检查控制台输出的调试信息
3. 验证输出目录结构是否按预期创建

## 示例命令

```bash
# 测试 100 个城市的问题，输出到自定义路径
python3 solver/mo_train_pp.py \
    --task motsp \
    --storage_path storage \
    --output_path ./my_tsp_output \
    --do_test \
    --batch_size 1 \
    --mu_num 5 \
    --hidden_dim 128 \
    --ckpt_path storage/models/my_model/last.ckpt

# 启用多种解码模式
python3 solver/mo_train_pp.py \
    --task motsp \
    --storage_path storage \
    --output_path ./multi_output \
    --do_test \
    --batch_size 2 \
    --mu_num 10 \
    --direct_d 1 \
    --multi_decode 3 \
    --tree_decode True \
    --ckpt_path storage/models/my_model/last.ckpt
```
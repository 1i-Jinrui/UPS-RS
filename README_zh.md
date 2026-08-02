# UPS-RS：代码与数据

本仓库包含两阶段 UPS-RS 拉曼预处理框架的核心复现代码与数据包：

1. **DMBR**：去除光纤引入的背景和荧光背景，同时尽量保留拉曼峰与随机仪器噪声。
2. **DDT**：接收 DMBR 的输出及其离散余弦变换（DCT）结果，进一步抑制残余随机噪声。

## 仓库结构

```text
dmbr/                         DMBR 模型结构与训练入口
ddt/                          DDT 模型结构与训练入口
pipeline/infer.py             级联 DMBR -> DDT 推理脚本
data_generation/              噪声准备与配对数据生成
data/noise/                   仪器噪声实测数据
checkpoints/dmbr/             DMBR 权重目录
data/generated/README.md      共享 MAT 文件结构说明
checkpoints/ddt/              DDT 权重目录
```

## 安装

原始开发环境使用的是 Python 3.11.9。安装固定版本依赖可执行：

```bash
pip install -r requirements.txt
```

PyTorch 需要根据本机 GPU 选择合适的 CUDA 版本进行安装。

## 仪器噪声数据

`data/noise/` 中包含原始 MAT 文件及其对应的 `*_processed.mat` 处理结果。处理后的文件包含：

- `Rawdata`：实测光纤背景与探测器噪声之和；
- `Noise`：提取出的随机噪声分量；
- `wave_number`：拉曼位移坐标轴。

如果要从原始测量数据重新生成处理后的噪声文件，可执行：

```bash
python -m data_generation.prepare_noise
```


## 生成 DMBR 与 DDT 的配对数据集

执行：

```bash
python -m data_generation.generate_paired_dataset
```

对于每条实测噪声光谱，脚本会模拟一条干净拉曼光谱 `S` 和一条荧光背景 `F`，并按照如下方式构造配对样本：

```text
DMBR 输入         = 实测原始噪声 + S + F
DMBR 目标         = 提取出的随机噪声 + S
DDT 光谱域输入      = DMBR 目标
DDT 的 DCT 输入   = DCT(DMBR 目标)
DDT 干净目标      = S
DDT 的 DCT 目标   = DCT(提取出的随机噪声)
```

两个模型共用同一组随机样本索引，按 8:1:1 划分训练集、验证集和测试集。默认随机种子为 42。生成器会写出三个共享文件：

`data/generated/train_data.mat`、`val_data.mat` 和 `test_data.mat`。
两个训练入口都读取这三份文件，但会选择不同的 MAT 键。生成出的 MAT 文件被 Git 忽略；其跟踪的结构说明可见 `data/generated/README.md`。

## 训练 DMBR

```bash
python -m dmbr.train
```



## 训练 DDT

```bash
python -m ddt.train
```



## 级联推理

当两个训练好的检查点都放置在默认目录后，可执行：

```bash
python -m pipeline.infer --input-mat path/to/input.mat
```

默认要求输入 MAT 文件中包含二维 `Rawdata` 数组，形状为 `(samples, spectral_points)`，并提供对应的 `wave_number` 数组。
如果 MAT 变量名不同，可通过 `--input-key` 与 `--wave-number-key` 指定。

输出 MAT 文件中包含原始光谱、归一化输入、DMBR 中间输出、最终 DDT 预测结果以及拉曼位移坐标轴。

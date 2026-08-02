# 生成数据集的文件结构说明

该目录是 `python -m data_generation.generate_paired_dataset` 的默认输出位置。

生成器会写出三个 MAT 文件：

```text
train_data.mat
val_data.mat
test_data.mat
```

DMBR 和 DDT 共用这些文件，但会读取其中不同的键。

## 键说明

| 键名 | 形状 | 类型 | 说明 |
| --- | --- | --- | --- |
| `dmbr_input` | `(N, L)` | `float32` | 按单条光谱归一化后的 DMBR 输入：实测原始噪声 + 模拟干净拉曼光谱 + 模拟荧光背景。 |
| `background_removed_spectrum` | `(N, L)` | `float32` | 按单条光谱归一化后的 DMBR 目标；该数组也会作为 DDT 在光谱域的输入。 |
| `ddt_input_dct` | `(N, L)` | `float32` | `background_removed_spectrum` 的正交 DCT 结果。 |
| `ddt_noise_dct_target` | `(N, L)` | `float32` | 归一化随机噪声目标的正交 DCT 结果。 |
| `ddt_clean_target` | `(N, L)` | `float32` | 按单条光谱归一化后的模拟干净拉曼光谱，作为 DDT 的干净目标。 |
| `rawdata` | `(N, L)` | `float32` | 加入模拟信号之前裁剪后的实测仪器原始数据。 |
| `random_noise` | `(N, L)` | `float32` | 从实测数据中提取出的裁剪后随机噪声分量。 |
| `clean_spectrum` | `(N, L)` | `float32` | 归一化之前的模拟干净拉曼光谱。 |
| `wave_number` | `(1, L)` | numeric | 所有样本共享的拉曼位移坐标轴。 |
| `freq` | `(L, 1)` | numeric | 归一化后的 DCT 频率坐标轴。 |

其中，`N` 表示当前划分中的样本数，`L` 表示光谱长度。



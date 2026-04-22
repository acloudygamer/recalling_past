# ACEA Water Prediction - 协作文档

## 项目概述

**目标**: 使用深度学习预测意大利ACEA水务系统的多变量时间序列（地下水位、水库容量等）

**数据集**: 9个CSV文件（Aquifer、Lake、River、Water Spring）

---

## 数据处理模块 (src/data/)

### 设计原则
配置驱动：一个函数处理所有数据集，通过配置定义差异

### 模块结构
```
src/data/
├── configs.py      # 数据集配置（字段映射、清洗规则）
├── loader.py       # 统一加载入口 load_dataset(name)
├── cleaning.py     # 数据清洗（缺失值、零值处理）
├── feature.py      # 特征工程（季节性、变换）
└── dataset.py      # PyTorch Dataset 和序列生成
```

### 数据清洗 (cleaning.py)

**零值处理**：
- 地下水位为0在物理上不可能，表示传感器缺失数据
- 例：Depth_to_Groundwater_LT2 等于0时应视为NaN

**缺失值填补**：
- 主要方法：线性插值 + 前后填充
- 备选方法：RandomForest回归填补（利用特征相关性）

**删除列规则**：
- 低相关性降雨站（如 Rainfall_Gallicano）
- 高相关性温度站（保留Lucca一个）
- 大量缺失的列

### 特征工程 (feature.py)

**季节性编码**：
| 月份 | 季节 |
|------|------|
| 3,4,5 | 1 (春季) |
| 6,7,8 | 2 (夏季) |
| 9,10,11 | 3 (秋季) |
| 12,1,2 | 4 (冬季) |

**Volume变换**：
- 公式：`arcsinh(x/2) / log(10)`
- 原因：Volume值可能为负（抽水期），此变换可处理负值同时压缩大值

---

## 预测任务设计

### 正确范式
```
输入: [x_{t-seq_length+1}, ..., x_t]   # 历史窗口所有特征
输出: [x_{t+1}, ..., x_{t+forecast_horizon}]  # 未来H步目标值
```

### 关键约束
- 推理时不能使用任何未知信息
- 训练和推理的输入形式必须一致
- 不能使用teacher forcing（未来特征泄露）

### 预测窗口选择
| 任务类型 | 历史窗口 | 预测窗口 | 适用场景 |
|---------|---------|---------|---------|
| 短期 | 7-14天 | 1-3天 | 日常预报 |
| 周预测 | 14-30天 | 7天 | 周级别规划 |
| 月预报 | 30-60天 | 14-30天 | 趋势分析 |

---

## 当前架构

### 目录结构
```
aceawater_predict/
├── acea-water-prediction/     # 数据集
├── src/data/                  # 数据处理模块（新增）
├── Aquifer_Auser.ipynb        # 主训练脚本
└── best_model.pth             # 保存的模型
```

### 模型架构
- TimeSeriesTransformer: 编码器-解码器结构
- LSTM系列: MultiStepLSTM, MultiHeadLSTM, SlidingWindowLSTM

### 训练配置
- seq_length: 30 (历史)
- forecast_horizon: 30 (预测) - **注意：需根据任务调整**
- batch_size: 64

---

## 已识别问题

1. **预测任务设计缺陷**：原代码训练时使用teacher forcing，使用真实未来特征，但推理时无法获取
2. **30天预测窗口过长**：建议根据任务选择合适的窗口
3. **代码组织**：notebook过长，建议迁移到模块化结构

---

## 下一步

1. 验证数据处理模块对所有9个数据集的有效性
2. 确定具体预测任务（短期/周预测/月预报）
3. 模型训练和评估流程迁移到src/training/

---

## 参考

数据处理逻辑来源：
- AQauser.ipynb: Auser数据集完整处理流程
- AQdoganella.ipynb: Doganella数据集处理
- Aquifer_Auser.ipynb: 深度学习模型训练

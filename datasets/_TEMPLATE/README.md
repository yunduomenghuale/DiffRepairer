# 数据集模板使用说明

将本目录复制并重命名为你的数据集名（例如 `GSE12345`）。

## 原始数据放置
- 建议存放于：`raw/`
  - `clean_expression.csv`：高质量表达矩阵（样本 x 基因），第一行是列名（基因ID），第一列可为样本ID或留空
  - `degraded_expression.csv`（可选）：低质量表达矩阵；若不提供，将由脚本基于3'偏倚+dropout+噪声进行模拟

## 脚本
- `data_processing.py`：读取原始矩阵，标准化、对齐基因，生成成对训练数据`processed/train.npz|val.npz|test.npz`
- `train.py`：训练DDPM去噪扩散模型（向量空间MLP epsilon网络）
- `evaluate.py`：使用测试集评估修复效果（MSE/MAE/Pearson/Spearman/R2）
- `compare.py`：与基线Identity、Ridge回归进行对比，输出`reports/baselines.json`

## 运行示例
```
python data_processing.py --dataset_dir . --config ../../configs/config.yaml
python train.py --dataset_dir . --config ../../configs/config.yaml
python evaluate.py --dataset_dir . --config ../../configs/config.yaml
python compare.py --dataset_dir . --config ../../configs/config.yaml
``` 
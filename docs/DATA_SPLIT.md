# 数据划分说明

## v1 划分

| 项 | 值 |
| --- | --- |
| 划分目录 | `splits/v1_seed20260612/` |
| 生成脚本 | `scripts/create_data_splits.py` |
| 随机种子 | `20260612` |
| 划分比例 | train 70%、val 15%、test 15% |
| 样本总数 | 300 |
| train/val/test | 210 / 42 / 48 |

## 文件说明

| 文件 | 含义 |
| --- | --- |
| `manifest.csv` | 全量样本清单，含 split、路径、底座、牙期、颌位、是否含 `kp`、`seg` 标签列表 |
| `train.csv` | 训练集样本 |
| `val.csv` | 验证集样本 |
| `test.csv` | 测试集样本 |
| `summary.json` | 划分统计摘要 |

## 分层策略

按以下 6 个叶子分层分别稳定洗牌后切分：

| 分层 | train | val | test |
| --- | ---: | ---: | ---: |
| 无底座 + 恒牙期 + 上颌 | 35 | 7 | 8 |
| 无底座 + 恒牙期 + 下颌 | 35 | 7 | 8 |
| 无底座 + 替牙期 + 上颌 | 35 | 7 | 8 |
| 无底座 + 替牙期 + 下颌 | 35 | 7 | 8 |
| 有底座 + 牙期未知/混合 + 上颌 | 35 | 7 | 8 |
| 有底座 + 牙期未知/混合 + 下颌 | 35 | 7 | 8 |

`kp` 覆盖随无底座恒牙期样本自然分布：

| split | has_kp=true | has_kp=false |
| --- | ---: | ---: |
| train | 70 | 140 |
| val | 14 | 28 |
| test | 16 | 32 |

## 复现方式

在仓库根目录运行：

```powershell
python scripts\create_data_splits.py
```

脚本只读取 `data/raw`，输出到 `splits/v1_seed20260612/`。生成逻辑使用 `SHA256(seed:sample_key)` 做稳定排序，不依赖平台随机数状态。

## 注意事项

- `sample_key` 是相对 `data/raw` 的无后缀路径；同一 `sample_key` 不会跨集合出现。
- 有底座样本无法逐样本区分恒牙期/替牙期，统一记录为 `mixed_or_unknown`。
- 训练代码应以 `manifest.csv` 或具体 split CSV 为入口，不直接扫描原始目录临时划分。

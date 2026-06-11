# Handoff

## 当前状态

- 当前仓库：`C:\Users\ADMIN\Documents\牙齿Segmentation`
- 当前目标：按 `docs/TECH_ROADMAP.md` 的 Route A 路线，从 M0（环境前置修复）起实现首版 baseline。
- 当前主线：v1 聚焦口扫 `.stl + .json` 数据。
- CBCT：仅作为后续 Roadmap，不进入 v1 主线。
- PRD 结构：按本项目从零设计，不参考 CEJ 项目结构。
- 技术路线：已由 Claude 作为技术负责人确定并经用户批准，见 `docs/TECH_ROADMAP.md`（Route A 自建轻量几何特征网络：FaceMLP 打通闭环 → PointNet2Seg 采样面质心点云作为 v1 baseline）。

## 已确认决策

- v1 数据范围：口扫优先。
- PRD 风格：算法落地版。
- 输出标签策略：跟随 JSON 标注，v1 原样复现，不强制 FDI。
- 有底座与无底座：纳入同一任务，但审计和评估分层统计。
- 指标阈值：先 TBD，等待真实数据审计后确定。
- 项目过程文档：需要维护资产台账、数据审计、标签 schema、handoff、实验日志、决策日志。
- 第一轮数据审计：300 个 `.stl/.json` 样本全部配对可用；`seg` 为 face 级主监督；`kp` 仅覆盖 100 个无底座恒牙期样本。
- v1 数据划分：已固化到 `splits/v1_seed20260612/`，train/val/test 为 210/42/48。
- 转换状态：`scripts/convert_seg_to_face_labels.py --mode all --conflict-policy ignore` 已运行，300/300 成功；13 个样本存在重复 face 标注，冲突 face 已写入 `conflict_mask` 并设为 `ignore_index=-100`。
- 数据加载状态：首版加载器 `toothseg/data/face_labels.py` 已建立；`python scripts\smoke_test_data_loader.py` 已通过，300/300 `.npz` 可完整读取，`label_map.json` 可逆校验通过。
- 技术路线状态：2026-06-12 确定 v1 走 Route A，关键架构决策（纯 numpy STL、特征缓存到 `v1_face_feats`、背景作类别 + 未标注→背景 + 冲突→ignore、评估 face 级 + 分层、推迟 MeshSegNet/ToothGroupNetwork、M0 numpy 降版）已写入 `docs/DECISIONS.md` 与 `docs/TECH_ROADMAP.md`。已用真实数据/环境实测验证（STL 解析 6–10ms、PointNet++ 显存峰值 1.38GB、背景占比 78.3%、numpy/torch 桥接需修复）。

## 当前数据状态

数据已完成下载并解压：

```text
D:\BaiduNetdiskDownload\模型分割样本-川大邓老师团队合作.zip
C:\Users\ADMIN\Documents\牙齿Segmentation\data\raw\模型分割样本-川大邓老师团队合作
```

压缩包大小 2,288,410,611 bytes，SHA256 为 `A9B2DDCAE91EDC1AAFE6668E9D8424081F429AF5F7CD9AB0CC27662C86D31CF9`。

第一轮审计摘要：

- `.stl`：300 个，全部为 binary STL。
- `.json`：300 个，全部可解析。
- 配对：300/300，未发现缺失 `.stl` 或 `.json`。
- 分层：无底座恒牙上/下颌各 50，无底座替牙上/下颌各 50，有底座上/下颌各 50。
- 标注：`seg` 出现在 300/300 样本，为 0-based STL face index；`kp` 出现在 100/300 样本。
- 划分：每个 50 样本叶子分层均按 train 35、val 7、test 8 固化。

## 已创建文档

- `docs/PRD.md`
- `docs/ASSET_REGISTER.md`
- `docs/DATA_AUDIT.md`
- `docs/LABEL_SCHEMA.md`
- `docs/HANDOFF.md`
- `docs/NEXT_STEPS.md`
- `docs/EXPERIMENT_LOG.md`
- `docs/DECISIONS.md`
- `docs/OPEN_SOURCE_MODEL_RESEARCH.md`
- `docs/TECH_ROADMAP.md`
- `docs/REPORTING_SPEC.md`

## 已创建代码

- `scripts/create_data_splits.py`
- `scripts/convert_seg_to_face_labels.py`
- `scripts/smoke_test_data_loader.py`
- `toothseg/data/face_labels.py`

## 下一步

技术路线见 `docs/TECH_ROADMAP.md`，当前下一步任务以 `docs/NEXT_STEPS.md` 为准（按里程碑 M0→M6 顺序）。建议优先：

1. M0：环境前置修复（`pip install 'numpy<2'`，修复 `torch.from_numpy` 桥接）。
2. M1：几何读取与 per-face 特征冒烟。
3. M2：特征缓存构建 + 几何质检。

## 最新 smoke test 结果

2026-06-12 运行 `python scripts\smoke_test_data_loader.py`：

| split | 样本数 | face 数 | 标注 face 数 | ignore/conflict face 数 |
| --- | ---: | ---: | ---: | ---: |
| train | 210 | 61,511,858 | 13,331,137 | 9,143 |
| val | 42 | 12,323,903 | 2,505,290 | 2 |
| test | 48 | 14,818,952 | 3,132,949 | 2,866 |

`label_count=54`，`background_or_unlabeled=0`，`ignore_index=-100`。`face_labels`、`face_mask`、`conflict_mask` shape/dtype 均校验通过。

## 注意事项

- `seg` 可作为 v1 主监督字段，但标签映射表应由转换脚本生成并固化，不要在训练代码中散落硬编码。
- 不要把 CEJ 曲线预测、热力图、伪 GT 等概念混入口扫分割 PRD。
- 文件名或目录中的 `l/lower/下颌` 表示下颌，`u/uper/upper/上颌` 表示上颌。
- 上下颌样本不完全来自同一个患者，不应假定成对关系。
- `docs/NEXT_STEPS.md` 只保留当前阶段任务；任务验收通过后用新的下一步替换。
- 有底座样本 README 未逐样本区分替牙期/恒牙期，划分和评估中保留为“牙期未知/混合”。
- `19/29/39` 等特殊原始标签暂不强制改写为标准 FDI。
- 训练代码应读取 `splits/v1_seed20260612/manifest.csv` 或具体 split CSV，不要运行时重新随机划分。
- 当前训练缓存采用 `ignore` 冲突策略；严格模式仍可用于审计，不要改成静默覆盖冲突标签。

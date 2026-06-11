# 实验记录

## 使用方式

每次训练、评估、数据处理实验后追加记录。失败实验也需要记录，尤其是失败原因和后续处理建议。

## 模板

```markdown
## YYYY-MM-DD 实验名称

- 目的：
- 数据版本：
- 数据划分：
- 代码版本：
- 配置文件：
- 模型：
- 输入：
- 输出：
- 指标：
- 结论：
- 问题：
- 下一步：
```

## 记录

## 2026-06-12 第一轮数据审计

- 目的：确认下载数据集是否可用于 v1 口扫牙齿分割，并生成数据资产、审计和标签 schema 基线。
- 数据版本：`D:\BaiduNetdiskDownload\模型分割样本-川大邓老师团队合作.zip`，SHA256 `A9B2DDCAE91EDC1AAFE6668E9D8424081F429AF5F7CD9AB0CC27662C86D31CF9`。
- 数据划分：尚未划分。
- 代码版本：当前文档仓库，未新增训练代码。
- 配置文件：无。
- 模型：无。
- 输入：300 个 `.stl`、300 个 `.json`。
- 输出：更新 `docs/ASSET_REGISTER.md`、`docs/DATA_AUDIT.md`、`docs/LABEL_SCHEMA.md`、`docs/PRD.md`、`docs/HANDOFF.md`、`docs/NEXT_STEPS.md`、`docs/DECISIONS.md`。
- 指标：300/300 样本成功配对；300/300 JSON 可解析；300/300 STL 可读取；0 个空 `seg`；0 个 `seg` 索引越界。
- 结论：v1 主监督为 `seg` face 级分割；`kp` 覆盖 100/300，不作为必需监督；标签保留原始字符串，不强制 FDI。
- 问题：有底座样本牙期无法逐样本区分；`19/29/39` 特殊标签语义待确认；mesh 非流形/重复面待几何库级检查。
- 下一步：制定 train/val/test 划分，设计 `seg` 到训练标签数组的转换规范。

## 2026-06-12 v1 数据划分生成

- 目的：生成可复现的 train/val/test 样本划分。
- 数据版本：同第一轮数据审计。
- 数据划分：`splits/v1_seed20260612/`；train/val/test = 210/42/48。
- 代码版本：`scripts/create_data_splits.py`。
- 配置文件：脚本内固定 seed `20260612`，比例 70%/15%/15%。
- 模型：无。
- 输入：300 个已配对样本。
- 输出：`manifest.csv`、`train.csv`、`val.csv`、`test.csv`、`summary.json`。
- 指标：6 个叶子分层各按 35/7/8 切分；无重复 sample_key；无 unknown base/phase/jaw。
- 结论：v1 固定划分可用于后续转换、训练和评估。
- 问题：有底座样本仍只能标为 `mixed_or_unknown` 牙期。
- 下一步：设计并实现 `seg` 到 face 标签数组的转换。

## 2026-06-12 `seg` 转 face 标签数组 smoke test

- 目的：验证 JSON `seg` 可按规范转换为 STL face 级标签数组。
- 数据版本：同第一轮数据审计。
- 数据划分：`splits/v1_seed20260612/`，从 train/val/test 各取 1 个样本。
- 代码版本：`scripts/convert_seg_to_face_labels.py`。
- 配置文件：`docs/CONVERSION_SPEC.md`。
- 模型：无。
- 输入：3 个 `.stl/.json` 样本。
- 输出：`data/processed/v1_face_labels/label_map.json`、`manifest_smoke.csv`、`errors_smoke.csv`、3 个 `.npz`。
- 指标：selected 3，converted 3，errors 0。
- 结论：smoke 样本可成功生成 `face_labels` int32 数组和 `face_mask` bool 数组。
- 问题：尚未执行全量 300 样本转换；未标注 face 在训练中采用 background 还是 ignore 仍需 baseline 前确定。
- 下一步：执行全量转换，并建立数据加载 smoke test。

## 2026-06-12 `seg` 转 face 标签数组全量转换

- 目的：将 300 个样本全部转换为 face 级训练缓存，并暴露标注一致性问题。
- 数据版本：同第一轮数据审计。
- 数据划分：`splits/v1_seed20260612/`。
- 代码版本：`scripts/convert_seg_to_face_labels.py --mode all --conflict-policy ignore`。
- 配置文件：`docs/CONVERSION_SPEC.md`。
- 模型：无。
- 输入：300 个 `.stl/.json` 样本。
- 输出：`data/processed/v1_face_labels/label_map.json`、`manifest.csv`、`errors.csv`、300 个 `.npz`。
- 指标：selected 300，converted 300，errors 0；train/val/test = 210/42/48；13 个样本存在重复 face 标注，合计 12,011 个 face 写入 `conflict_mask`。
- 结论：全量 face 标签缓存已生成；重复 face 不静默覆盖，统一设为 `ignore_index=-100`。
- 问题：`00011_l` 和 `00067_u` 重复 face 数较高，仍建议后续人工复核。
- 下一步：建立首版数据加载器和数据加载 smoke test。

## 2026-06-12 首版数据加载器 smoke test

- 目的：建立可复用的 face-label 数据加载器，并验证 train/val/test 的 `.npz` 缓存可被完整读取。
- 数据版本：同第一轮数据审计。
- 数据划分：`splits/v1_seed20260612/`；train/val/test = 210/42/48。
- 代码版本：`toothseg/data/face_labels.py`、`scripts/smoke_test_data_loader.py`。
- 配置文件：无。
- 模型：无。
- 输入：`data/processed/v1_face_labels/manifest.csv`、`label_map.json`、train/val/test 下 300 个 `.npz`。
- 输出：smoke test 通过，命令为 `python scripts\smoke_test_data_loader.py`。
- 指标：`label_count=54`，`background_or_unlabeled=0`，`ignore_index=-100`；300/300 样本完成读取；`face_labels`、`face_mask`、`conflict_mask` shape/dtype 校验通过；`label_map.json` train ID 与原始标签互转校验通过。
- split 统计：
  - train：210 样本，61,511,858 faces，13,331,137 标注 faces，9,143 ignore/conflict faces。
  - val：42 样本，12,323,903 faces，2,505,290 标注 faces，2 ignore/conflict faces。
  - test：48 样本，14,818,952 faces，3,132,949 标注 faces，2,866 ignore/conflict faces。
- 结论：首版数据加载器可作为 baseline 训练前的数据入口；当前 ignore face 均来自 `conflict_mask`。
- 问题：尚未建立 batch、采样、几何特征读取和训练时 background/ignore 策略。
- 下一步：建立首版训练配置，并选择 baseline 模型或数据表示方案。

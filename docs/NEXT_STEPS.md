# 下一步任务

## 维护规则

- 本文件只维护当前阶段的下一步任务，不做长期历史归档。
- 每个任务应包含目标、验收标准和状态。
- 当某个任务验收通过后，将该任务从当前列表中移除，并替换为新的下一步任务。
- 重要结论、已完成事项和历史原因应同步沉淀到对应文档：
  - 关键决策写入 `docs/DECISIONS.md`
  - 阶段交接写入 `docs/HANDOFF.md`
  - 数据事实写入 `docs/ASSET_REGISTER.md` 或 `docs/DATA_AUDIT.md`
  - 标注字段写入 `docs/LABEL_SCHEMA.md`
  - 实验结果写入 `docs/EXPERIMENT_LOG.md`

## 当前任务

技术路线与框架已由 `docs/TECH_ROADMAP.md` 确定（Route A 自建轻量几何特征网络）。下一步按里程碑 M0→M6 顺序推进，每过一关回写本文件与 `docs/EXPERIMENT_LOG.md`，并按 `docs/REPORTING_SPEC.md` 向 Claude 汇报以请求放行。架构决策不得擅改，详见 `docs/TECH_ROADMAP.md` 与 `docs/DECISIONS.md`。

### M0. 环境前置修复（阻断项）

- 状态：待开始
- 目标：修复 numpy/torch 桥接，使训练管线可做 numpy→torch 张量转换。
- 验收标准：
  - `pip install 'numpy<2'`（torch 2.3.1 编译于 numpy1.x）。
  - `python -c "import numpy,torch; torch.from_numpy(numpy.zeros(3,dtype='float32')); print('bridge OK')"` 通过。
  - 现有 `.npz` 缓存在 numpy1.x 下仍可读（`python scripts/smoke_test_data_loader.py` 仍 300/300 通过）。
  - 冻结 `requirements.txt` 记录版本。

### M1. 几何读取与 per-face 特征冒烟

- 状态：待开始
- 目标：建立纯 numpy STL 解析与 per-face 几何特征，验证与 label 缓存对齐。
- 验收标准：
  - 新增 `toothseg/geometry/stl_io.py`、`face_features.py`、`scripts/smoke_test_geometry.py`。
  - ≥3 样本解析成功，`face_count` 对齐 label npz 与 STL 头。
  - 特征为有限值，打印每样本耗时。

### M2. 特征缓存构建 + 几何质检

- 状态：待开始
- 目标：全量预计算 per-face 特征缓存，并完成 mesh 一致性校验。
- 验收标准：
  - 新增 `toothseg/geometry/adjacency.py`、`scripts/build_face_features.py`。
  - `--mode all` 写出 300 个特征 npz + manifest，300/300 成功，磁盘约 2GB，`feat_names` 记录。
  - 产出 `geometry_audit.csv`（NaN/Inf、零面积退化面、非流形边、face_count 对齐），新发现回写 `docs/DATA_AUDIT.md`。

### M3. 数据集 + 单批前向冒烟

- 状态：待开始
- 目标：打通"合并 label+feature → 采样 → 模型前向"，验证显存。
- 验收标准：
  - 新增 `toothseg/data/feature_dataset.py`、`models/face_mlp.py`、`pointnet2_seg.py`、`pointnet2_ops.py`、`scripts/smoke_test_forward.py`。
  - B=4, N=16384 过 FaceMLP 与 PointNet2Seg，输出 `[B,N,55]`，打印峰值显存 <8GB，loss 有限。

通过 M0–M3 后，替换为 M4（训练配置 + 损失 + 采样器）、M5（完整训练）、M6（评估）。完整里程碑表见 `docs/TECH_ROADMAP.md`。

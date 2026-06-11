# 技术路线与框架（v1 口扫牙齿分割）

## 状态

2026-06-12 由 Claude 作为技术负责人确定 v1 baseline 的长期技术路线与框架，并经用户批准。本文档是 codex 的执行总纲：架构决策已定，机械实现（冒烟测试、boilerplate、调试与自纠错）由 codex 自主完成。

本路线回应 `docs/OPEN_SOURCE_MODEL_RESEARCH.md` 中的 5 个评审问题；关键决策同步沉淀到 `docs/DECISIONS.md`。

## 实测验证（路线图的地基，已在本机 RTX 4060 Ti 8GB / torch 2.3.1+cu121 跑过）

| 验证项 | 结果 | 决策影响 |
| --- | --- | --- |
| 纯 numpy 解析 binary STL（50B/三角形结构化 dtype） | 6–10 ms/样本（471k 面），per-face 特征 20–57 ms | 不引入 `trimesh`/`open3d`，零新依赖；复用现有 84 字节头解析的面序 |
| 网格质量（4 样本抽检） | 0 非流形边，平均每面 3.0 邻居，边界边少量 | 邻域/曲率特征可靠 |
| 顶点焊接 + 面邻接（纯 numpy） | 0.3–1.0 s/样本 | 邻接类特征必须缓存，不可每 epoch 重算 |
| PointNet++ 显存峰值（N=16384, batch=4, naive cdist 球查询） | SA1 峰值 1.38 GB（总 8.59 GB） | 8GB 足够，架构成立，N/batch 仍有上调空间 |
| 类别不均衡（train 210 样本 6150 万面） | 背景 78.3%、牙类 21.7%，最稀有牙类 0.0023%，背景:中位牙类 ≈ 169:1 | 背景作为类别训练 + 类别加权/focal；train 仅出现 53/54 牙类（1 个乳牙类缺席） |
| numpy/torch 桥接 | `torch.from_numpy()` 报错 `Numpy is not available`（torch2.3.1 编译于 numpy1.x，现装 numpy2.3.4） | 前置阻断项，见 M0 |

## 5 个评审问题的裁决

1. 首版路线 → Route A（自建轻量几何特征网络）。最快闭环、最贴合 face-label 缓存、8GB 无适配风险。Route B/C/D 推迟。
2. 是否生成新几何缓存 → 是，缓存到 `data/processed/v1_face_feats/`（与 label npz 同名 stem）。
3. 标签策略如何进训练：
   - 背景(0) 作为类别训练（占 78%，是真实牙龈/基座/腭部区域）。
   - `face_mask=false`（未标注）面 → 当作背景 class 0 训练（非 ignore）。关闭 `PRD.md` §9 的 TBD。
   - `conflict_mask=true` 面 → 保持 `ignore_index=-100`（语义真歧义，train 仅 9143 面）。
4. 采样映射与评估层级 → 把面片质心当点（1:1，无有损映射）。推理用全覆盖分块（每个面恰好进一块，必得预测）+ 可选多次随机分块平均 logits。评估一律在 face 级、全网格（回投后），不在采样子集报指标。
5. MeshSegNet/ToothGroupNetwork → 推迟，不立刻适配。两者都需格式转换、都假定固定 FDI/挑战赛 schema（与"保留原始标签、不强制 FDI"决策冲突）、都比当前任务重。仅在 M8 作为对照 baseline。

## 总体框架（Route A 主线）

```text
STL (raw)
  └─ 纯numpy解析 → per-face 几何特征 ──缓存──> v1_face_feats/*.npz   ┐
                                                                      ├─ FeatureDataset(按面采样N+增强)
label npz (已有) ──────────────────────────────────────────────────┘        │
                                                                              ▼
                                                          PointNet2Seg (采样质心当点云)
                                                                              │
                                                              ┌───────────────┴───────────────┐
                                                          训练(采样N/mesh)              推理(全覆盖分块→[num_faces])
                                                                                              │
                                                              face级指标(整体+分层) + 可视化导出
```

模型两步走（两个都保留）：

1. FaceMLP（每面独立分类，无空间上下文）：首个冒烟目标 + 永久"理智下界"baseline。先用它把训练/评估闭环打通。
2. PointNet2Seg（采样 N 个面质心当点云，xyz = 归一化质心，channel = 法向 + 几何特征）：真正的 v1 baseline。SA(set abstraction) + FP(feature propagation) + 逐点分割头 → 55 logits。

后续可选（M8）：面邻接图上加 EdgeConv/GCN 头，或对 MeshSegNet/ToothGroupNetwork 最小适配作对照。

## 关键技术决策（实现时遵守）

### 几何与特征

- 纯 numpy 解析 STL，结构化 dtype `normal(3f)+v(3×3f)+attr(u2)`，面序必须与现有 `read_binary_stl_face_count` 一致（label/几何对齐的红线）。
- 法向从顶点重算（叉乘），不信任 STL 头法向；符号统一为远离包围盒中心。
- v1 特征向量（12 维）：归一化质心(3) + 单位法向(3) + log 面积(1) + 边长统计(3) + 曲率代理(2，1 环法向变化)。对齐 MeshSegNet 15 维 cell 特征思路便于后续对照，但用自己的数据。首个冒烟可先用 7 维子集（质心 + 法向 + log 面积，免邻接）。
- 特征缓存到 `data/processed/v1_face_feats/{train,val,test}/<同名stem>.npz`，每文件含：`feat` float16 `[F_faces, D]`、`centroid_norm` float16 `[F,3]`、`norm_params` float32 `[2,3]`（bbox 中心/半径，用于回到世界坐标）、`feat_names` str 数组（自描述 schema）、`face_count` int32。float16 存储，GPU 上转 float32。300 样本 ≈ 2GB。
- 缓存构建器内置几何质检（顺带完成 `NEXT_STEPS.md` #3）：NaN/Inf、零面积退化面、`face_count` 对齐 label npz、非流形边（被 ≠2 面共享的边），输出 `geometry_audit.csv`。

### 标签与损失

- 每面规则：`conflict → -100`；否则按缓存写入（0 = 背景 或 1..54 牙类）。
- 损失：类别加权 CrossEntropy（`ignore_index=-100`）为主，权重用逆频或 effective-number(β=0.999)，对最稀有类做上下限裁剪（如 [0.1, 10×]）避免 0.0023% 类主导。focal(γ=2) 与 soft-Dice 作为配置开关，首跑用加权 CE，调优跑再加。
- 输入级过采样（采样时牙面:背景 ≈ 1:1）与损失加权互补，各自可独立消融。

### 模型与显存

- 采样 N=16384 面/mesh，batch=4（实测 SA1 峰值 1.38GB，含反向仍 <8GB）。OOM 回退：batch=2 → N=8192（均为配置项）。
- AMP（混合精度）开启；AdamW lr 1e-3 wd 1e-4；cosine 衰减 + 1–2 epoch warmup；grad-clip norm 1.0；50–100 epoch（每 epoch 重采样面）；按 val mIoU 早停，best+last ckpt 存 `runs/`（已 gitignore）。
- PointNet++ 算子用纯 PyTorch 实现（FPS、ball-query、3-NN 插值），不引入 `pytorch3d`/`torch_geometric`/CUDA 扩展（本机缺失且 Windows+CUDA12.1 编译风险高）；N≤16384 下纯 torch 足够快。
- 变长面数不进 GPU 训练路径：`__getitem__` 返回定长 N 采样张量 → 标准 collate；变长只在评估/推理逐 mesh 分块时出现。

### 增强（点坐标，法向一致，仅 train）

- 绕咬合轴随机旋转 ±360° + x/y 小幅 ±15° 倾斜（非全 SO(3)，颌有规范轴）；旋转矩阵同时作用于质心和法向（法向旋转后重归一化）。
- 质心小高斯抖动（σ ≈ 0.01）裁剪；坐标已归一化，缩放 0.9–1.1 取小或关。
- 矢状翻转 v1 关闭（左右翻转会交换 11↔21 等双侧牙位，需易错的标签重映射，且 19/29/39 特殊标签复杂）；记为后续带重映射的增强。

### 评估

- face 级、全网格（分块全覆盖推理回投后），绝不在采样子集报指标。
- 指标：per-class IoU/Dice、mIoU/mDice（含背景 与 仅牙 1..54 两套）、整体准确率、平衡准确率、漏检/错检率、55×55 混淆矩阵 dump。HD95/ASSD 推迟。
- 排除规则：`conflict_mask=true`（gt=-100）的面不计入任何指标；背景(0) 计入。
- 分层报告：整体 + 按 `base/phase/jaw/has_kp` 分层（列已在 split CSV，经 `FaceLabelSample.row` 流转），输出 `eval_<run>.csv`/`.json`。

## 模块/文件结构（扩展现有 `toothseg/`，沿用 dataclass + typed 风格）

约定：`from __future__ import annotations`、frozen dataclass 做配置/记录、无隐藏全局、`scripts/` 是 `toothseg/` 库代码的薄 CLI、产出确定性 manifest/CSV。

```text
toothseg/
  data/
    face_labels.py            # 已有 — 标签加载器（不改）
    feature_dataset.py        # 新 — 合并 label+feature npz，采样+增强，产出张量
  geometry/
    stl_io.py                 # 新 — read_binary_stl（结构化dtype），RawMesh dataclass
    face_features.py          # 新 — per_face_geometry、特征装配、jaw 归一化
    adjacency.py              # 新 — weld_vertices、face_adjacency、k-ring、曲率代理
  models/
    face_mlp.py               # 新 — FaceMLP（逐面 baseline / 冒烟目标）
    pointnet2_seg.py          # 新 — PointNet2Seg（SA+FP+分割头）
    pointnet2_ops.py          # 新 — 纯 PyTorch FPS/ball-query/3-NN 插值（无 CUDA 扩展）
  train/
    config.py                 # 新 — frozen dataclass TrainConfig（+from_json/to_json），所有旋钮集中
    losses.py                 # 新 — 加权CE/focal/soft-Dice，类别权重计算
    sampler.py                # 新 — 逐 mesh 牙/背景均衡采样
    loop.py                   # 新 — train/val epoch、AMP、ckpt、指标日志
  eval/
    metrics.py                # 新 — 混淆矩阵、IoU/Dice/acc/漏检错检、分层聚合
  infer/
    chunk_infer.py            # 新 — 全网格分块推理、多次平均 → [num_faces] 预测
    backproject.py            # 新 — cKDTree 最近面回投（非分块模式/兜底，用 scipy 不用 sklearn）
  viz/
    export.py                 # 新 — 逐面着色 mesh（ASCII PLY/彩色STL）+ GT/pred 差异
scripts/
  build_face_features.py      # 新 — STL→特征 npz 缓存（+manifest +errors +geometry_audit），--mode smoke|all
  smoke_test_geometry.py      # 新 — 解析1个STL，断言 face_count 对齐，打印特征统计
  smoke_test_forward.py       # 新 — 一个batch过 FaceMLP/PointNet2Seg，断言形状+峰值显存
  train_baseline.py           # 新 — config 驱动训练 CLI
  eval_baseline.py            # 新 — 载 ckpt，test 分块推理，写 eval CSV/JSON
  export_predictions.py       # 新 — 逐样本彩色 mesh + 预测元信息 JSON
configs/
  baseline_facemlp.json       # 新 — 最小冒烟配置
  baseline_pointnet2.json     # 新 — v1 baseline 配置
```

依赖红线：`pointnet2_ops.py` 纯 PyTorch；`backproject.py` 用 `scipy.spatial.cKDTree`（scipy 已装，sklearn 缺失勿用）；可视化用 ASCII PLY/彩色 STL（不引入 open3d）。

## 分阶段里程碑（按序执行，每过一关回写 NEXT_STEPS/EXPERIMENT_LOG）

| # | 里程碑 | 验收门槛 | 文档映射 |
| --- | --- | --- | --- |
| M0 | 环境前置修复 | `pip install 'numpy<2'`（torch2.3.1 需 numpy1.x）；验证 `torch.from_numpy()` 通过；现有 `.npz` 用 numpy1.x 仍可读（npz 版本可移植）；冻结 `requirements.txt` | DECISIONS 记录 |
| M1 | 几何冒烟（stl_io/face_features/smoke_test_geometry） | ≥3 样本解析 OK，`face_count` 对齐 label npz + STL 头，特征有限值，打印耗时 | NEXT_STEPS #2 子任务 |
| M2 | 特征缓存构建（build_face_features/adjacency） | `--mode all` 写 300 特征 npz + manifest，300/300 OK，磁盘 ≈ 2GB，`feat_names` 记录，`geometry_audit.csv` 产出 | NEXT_STEPS #2/#3 |
| M3 | 数据集 + 单批前向冒烟（feature_dataset/models/smoke_test_forward） | B=4,N=16384 过 FaceMLP 与 PointNet2Seg，输出 `[B,N,55]`，打印峰值显存 <8GB，loss 有限 | NEXT_STEPS #1 训练 smoke test |
| M4 | 配置 + 损失 + 采样器（train/config,losses,sampler） | `configs/baseline_pointnet2.json` 载入 TrainConfig；train 划分算出类别权重；均衡采样器返回牙/背景平衡索引 | 完成 NEXT_STEPS #1 |
| M5 | 完整训练（train/loop,train_baseline） | FaceMLP 先收敛（理智检查），再 PointNet2Seg；逐 epoch val mIoU；best ckpt 存 `runs/`；默认配置不 OOM | NEXT_STEPS #1 → 替换为评估任务 |
| M6 | 评估（eval/metrics,infer/chunk_infer,eval_baseline） | 48 test mesh 分块推理；`eval_*.csv/json` 含 per-class IoU/Dice、mIoU（含背景 & 仅牙）、漏检错检、按 base/phase/jaw/has_kp 分层；conflict 面排除；写 EXPERIMENT_LOG | PRD §6.2 |
| M7 | 可视化（viz/export,export_predictions） | 若干 test 样本彩色 GT/pred/diff mesh + 预测元信息 JSON | PRD §5.5 |
| M8（可选） | 强 baseline 对照 | 加邻接图头，或单开 MeshSegNet/ToothGroupNetwork 最小适配实验作对照 | M6 出数字后才启动 |

硬顺序：M0 → M1 → M2 → M3 → M4 → M5 → M6 → M7。

codex 自主范围：冒烟测试、形状/显存断言、boilerplate、调试与自纠错，均可自主迭代。架构决策（特征集、模型结构、损失策略、采样/回投、标签策略、依赖红线）不得擅改；如实测发现需偏离，记录到 `EXPERIMENT_LOG.md` 并提示。

每个里程碑完成或遇阻塞时，按 `docs/REPORTING_SPEC.md` 的格式向 Claude 汇报，由 Claude 判断放行（PROCEED）/ 修正（REVISE）/ 改架构（REARCHITECT）。架构级改动只能由 Claude 发起。

## 验证方式（端到端）

- M0：`python -c "import numpy,torch; torch.from_numpy(numpy.zeros(3,dtype='float32')); print('bridge OK')"`
- M1：`python scripts/smoke_test_geometry.py`（断言 face_count 对齐 + 特征统计）
- M2：`python scripts/build_face_features.py --mode smoke` 然后 `--mode all`（检查 300/300 + geometry_audit）
- M3：`python scripts/smoke_test_forward.py`（断言 `[B,N,55]` + 峰值显存）
- M5：`python scripts/train_baseline.py --config configs/baseline_pointnet2.json`
- M6：`python scripts/eval_baseline.py --config ... --ckpt runs/.../best.pt`（产出 eval CSV/JSON）
- 复用现有 `python scripts/smoke_test_data_loader.py` 确认标签缓存仍 300/300 可读。

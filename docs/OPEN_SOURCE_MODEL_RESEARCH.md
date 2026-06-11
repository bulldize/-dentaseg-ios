# 牙齿 Segmentation 开源工具与模型调研报告

## 目的

本文用于给 Claude 评审当前 v1 口扫牙齿分割项目可选的开源工具、模型和 baseline 路线。调研重点不是泛泛列举分割模型，而是判断哪些工具能落到当前项目的数据形态：

- 输入数据：口扫 `.stl + .json`。
- 当前训练缓存：`data/processed/v1_face_labels/` 下 face-level `.npz`。
- 标签字段：`face_labels`、`face_mask`、`conflict_mask`。
- 数据划分：`splits/v1_seed20260612/`，train/val/test = 210/42/48。
- 训练硬件：本机 NVIDIA GeForce RTX 4060 Ti 8GB，PyTorch 2.3.1 CUDA 可用。
- 当前未安装：`trimesh`、`open3d`、`monai`、`torch_geometric`、`pytorch3d`。

## 初步结论

1. 首版 baseline 不建议直接使用 SAM、SAM2、MONAI 或 nnU-Net。
2. 当前项目主线是 3D 口扫 surface mesh / STL face-level segmentation，最贴合的是牙科专用 mesh/point-cloud 模型和轻量几何特征 baseline。
3. 最稳妥的下一步是先建立 `trimesh` 或 `Open3D` 几何读取与缓存流程，再做 sampled face/point baseline。
4. MeshSegNet、ToothGroupNetwork、TSegFormer、DilatedToothSegNet 值得作为中期强 baseline 或结构参考。
5. Pointcept、OpenPoints/PointNeXt 可作为通用点云框架候选，但首版适配成本高于轻量自建 baseline。

## 候选工具与模型

| 工具/模型 | 类型 | 与当前数据适配度 | 建议 |
| --- | --- | ---: | --- |
| MeshSegNet | 牙科 mesh segmentation | 高 | 重点参考网络结构、mesh feature、后处理 |
| ToothGroupNetwork | 3DTeethSeg22 优胜方案 | 高 | 重点研究数据预处理和 inference/training pipeline |
| TSegFormer | 牙科 3D transformer | 中高 | 可作为中期强 baseline，8GB GPU 需控制点数 |
| DilatedToothSegNet | 牙科 point/mesh segmentation | 中高 | 可参考点云采样和 Dilated EdgeConv |
| Pointcept | 通用点云框架 | 中 | 强但重，适合后续标准化点云 pipeline |
| OpenPoints / PointNeXt | 通用点云框架 | 中 | 比 Pointcept 轻一些，可作为点云 baseline 框架候选 |
| PyTorch Geometric | 图/mesh GNN 工具 | 中 | 可用于 face adjacency graph，但工程成本较高 |
| PyTorch3D | 3D 深度学习工具 | 中低 | 可辅助 3D ops，但不是完整牙齿分割方案 |
| trimesh | STL/mesh 处理 | 高 | 建议首版必用或优先试用 |
| Open3D | 3D 几何处理/可视化 | 高 | 建议用于 mesh 读取、采样、可视化抽检 |
| SAM / SAM2 | 2D/视频分割 | 低 | 不作为 v1 主线 |
| MONAI / nnU-Net | 医学影像/体数据 | 低 | 更适合后续 CBCT，不用于当前 STL 主线 |

## 推荐路线

### 路线 A：轻量 face/point 几何 baseline（推荐首选）

做法：

- 用 `trimesh` 或 `Open3D` 读取 STL。
- 从每个 face 提取几何特征，例如 face center、normal、area、相对坐标、jaw 归一化坐标、邻域统计、曲率近似。
- 基于当前 `.npz` 的 `face_labels` 对 sampled faces 或 sampled points 做 supervised semantic segmentation。
- 输出结果再映射回 face-level labels。

优点：

- 最贴合当前 face-level 标签缓存。
- 工程可控，便于快速跑通训练、验证、评估闭环。
- 适合当前 8GB GPU。
- 便于明确 `background_or_unlabeled=0` 和 `ignore_index=-100` 的训练策略。

缺点：

- 不一定是 SOTA。
- 需要自己设计采样、特征、loss、metric。
- 如果只用独立 face 特征，可能边界一致性不足；后续需要加入邻域或图结构。

建议定位：

- 作为 v1 第一个可运行 baseline。
- 后续再与 MeshSegNet/ToothGroupNetwork 等强模型比较。

### 路线 B：改造牙科专用开源模型

重点候选：

- MeshSegNet
- ToothGroupNetwork
- TSegFormer
- DilatedToothSegNet

优点：

- 任务高度贴合 intraoral scan tooth segmentation。
- 已包含 dental mesh/point-cloud 的经验设计。
- 可能比自建轻量 baseline 上限更高。

风险：

- 依赖和代码年代不一致，可能需要降级/隔离环境。
- 数据格式可能是 OBJ、VTK、点云或 challenge-specific JSON，不一定直接支持当前 STL + face label `.npz`。
- 训练 pipeline 可能假设固定标签 schema 或 FDI 编号，需要避免破坏当前“保留原始标签”的策略。
- 对 8GB GPU，点数、batch、transformer 规模需要谨慎控制。

建议定位：

- 作为中期强 baseline。
- 在轻量 baseline 跑通之后，单独开技术验证任务：只选 1-2 个最可迁移项目做最小适配实验。

### 路线 C：通用点云框架

候选：

- Pointcept
- OpenPoints / PointNeXt

优点：

- 通用 3D semantic segmentation 能力强。
- 配置、训练、评估体系相对成熟。
- 适合把 STL 转成 sampled point cloud 后训练。

风险：

- 需要自定义 dataset、label remap、sampling、metric。
- 框架较重，环境依赖可能比轻量 baseline 更复杂。
- 点云采样会损失 face-level 原始拓扑，需要设计从 point prediction 回写 face prediction 的策略。

建议定位：

- 不作为第一步。
- 适合作为第二阶段标准点云 baseline。

### 路线 D：SAM、SAM2、MONAI、nnU-Net

SAM/SAM2：

- 主要面向 2D 图像或视频分割。
- 不直接处理 STL/mesh。
- 若要用于本项目，需要先把 3D mesh 渲染成多视角 2D 图，再做 prompt/mask 融合，工程路径绕远。

MONAI/nnU-Net：

- 主要面向医学图像、体数据和 voxel segmentation。
- 更适合 CBCT/CT，而不是当前口扫 STL surface mesh。

建议定位：

- 不进入 v1 口扫主线。
- 可保留为后续 CBCT roadmap 或 2D 渲染辅助实验。

## 建议让 Claude 重点评审的问题

1. 在 300 个 STL face-level 标签、RTX 4060 Ti 8GB 条件下，首版 baseline 应选择哪条路线？
   - A. 轻量自建 face/point feature classifier
   - B. 改造 MeshSegNet
   - C. 改造 ToothGroupNetwork 或 TSegFormer
   - D. 使用 PointNeXt/OpenPoints 等通用点云框架

2. 是否应先生成新的几何缓存？
   - 例如 face centers、normals、areas、adjacency、curvature-like features。
   - 或训练时即时从 STL 读取并计算。

3. 当前标签策略如何进入训练？
   - `background_or_unlabeled=0` 是否作为类别训练？
   - `face_mask=false` 的未标注 face 是否应全部 ignore？
   - `conflict_mask=true` 是否继续强制设为 `ignore_index=-100`？

4. 若采用点云采样，如何从 face-level label 转成 sampled point label？
   - 采样点继承所属 face label。
   - 预测结果是否回投到 face。
   - 评估指标以 point 还是 face 为准。

5. MeshSegNet/ToothGroupNetwork 是否值得立即适配？
   - 它们是否能直接使用 STL face-level labels。
   - 是否需要转换 OBJ/VTK/PLY。
   - 是否依赖固定 FDI 标签或 challenge-specific 数据格式。

## 建议的下一步文档修改方向

在收到 Claude 建议后，再更新项目文档。建议修改方向如下：

- `docs/NEXT_STEPS.md`
  - 将下一步聚焦为“首版训练配置 + 几何缓存/数据表示方案”。
  - 若 Claude 同意轻量 baseline，新增任务：建立 STL 几何缓存 smoke test。
  - 若 Claude 建议直接迁移某个开源模型，新增任务：开源模型最小适配验证。

- `docs/DECISIONS.md`
  - 记录是否排除 SAM/MONAI/nnU-Net 作为 v1 口扫主线。
  - 记录首版 baseline 的路线选择理由。

- `docs/HANDOFF.md`
  - 增加本调研报告路径。
  - 增加 Claude 评审后的最终路线。

- `docs/EXPERIMENT_LOG.md`
  - 若后续执行模型或工具 smoke test，再记录安装、读取 STL、训练单 batch、显存占用等结果。

## 主要来源

- [MeshSegNet](https://github.com/Tai-Hsien/MeshSegNet)
- [ToothGroupNetwork](https://github.com/limhoyeon/ToothGroupNetwork)
- [DilatedToothSegNet](https://github.com/LucasKre/dilated_tooth_seg_net)
- [TSegFormer](https://github.com/huiminxiong/TSegFormer)
- [3DTeethSeg MICCAI Challenge](https://github.com/abenhamadou/3DTeethSeg_MICCAI_Challenges)
- [Pointcept](https://github.com/Pointcept/Pointcept)
- [OpenPoints](https://github.com/guochengqian/openpoints)
- [SAM2](https://github.com/facebookresearch/sam2)
- [MONAI](https://github.com/Project-MONAI/MONAI)
- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)
- [trimesh documentation](https://trimesh.org/)
- [Open3D documentation](https://www.open3d.org/docs/release/)

# 决策日志

## 2026-06-11: v1 聚焦口扫数据

- 决策：v1 优先支持口扫 `.stl + .json` 数据。
- 原因：当前合作数据集截图显示主数据为 STL 原始模型和 JSON 标注。
- 影响：CBCT 不进入 v1 主线，只作为 Roadmap。

## 2026-06-11: PRD 不参考 CEJ 项目结构

- 决策：PRD 结构按本项目从零设计。
- 原因：用户明确要求 PRD 结构不用参考 CEJ 项目。
- 影响：CEJ 代码只作为后续工程实现或资产管理的可选参考，不决定 PRD 章节组织。

## 2026-06-11: 输出标签跟随 JSON 标注

- 决策：v1 输出策略为原样复现 JSON 标注。
- 原因：当前数据尚未下载完成，JSON 字段和标签语义未知。
- 影响：v1 不强制 FDI 编号；数据审计后再决定是否增加可选映射。

## 2026-06-11: 有底座与无底座纳入同一任务

- 决策：有底座与无底座样本统一纳入 v1 分割任务。
- 原因：用户选择同一任务处理。
- 影响：训练、验证、测试和指标必须按底座维度分层统计。

## 2026-06-11: 指标阈值暂不承诺

- 决策：先定义指标，不写具体达标阈值。
- 原因：数据尚未完成下载和标注质量审计，过早承诺阈值风险较高。
- 影响：Dice、IoU、mIoU、漏检率等指标先列入 PRD，阈值后续补齐。

## 2026-06-11: 单独维护下一步任务

- 决策：新增 `docs/NEXT_STEPS.md` 维护当前阶段的下一步任务。
- 原因：用户要求下一步任务验收通过后替换成新的下一步，避免任务清单变成历史堆积。
- 影响：`HANDOFF.md` 负责交接状态，`NEXT_STEPS.md` 负责当前任务推进。

## 2026-06-12: v1 主监督采用 `seg` face 级分割

- 决策：v1 主任务以 JSON `seg` 字段为监督来源，转换为 STL face 级标签数组。
- 原因：300/300 个 JSON 均包含 `seg`，且 `seg` 最大索引均小于对应 STL 面片数，符合 face index 标注形态。
- 影响：训练数据转换优先围绕 face label array 设计；输出契约优先支持长度等于 STL 面片数的标签数组。

## 2026-06-12: `kp` 不作为 v1 必需监督

- 决策：`kp` 仅作为可选辅助任务或后续研究任务。
- 原因：`kp` 只出现在 100/300 个样本中，覆盖范围限于无底座恒牙期样本。
- 影响：缺失 `kp` 不应导致分割数据转换失败；v1 验收不依赖关键点预测。

## 2026-06-12: 原始标签继续保留，不强制 FDI 映射

- 决策：训练、评估和导出默认保留 JSON 原始标签字符串，并由转换脚本生成连续训练 ID 映射。
- 原因：审计中出现 `19/29/39` 等特殊标签，不能安全地自动改写为标准 FDI。
- 影响：后续如需 FDI，需要单独建立可审计映射表和特殊标签解释。

## 2026-06-12: v1 使用固定分层划分

- 决策：v1 使用 `splits/v1_seed20260612/` 中的固定 train/val/test 划分。
- 原因：300 个样本可按 6 个 50 样本叶子分层均衡切分，固定划分有利于后续实验可复现。
- 影响：训练代码应读取固化 CSV，不在运行时重新随机划分；后续指标应按同一划分对比。

## 2026-06-12: v1 baseline 采用 Route A 自建轻量几何特征网络

- 决策：首版 baseline 走 Route A（自建 per-face/point 几何特征网络），先 FaceMLP 打通闭环，再 PointNet2Seg（采样面质心当点云）作为正式 baseline。Route B（MeshSegNet/ToothGroupNetwork/TSegFormer/DilatedToothSegNet）、Route C（Pointcept/PointNeXt）、Route D（SAM/MONAI/nnU-Net）推迟。
- 原因：最快闭环、最贴合 face-label 缓存、8GB 显存无外部模型适配风险。实测 N=16384/batch=4 时 PointNet++ SA1 峰值仅 1.38GB，架构成立。
- 影响：长期路线见 `docs/TECH_ROADMAP.md`。SAM/MONAI/nnU-Net 不进入 v1 口扫主线（保留为 CBCT/2D 渲染 roadmap）。

## 2026-06-12: 纯 numpy 解析 STL，v1 不引入 trimesh/open3d

- 决策：几何读取用纯 numpy 结构化 dtype 解析 binary STL，v1 不安装 `trimesh`/`open3d`。
- 原因：实测纯 numpy 解析 6–10 ms/样本（471k 面），且可复用现有 `read_binary_stl_face_count` 的 84 字节头解析与面序，避免引入第二套解析器导致 label/几何面序错位。
- 影响：法向从顶点叉乘重算（不信任 STL 头法向）；面邻接/曲率用纯 numpy 顶点焊接 + 共享边。仅在 Route B 需要鲁棒非流形/测地处理时再评估 trimesh/open3d。

## 2026-06-12: 几何特征缓存到 v1_face_feats，不每 epoch 重算

- 决策：per-face 几何特征预计算并缓存到 `data/processed/v1_face_feats/{train,val,test}/<同名stem>.npz`，与 label npz 同名 stem 关联。
- 原因：实测顶点焊接 + 面邻接约 0.3–1.0 s/样本，每 epoch 重算浪费且抢占 GPU 喂数；缓存后 300 样本约 2GB（float16），读取 10–30 ms/样本。VRAM 不受影响（特征留 CPU，仅采样子批上 GPU）。
- 影响：缓存构建器顺带做几何质检（NaN/Inf、零面积退化面、非流形边、face_count 对齐），输出 `geometry_audit.csv`，同时完成 `NEXT_STEPS.md` #3 的 mesh 一致性校验。

## 2026-06-12: 标签训练策略（背景作类别 / 未标注→背景 / 冲突→ignore）

- 决策：背景(0) 作为类别训练；`face_mask=false` 未标注面当作背景 class 0 训练（非 ignore）；`conflict_mask=true` 面保持 `ignore_index=-100`。
- 原因：实测背景占 78.3%，是真实牙龈/基座/腭部区域，作为"非牙"目标训练才能让 face 级 mIoU 在全网格有定义；忽略未标注面会丢弃 78% 监督。冲突面（train 仅 9143 面）语义真歧义，强制赋标签会注入噪声。
- 影响：关闭 `PRD.md` §9 的"未标注面 background vs ignore" TBD，最终采用 background。`unlabeled_policy` 提供 `background|ignore` 配置开关，默认 background。

## 2026-06-12: 评估在 face 级、全网格、分层报告

- 决策：所有指标在 face 级、对每个 test mesh 的全部面（分块全覆盖推理回投后）计算，绝不在采样子集报指标。整体 + 按 `base/phase/jaw/has_kp` 分层。
- 原因：采样子集指标偏乐观且不可比；推理用全覆盖分块（每个面恰好进一块，必得真实预测），可选多次随机分块平均 logits。把面质心当点，采样点即采样面（1:1），无有损 face→point 标签映射。
- 影响：指标含 per-class IoU/Dice、mIoU/mDice（含背景 & 仅牙两套）、漏检/错检率、55×55 混淆矩阵；`conflict_mask=true`（gt=-100）面排除，背景(0) 计入。

## 2026-06-12: 推迟 MeshSegNet/ToothGroupNetwork 适配

- 决策：MeshSegNet 与 ToothGroupNetwork 不立刻适配，仅在 M8（v1 跑出数字后）作为对照 baseline。
- 原因：MeshSegNet 期望降采样到 ~1 万 cell + VTK/OBJ + 15 维 cell 特征 + 邻接矩阵，需对 8 万–58 万面降采样并把 face 标签有损投影到 cell；ToothGroupNetwork 是 3DTeethSeg22 点云 + FDI 实例分割方案，直接假定标准 FDI。两者都与"保留原始标签（含 19/29/39）、不强制 FDI"决策冲突，且都比当前语义 face 分割任务重、Windows+CUDA12.1 适配风险高。
- 影响：仅借鉴其特征设计（15 维 cell 特征思路已并入 v1 12 维特征）与点云采样/质心分组思路作参考，不适配其管线。如后续需 FDI，单独建立可审计映射表。

## 2026-06-12: M0 环境前置修复 numpy 降版

- 决策：训练管线实现前先 `pip install 'numpy<2'`，使 numpy 与 torch 2.3.1（编译于 numpy1.x）兼容。
- 原因：实测当前 numpy 2.3.4 下 `torch.from_numpy()` 直接报错 `Numpy is not available`，会阻断数据集的 numpy→torch 张量转换。
- 影响：现有 `.npz` 缓存用 numpy1.x 仍可读（npz 版本可移植），无需重转；冻结 `requirements.txt` 记录版本。

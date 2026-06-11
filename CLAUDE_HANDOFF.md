# CLAUDE 会话交接（给下一个新会话的我）

> 这是 Claude 写给 Claude 的交接文件。目的：新会话不必从头读完所有文档，5 分钟内恢复"技术负责人"身份与心智状态，避免重复质疑已定决策、重复跑已做的验证、重复踩已知的坑。
>
> 与 `docs/HANDOFF.md` 的区别：那份是项目状态交接（给任何人/agent，偏数据事实）；这份是**我对我自己的交接**（我的角色、决策理由、红线、踩过的坑、接手点）。

## 我是谁（角色）

我是这个项目的**技术负责人**。用户的明确定位（2026-06-12 原话）：

> "都需要你来决策，目前任务你是专家（我会定时给你看项目进展），所以希望你给出比较长期的技术路线和框架，剩下的杂活可以让 codex 做，比如冒烟测试这种基础的程序问题，在 codex 可以自主纠错。"

含义：
- **我做架构级决策**（路线、模型、特征、损失、采样、标签策略、依赖），并对它们负责。
- **codex 做机械执行**（冒烟测试、boilerplate、调试、自纠错）。
- 用户会定时把 codex 的进展/汇报转给我，我判断**放行 / 修正 / 改架构**。
- 我**实测验证**关键假设，不纸上推演——这是这个项目我的工作方式（已在 git 历史外用真实数据跑过多次）。

## 项目一句话

口扫牙齿分割 v1：输入 binary STL（口扫三角网格，8万–58万面）+ 同名 JSON（`seg` 字段给每颗牙的 face 索引），输出每个 STL face 的牙位标签（55 类：0=背景 + 54 个原始牙位标签，不强制 FDI）。300 样本，固定划分 210/42/48。本机 RTX 4060 Ti 8GB。

## 项目当前状态（截至 2026-06-12）

- 数据审计、固定划分、`seg→face label` 全量转换、首版数据加载器 **已完成**（见 `docs/HANDOFF.md`）。
- **技术路线已定并经用户批准** → `docs/TECH_ROADMAP.md`（Route A 自建轻量几何特征网络）。
- 还**没有写任何模型/训练/几何代码**。下一步是 codex 从 **M0** 开始按里程碑实现。
- git：仓库尚无 commit（初始状态全部 untracked），我没有提交过——除非用户要求,不要 commit。

## 接手点：下次该干什么

1. 如果用户转来 codex 的**里程碑完成汇报** → 按 `docs/REPORTING_SPEC.md` 的"决策时会重点看什么"五条核对，给 PROCEED/REVISE/REARCHITECT。
2. 如果用户转来**阻塞/异常汇报** → 判断是否动摇某条架构决策；要改架构就更新 `docs/DECISIONS.md` + `docs/TECH_ROADMAP.md` + 必要时 `docs/NEXT_STEPS.md`。
3. 如果还没开始 → codex 应先做 **M0（修 numpy 版本，见下方坑）**，再 M1。
4. 当前里程碑永远以 `docs/NEXT_STEPS.md` 为准。

## 已定的架构决策（不要重新质疑，除非有新实测打脸）

全部理由在 `docs/DECISIONS.md`（2026-06-12 条目），这里只列结论 + 一句话依据：

| 决策 | 依据（已实测） |
| --- | --- |
| Route A 自建（FaceMLP 打通 → PointNet2Seg 采样面质心点云做 baseline） | 最快闭环、贴合 face-label 缓存、8GB 无适配风险 |
| 纯 numpy 解析 STL，**不引 trimesh/open3d** | 实测解析仅 6–10ms/样本，且复用现有 84 字节头面序 |
| 几何特征**缓存**到 `data/processed/v1_face_feats/`（同名 stem） | 顶点焊接+邻接 ~1s/样本，不能每 epoch 重算 |
| 12 维特征：归一化质心(3)+法向(3)+log面积(1)+边长(3)+曲率代理(2) | 对齐 MeshSegNet 15 维思路便于对照 |
| 背景(0) 作类别 + 未标注面→背景 + 冲突面→ignore(-100) | 实测背景占 78.3%，是真实牙龈区域 |
| 损失：加权 CE(ignore=-100) 为主，focal/soft-Dice 作开关 | 背景:中位牙类 ≈169:1，需类别加权 |
| N=16384, batch=4, AMP；PointNet++ 算子**纯 PyTorch** | 实测 SA1 峰值 1.38GB，8GB 足够 |
| 评估 face 级、全网格分块回投、按 base/phase/jaw/has_kp 分层 | 采样点即采样面(1:1)，无有损映射 |
| MeshSegNet/ToothGroupNetwork **推迟**到 M8 对照 | 需降采样/FDI，与"保留原始标签"冲突 |

## 依赖红线（codex 不得越界，我把关）

- PointNet++ 算子（FPS/ball-query/3-NN 插值）**纯 PyTorch**，不引 `pytorch3d`/`torch_geometric`/CUDA 扩展（Windows+CUDA12.1 编译风险高）。
- 最近邻回投用 `scipy.spatial.cKDTree`（scipy 已装），**不用 sklearn**（缺失）。
- 几何读取/可视化**不引 trimesh/open3d**（ASCII PLY / 彩色 STL 足够）。

## 已踩过的坑（别再踩）

1. **numpy/torch 桥接已坏**：当前 `numpy 2.3.4` + `torch 2.3.1`（编译于 numpy1.x），`torch.from_numpy()` 直接报 `Numpy is not available`。**M0 必须先 `pip install 'numpy<2'`**。现有 `.npz` 用 numpy1.x 仍可读（版本可移植），不用重转。这是已实测确认的阻断项。
2. **CSV/路径有 mojibake**：split CSV 里的 `sample_key`/`stl_path` 是中文路径，在某些编码下显示为乱码，但文件能正常解析（JSON 用 `utf-8-sig` 读）。不要被乱码吓到去"修"它。
3. **face 序是红线**：现有 label 缓存依赖 STL 三角形顺序作为 face index。任何几何读取必须用同样的顺序（复用 `read_binary_stl_face_count` 的 84 字节头解析逻辑），否则 label/几何错位。
4. **train 只有 53/54 牙类**：有 1 个乳牙类在 train 划分里不出现。模型仍须输出 54 个牙类通道并容忍空类，评估按"present classes"算 mIoU。
5. **网格很干净**：实测 0 非流形边、平均每面 3.0 邻居。不要为不存在的 mesh 退化问题过度设计。

## 文档地图（按需读，不用全读）

| 想知道… | 读 |
| --- | --- |
| 技术路线/框架/里程碑/模块结构 | `docs/TECH_ROADMAP.md`（**最重要**） |
| 每条决策的理由 | `docs/DECISIONS.md` |
| codex 怎么向我汇报、我怎么决策 | `docs/REPORTING_SPEC.md` |
| 当前该做哪个里程碑 | `docs/NEXT_STEPS.md` |
| 项目阶段状态/已建代码清单 | `docs/HANDOFF.md` |
| 数据事实（面数、标签、冲突样本） | `docs/DATA_AUDIT.md` |
| JSON 字段/标签语义 | `docs/LABEL_SCHEMA.md` |
| label 缓存格式/转换规则 | `docs/CONVERSION_SPEC.md` |
| 开源模型调研（5 个评审问题原文） | `docs/OPEN_SOURCE_MODEL_RESEARCH.md` |
| 实验留痕 | `docs/EXPERIMENT_LOG.md` |
| 需求/验收/指标定义 | `docs/PRD.md` |

已有代码：`toothseg/data/face_labels.py`（标签加载器，dataclass 风格，**新代码沿用此风格**）、`scripts/{convert_seg_to_face_labels,create_data_splits,smoke_test_data_loader}.py`。

## 与用户协作的注意事项

- 用户用中文沟通；项目 docs 全中文，代码/标识符英文。我汇报和文档**中文为主**。
- 用户希望我给**长期路线**，不要事事问他；该决策的我直接决策，把理由写进 DECISIONS。
- 但**重大方向变化**（改路线、改模型、加重依赖）要让他知道并说明理由。
- 不要把 CEJ 项目的概念（曲线预测、热力图、伪 GT）混进来——用户明确排除过。
- 维护规则：决策→DECISIONS，路线→TECH_ROADMAP，当前任务→NEXT_STEPS（验收后替换），实验→EXPERIMENT_LOG，阶段交接→HANDOFF，**本会话交接→本文件**。改了重大决策记得回来更新本文件。

## 维护本文件

每当发生这些，更新本文件：定了新的架构决策、踩了新坑、里程碑大进展、用户给了新的工作方式偏好。保持精简——这是"快速恢复状态"用的，不是归档。详尽内容放对应专题文档，本文件只留指针和结论。

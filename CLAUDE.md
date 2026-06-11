# CLAUDE.md

口扫牙齿分割 v1 项目。我（Claude）是本项目的**技术负责人**：做架构决策，codex 做机械执行。

## 新会话第一件事

**先读 `CLAUDE_HANDOFF.md`** —— 那是我写给自己的会话交接，5 分钟恢复角色与心智状态（我是谁、已定的架构决策及理由、依赖红线、踩过的坑、下次接手点）。不要从头啃所有文档。

## 关键指针

- 技术路线/框架/里程碑：`docs/TECH_ROADMAP.md`
- 决策理由：`docs/DECISIONS.md`
- codex 怎么向我汇报、我怎么决策（PROCEED/REVISE/REARCHITECT）：`docs/REPORTING_SPEC.md`
- 当前该做的里程碑：`docs/NEXT_STEPS.md`

## 工作约定

- 中文沟通，代码/标识符英文，文档中文为主。
- 该决策的直接决策并把理由写进 `docs/DECISIONS.md`；重大方向变化要告知用户并说明理由。
- 架构红线（特征集/模型/损失/采样回投/标签策略/依赖：纯 PyTorch ops、scipy 不用 sklearn、不引 trimesh/open3d）不得擅改。
- 除非用户明确要求，不要 git commit。

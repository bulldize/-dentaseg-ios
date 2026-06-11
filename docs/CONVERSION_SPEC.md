# 训练数据转换规范

## 目标

将原始 `.stl + .json` 样本转换为模型训练可直接读取的数据缓存。v1 主任务只依赖 JSON `seg` 字段，生成 STL face 级标签数组。

## 输入

每个样本来自 `splits/v1_seed20260612/*.csv` 中的一行：

- `stl_path`：相对仓库根目录的 STL 路径。
- `json_path`：相对仓库根目录的 JSON 路径。
- `sample_key`：相对 `data/raw` 的无后缀样本 key。
- `base`、`phase`、`jaw`、`has_kp`：分层元信息。

## 输出建议

首版转换输出目录为：

```text
data/processed/v1_face_labels/
  label_map.json
  manifest_smoke.csv  # smoke 模式
  manifest.csv        # 全量模式
  train/
    sample_hash.npz
  val/
    sample_hash.npz
  test/
    sample_hash.npz
```

每个 `.npz` 至少包含：

| 数组/字段 | 类型 | 含义 |
| --- | --- | --- |
| `face_labels` | int32 array, shape `[num_faces]` | 每个 STL face 的训练标签 ID |
| `face_mask` | bool array, shape `[num_faces]` | true 表示该 face 有 `seg` 标注 |
| `conflict_mask` | bool array, shape `[num_faces]` | true 表示该 face 在 JSON 中被多个 `seg` 标签标注，训练时忽略 |
| `sample_key` | string | 原始样本 key |
| `raw_labels` | string array | 该样本出现的原始标签 |

## 标签映射

转换脚本应从训练数据或全量 manifest 中生成稳定映射。首版建议使用全量 300 样本的 `seg` 标签集合，按数值升序生成映射，保证 train/val/test 都可解码。

保留两个特殊 ID：

| ID | 名称 | 含义 |
| ---: | --- | --- |
| 0 | `background_or_unlabeled` | 未被任何 `seg` 标签覆盖的 face |
| -100 | `ignore_index` | 训练损失中需要忽略的 face，是否启用由训练配置决定 |

原始标签从 1 开始映射为连续 ID。示例：

```json
{
  "background_or_unlabeled": 0,
  "ignore_index": -100,
  "raw_to_train_id": {
    "11": 1,
    "12": 2
  }
}
```

`19/29/39` 等特殊原始标签必须保留，不在转换阶段自动改写。

## face 标签生成规则

1. 按 STL 文件中的 triangle 顺序确定 face index。
2. 初始化 `face_labels` 为 0，初始化 `face_mask` 为 false。
3. 遍历 JSON `seg`：
   - 将原始标签字符串映射为训练 ID。
   - 对该标签的所有 face index 写入训练 ID。
   - 对该标签的所有 face index 将 `face_mask` 置为 true。
4. 若同一 face 出现在多个 `seg` 标签中：
   - `strict` 模式：记录为异常并失败，用于审计。
   - `ignore` 模式：将该 face 的 `face_labels` 写为 `-100`，`face_mask=false`，`conflict_mask=true`，训练时忽略。
5. 若 face index 小于 0、非整数或大于等于 STL 面片数，记录为异常并失败。

## 校验规则

转换前必须校验：

- STL 可读取且面片数大于 0。
- JSON 可解析。
- `seg` 存在且为非空 object。
- `seg` value 均为整数数组。
- `seg` index 不越界。
- 单个 face 不被多个标签占用。
- split CSV 中路径存在。

可选校验：

- mesh 包围盒是否存在 NaN/Inf。
- 重复面、退化面、非流形边。
- `kp` 结构和索引是否有效。

## 训练使用约定

- 首版分割训练可以把 ID 0 当作 background 类，也可以通过配置把 `face_mask=false` 的 face 改写为 `ignore_index=-100`。
- 具体采用 background 还是 ignore，应在首个 baseline 实验前明确，并写入训练配置。
- 指标计算必须同时输出整体结果和 `base/phase/jaw/has_kp` 分层结果。

## 已有脚本

转换脚本：

```powershell
python scripts\convert_seg_to_face_labels.py --mode smoke
python scripts\convert_seg_to_face_labels.py --mode all --conflict-policy ignore
```

当前 smoke 模式会从 train/val/test 各转换 1 个样本，用于验证读取、索引、重复标注和输出格式。全量模式会转换 `splits/v1_seed20260612/manifest.csv` 中的全部 300 个样本。

2026-06-12 全量转换采用 `--conflict-policy ignore`，300/300 样本转换成功。13 个样本存在重复 face 标注，合计 12,011 个 face 被写入 `conflict_mask` 并设为 `ignore_index=-100`。

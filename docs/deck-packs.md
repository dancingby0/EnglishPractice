# 词组包格式 v1

一个 ZIP 对应一个词组。`deck.json` 必须在 ZIP 根目录，不要把外层目录一起压入包中。最小示例：

```json
{
  "schema_version": 1,
  "id": "my_symbols",
  "name": "我的符号练习",
  "mode": "single_symbol",
  "items": [{"prompt": "★", "canonical_name": "star", "aliases": ["five-pointed star"]}]
}
```

- `id` 只用小写 ASCII 字母、数字、连字符和下划线；同一词组内 `prompt` 不得重复。练习历史由 `id` 与 `prompt` 关联，改显示名称不会影响记录。
- `description` 可选；`order` 可选，数字较小的排在前面。`display_label` 可指定词条的展示文字。`canonical_name` 是推荐答案；有 `reference_answers` 时用里面的正则整串匹配，否则从 `canonical_name` 和 `aliases` 生成忽略大小写的规则。
- 提示词可用 `system_prompt` / `user_prompt` 内嵌，也可用 `system_prompt_file` / `user_prompt_file` 引用包内 UTF-8 TXT；内嵌值优先。不需要模型的文本包可以省略提示词，并使用仅本地模式。

## 适用练习模式

| `mode` | 内容与提示词 |
| --- | --- |
| `single_symbol`（默认） | `prompt` 是题面。模型判题用 `{symbol}`、`{reference_answers}`、`{answer}`，返回含 `correct` 和 `reply` 的 JSON，或 `判决：正确/错误` 与 `回复：…` 两行。 |
| `math_expression` | 每项用 `prompt` 作为稳定的符号键，用 `latex` 记符号、`category` 分组、`default_selected` 指定初次勾选，默认 `true`。可指定 `sample_spec.min_targets` 和 `sample_spec.max_targets`。生成使用 `generator_system_prompt` / `generator_user_prompt`（支持对应 `_file` 字段），注入 `{target_symbols_block}`，返回 `{"latex":"x+1=2"}`。判题另用 `system_prompt` / `user_prompt`，注入 `{latex_expression}`、`{target_symbols_spec}`、`{answer}`，返回 `{"items":[{"id":"plus","correct":true}]}`，覆盖当题所有目标。 |
| `emotion_quiz` | `prompt` 为目标词。用 `{word}`、`{meaning}`、`{mode}`、`{instructions}` 生成一题，返回 `stem`、`correct` 和三个 `distractors`。 |
| `image_vocabulary` | 每项提供 `image` 对象：`path`（`images/` 下的包内 JPEG 路径）、`title`、`creator`、`source_url`、`license`、`license_url`。自制图片可将来源及许可证字段留空，其他图片请填写有效的来源及许可证链接。不需要模型。 |

## 安装规则

ZIP 仅允许普通文件和目录，不允许绝对路径、`..`、符号链接、重复路径或可执行文件。文件名使用 ASCII 字母、数字、点、连字符和下划线；路径分隔用 `/`。接受 `.json`、`.txt`、`.md`、`.jpg`、`.jpeg`。压缩包上限 128 MiB、4096 个条目，解压总量上限 256 MiB，单个文本文件上限 2 MiB、单张 JPEG 上限 16 MiB，图片最长边不超过 4096 像素。

安装目录为 `local/packs/<id>/`（可配置）。校验失败不安装，同 ID 不自动覆盖。目前没有自动升级或卸载界面；可退出应用后移走安装目录，SQLite 历史会保留。

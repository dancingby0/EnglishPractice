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
- `description` 可选；`order` 可选，数字较小的排在前面。`display_label` 可指定词条的展示文字。`canonical_name` 是推荐答案；有 `reference_answers` 时用里面的正则整串匹配，否则从 `canonical_name` 和 `aliases` 生成忽略大小写的规则。词条可选 `phonetic`（IPA 音标，例如 `/ˈhæpi/`）和 `audio`（包内 OGG 发音文件的相对路径，例如 `audio/happy.ogg`）；ZIP 导入允许 `.ogg` 文件。
- 提示词可用 `system_prompt` / `user_prompt` 内嵌，也可用 `system_prompt_file` / `user_prompt_file` 引用包内 UTF-8 TXT；内嵌值优先。不需要模型的文本包可以省略提示词，并使用仅本地模式。

## 适用练习模式

| `mode` | 内容与提示词 |
| --- | --- |
| `single_symbol`（默认） | `prompt` 是题面。模型判题用 `{symbol}`、`{reference_answers}`、`{answer}`，返回含 `correct` 和 `reply` 的 JSON，或 `判决：正确/错误` 与 `回复：…` 两行。 |
| `math_expression` | 每项用 `prompt` 作为稳定的符号键，用 `latex` 记符号、`category` 分组、`default_selected` 指定初次勾选，默认 `true`。可指定 `sample_spec.min_targets` 和 `sample_spec.max_targets`。生成使用 `generator_system_prompt` / `generator_user_prompt`（支持对应 `_file` 字段），注入 `{target_symbols_block}`，返回 `{"latex":"x+1=2"}`。判题另用 `system_prompt` / `user_prompt`，注入 `{latex_expression}`、`{target_symbols_spec}`、`{answer}`，返回 `{"items":[{"id":"plus","correct":true}]}`，覆盖当题所有目标。 |
| `emotion_quiz` | `prompt` 为目标词。用 `{word}`、`{meaning}`、`{mode}`、`{instruction}`、`{remark}` 生成一题。正向题型返回 `stem`、`correct` 和三个 `distractors`；反向题型只需返回 `correct` 和三个 `distractors`，题干由程序用目标词生成。选择题选错时，程序只把题面和用户所选答案交给模型复核，不提供其他选项或正确选项；模型认为该答案符合题意则改判正确，否则显示简短理由。`requirements_file` 指向按题型键组织的 JSON（`situation`、`reverse_situation`、`definition`、`reverse_definition`），每项为 `{"mode":"题型名","instruction":"要求","remark":"备注"}`；提示词中的 `{mode}`、`{instruction}`、`{remark}` 分别取自对应题型。支持四种选择题型、本地的「听发音写单词」和「认识单词」：「听发音写单词」读取词条的 `phonetic` 与 `audio`（OGG），播放发音并本地比对拼写；「认识单词」列出当前分组的拼写、音标和发音，并生成 `https://dictionary.cambridge.org/dictionary/english/<词或短语>` 链接（短语空格替换为连字符）。 |
| `grouped_vocabulary` | 每词的 `category` 指定大类，`hint` 定义精确词义，`canonical_name` 和 `aliases` 定义可接受答案。每组 2–30 词，整个词组需要为每个词提供至少三个可用错误选项。按逐词历史抽取目标，每题一对三错；模型生成后另行审查四个选项。所有题型本地判分，历史按 `id` + `prompt` 单独记录。 |
| `image_vocabulary` | 每项提供 `image` 对象：`path`（`images/` 下的包内 JPEG 路径）、`title`、`creator`、`source_url`、`license`、`license_url`。自制图片可将来源及许可证字段留空，其他图片请填写有效的来源及许可证链接。不需要模型。 |
| `chinese_to_english` | `prompt` 为中文题面，`canonical_name` 和 `aliases` 为可接受的英文答案。忽略大小写整串本地匹配，不调用模型。安装后显示在汉译英选择页和首页。 |

情绪词组的出题要求应覆盖词语与情绪有关的实际用法：既可描述人的感受，也可描述表情、歌曲、故事或氛围等表达、营造或唤起的情绪。情境题需明确询问所描述的对象，并给足语义和搭配线索，使四个候选中只有一个成立；不能把同样合理的近义词仅因“不够贴切”设为错误答案。

## 情绪词的英文书写题

`emotion_quiz` 还支持「填写定义」和「情境造句」。在 `requirements_file` 中增加以下题型配置，沿用 `{word}`、`{meaning}`、`{mode}`、`{instruction}` 和 `{remark}` 占位符：

```json
{
  "write_definition": {
    "mode": "填写定义",
    "instruction": "Judge whether the student's English definition captures a valid relevant sense of the target word.",
    "remark": "Accept clear paraphrases without requiring exact wording. Give brief feedback in English."
  },
  "context_sentence": {
    "mode": "情境造句",
    "instruction": "Return only JSON: {\"context\":\"...\"}. Write a short, concrete English situation for one sentence using the target word.",
    "remark": "Use the target word's natural meaning and usage. Do not include the target word or a ready-made answer in the situation."
  }
}
```

「情境造句」先显示模型生成的情境和目标词，用户输入英文句子后，模型判断目标词的用法是否自然、准确且符合情境，并给出简短反馈。「填写定义」直接显示目标词，判题时读取该包 `write_definition` 的要求和备注，接受符合词义的英文释义。判题接口返回 `{"correct":true,"reason":"brief feedback in English"}`，或将 `correct` 设为 `false`。

两种书写题都沿用逐词抽取、随机或分组训练以及学习历史。生成情境不记练习结果，判题成功后才记录一次对错；判题请求失败可重试，跳过或切换页面、题型、分组会丢弃迟到结果。缺失题型配置或情境为空、格式无效时显示错误，可重新生成。

## 分组词汇出题协议

`grouped_vocabulary` 需要 `system_prompt` 和 `user_prompt`（也支持对应 `_file` 字段）。用户提示词可使用 `{category}`、`{target}`（调度器指定的目标词对象）、`{words}`（候选错误词的 JSON 数组）、`{mode}` 和 `{instructions}`。词对象包含 id、word、aliases、meaning。要求模型返回：

```json
{"word":"target_id","stem":"English question with ____ for sentence mode","explanation":"正确词的解析","distractors":[{"word":"wrong_id_1","reason":"必定错误的理由"},{"word":"wrong_id_2","reason":"必定错误的理由"},{"word":"wrong_id_3","reason":"必定错误的理由"}]}
```

`word` 必须是指定目标的 `prompt`，错误选项必须来自候选池且互不重复。句子填空恰好包含一个 `____`，使用词条的单数或原形；各题型的题干均不得直接泄露目标答案或别名。三个错误选项必须在题干语境下明确不成立，不能用“也成立但不够具体”的答案凑数。选项位置随机；解析在提交后显示。

每个词可声明 `ambiguous_with`，值为其他稳定 `prompt` 的数组。无论哪一方声明，两个词都不会互作错误选项。例如 rooster 与 cock、nightstand 与 bedside table 可各自独立记录，但不能出现在同一题中。`aliases` 仅用于接受拼写变体（如 nightstand / night stand）；需要独立训练的不同词汇应建立不同词条。未知或自引用的排除 ID 会拒绝导入。

程序随机整理同大类候选词；不足三个时从其他大类补充，最多提供 16 个候选供模型挑选。模型生成后，程序另外请求一次审查：不提示正确答案，逐项判断四个词在题干中是否成立，并给出理由。只有指定目标成立、另外三个均不成立时才显示题目；结构错误或存在歧义则出题失败，不记学习记录。此审查降低歧义风险，但自然语言判断仍依赖模型。

目标词使用现有逐词调度权重（练习结果、遗忘与生词权重、近期排除和手动权重）。自动模式从全部词中抽取，也可手动限定大类。经常答错的词相对同样练习次数的已掌握词更容易成为目标，目标必定包含在四个选项中；展示的三个干扰词不增加练习记录。跳过不记错；切换题型、大类或页面会丢弃未完成的题目和迟到结果。每次出题和审查顺序执行，并在同一个受并发上限控制的后台任务内完成。

## 安装规则

ZIP 仅允许普通文件和目录，不允许绝对路径、`..`、符号链接、重复路径或可执行文件。文件名使用 ASCII 字母、数字、点、连字符和下划线；路径分隔用 `/`。接受 `.json`、`.txt`、`.md`、`.jpg`、`.jpeg`、`.ogg`。压缩包上限 128 MiB、4096 个条目，解压总量上限 256 MiB，单个文本文件上限 2 MiB、单张 JPEG 或 OGG 上限 16 MiB，图片最长边不超过 4096 像素。

安装目录为 `local/packs/<id>/`（可配置）。校验失败不安装，同 ID 不自动覆盖。目前没有自动升级或卸载界面；可退出应用后移走安装目录，SQLite 历史会保留。

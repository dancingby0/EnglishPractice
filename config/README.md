# 配置文件

本目录保存公共配置模板：

- [config.example.json](config.example.json)：与程序默认设置一致的 JSON 模板；需要时复制到个人目录，更改副本。
- `.env.example`：路径与密钥环境变量的占位模板。程序不会自动加载 `.env`。

词组数据和提示词随各自的[词组包](../docs/deck-packs.md)安装，默认在 `local/packs/`；用 `ENGLISHPRACTICE_PACKS` 可指定安装目录。用 `ENGLISHPRACTICE_HOME` 可更改个人数据根目录。仅在读取旧版散装资源时使用 `ENGLISHPRACTICE_RESOURCES`。

应用默认读取 `local/config.json`；也可以使用 `ENGLISHPRACTICE_CONFIG` 指定位置。首次启动只创建缺失文件，不覆盖现有配置、提示词或练习记录。

### 判题方式

| `judge_mode` | 行为 |
| --- | --- |
| `"hybrid"`（默认） | 标点题先按牌组里的参考答案正则匹配；未命中时请模型判断。 |
| `"local"` | 标点题只在本地判定；未命中判错，不检查 API Key，也不会联网。 |
| `"llm"` | 标点题全部交给模型判定。 |

图片题始终离线判定；数学表达式和情绪题的模型调用不受 `judge_mode` 控制。

`max_concurrent_model_requests` 设置同一应用实例的后台模型请求上限（默认 `2`，有效范围 `1`～`32`），包含模型出题和判题。跳过只取消等待，已发出的请求仍占名额，直到完成、报错或超时；满额时不会发送或排队新的请求，仍可跳过标点题和使用本地判题。

需要用模型时，`ENGLISHPRACTICE_API_KEY` 优先于个人配置中的 `api_key`。环境变量中的密钥只在请求时使用，不会写入新配置。`base_url` 可填接口根路径（例如 `https://api.openai.com/v1`），也可直接填完整的 `/chat/completions` 地址。

请勿将密钥或个人运行配置保存于本目录。

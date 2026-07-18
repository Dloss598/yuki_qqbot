# Yuki QQ Bot

Yuki 是一个基于 NoneBot、OneBot v11 和 DeepSeek 的 AI 群友。她会先观察一段群聊，再决定保持安静、查询群友资料、更新长期记忆、联网核实信息或发送群消息。

## 运行流程

1. 只监听 `TARGET_GROUP_ID` 指定的群，并持久化最近 300 条结构化消息。
2. 发现尚未处理的群友消息后，等待 10 秒安静期。
3. 使用最近 120 条上下文和 `memory.md` 创建固定对话窗口。
4. DeepSeek 通过工具完成查询、编辑、联网搜索和发送，最终调用 `end_this_chat`。
5. 窗口只推进处理游标，不删除滚动历史。只有新的群友消息才会触发下一窗口；两次 Bot 发言至少间隔 60 秒。

活动窗口及工具日志保存在 `data/window_state.json`。程序异常退出后会恢复同一窗口，并通过本地幂等日志避免重复发送。聊天历史和处理游标保存在 `data/chat_state.json`。

## 安装与配置

需要 Python 3.11 或更高版本：

```bash
pip install -r requirements.txt
```

复制 `.env.example` 为 `.env`，至少填写：

```env
DEEPSEEK_API_KEY=...
TARGET_GROUP_ID=...
```

`search_web` 使用 DeepSeek 的 Anthropic 兼容接口和同一个 `DEEPSEEK_API_KEY`，无需额外的搜索服务密钥。

## 连接 QQ

本项目使用 OneBot v11 反向 WebSocket。启动一个 OneBot v11 实现（例如 NapCatQQ），将其反向 WebSocket 地址设置为：

```text
ws://127.0.0.1:8080/onebot/v11/ws
```

其中主机和端口应与 `.env` 中的 `HOST`、`PORT` 一致。如果配置了 access token，OneBot 实现中的 token 必须与 `ONEBOT_ACCESS_TOKEN` 一致。

启动：

```bash
python main.py
```

运行测试：

```bash
python -m unittest discover -s tests -v
```

## 本地数据

- `memory.md`：Yuki 对自己的长期记忆。
- `memory.md.bak`：每次更新记忆前保留的上一版本。
- `people.json`：Yuki 对群友的称呼和印象。
- `data/chat_state.json`：滚动聊天历史与处理游标。
- `data/window_state.json`：活动窗口和工具幂等日志。

所有写入均先写同目录临时文件，再原子替换目标文件。

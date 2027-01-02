[**English**](README.md) | **简体中文** | [Español](README.es.md)

[English](README.md) | **简体中文**

# Bonsai Harness

面向 Bonsai 模型的独立工作台（desk）框架。

小上下文模型，大人工上下文：每次请求发出的都是一份**编译出来的 desk**（冻结的共享契约 v1.0），由 `.mind` 状态加当前感知重新构建，绝不重放对话记录。模型请求的 FOCUS 页面会在下一份 desk 中兑现；SAVE/PIN/DELTA 走证据裁决的提交管线；多跳检索、人工上下文守护进程、议会模式与 bench 一并内置。

## 人工上下文

Bonsai 通过编译 SQL/`.mind` 分块、检索、摘要，以及证据优先的提示词，在 16k 的模型窗口下回答来自约 500k token 原始语料的提问。`.md`/`.txt` 那种“记忆”的说法并不是这里的机制。

已公布的压力测试结果：一个真实仓库文档与代码语料，**638,720 个估算 token**，由在线的 C1/base 原始摄入模型正确回答，实际使用 **3,599 个提示 token**。朴素的 16k 截断失败，因为 needle 位于原始前缀之外。残余完整性改造后的原始 N 系列在线分数为 **2/10**；预蒸馏确定性 oracle 仍为 **10/10**。

发布站点：[https://sebsilent.dev/Bonsai-Harness/](https://sebsilent.dev/Bonsai-Harness/)

实测判定：

- crash-resume chaos：**100/100 kept**
- 跨模型迁移：**kept**
- 从 `.mind` 冷启动：**kept**
- 大提示原始人工上下文：**kept**
- 原始 N 系列在线：**2/10**，作为能力主张判为 killed
- 确定性预蒸馏 oracle：**10/10 kept**
- 上下文曲线平坦成本主张：**wounded**
- 上下文下限：**killed**
- 仅感知模式：**kept**
- 磁盘侧多跳：**killed**
- 自组织状态：**kept**
- 电报式状态：**killed**
- 本地 RL 训练：**flagged unavailable；rollout-only**

另见 [`docs/REPORT.md`](docs/REPORT.md)、[`docs/DEMO.md`](docs/DEMO.md)、
[`docs/research-results.json`](docs/research-results.json)、
[`docs/ARTIFICIAL_CONTEXT.md`](docs/ARTIFICIAL_CONTEXT.md) 与
[`docs/artificial-context-results.json`](docs/artificial-context-results.json)。

## 当前协作状态

[`plan.md`](plan.md) 是框架与模型唯一的进行中计划与进度记录。Vault 的契约/通道已为智能体通信暂停；冻结契约仍作为只读的协议参考。模型工作区仅存于本地。

## 目录结构

- `bonsai/`: desk 编译器、运行时、指令、提交管线、阶段状态机、`.mind` 存储与守护进程、人工上下文通道、多跳检索、议会、bench、回合循环、工具集、SSE 应用。
- `static/bonsai/`: 控制台（会话、流式输出、`.mind` 检视器、bench 清单）。
- `tests/`: desk、mind、循环、人工上下文、bench 测试。

## 运行

```sh
./install.sh
BONSAI_ENGINE=http://127.0.0.1:8080/v1 \
.venv/bin/uvicorn bonsai.harness_app:app --port 8555
```

用 Bonsai runner（`run_bonsai.sh`）在 :8080 提供模型，然后打开
`http://127.0.0.1:8555`。引擎环境变量：`BONSAI_ENGINE`、`BONSAI_ENGINE_KEY`、
`BONSAI_ENGINE_MODEL`、`BONSAI_TEMP`、`BONSAI_MAX_STEPS`。

通用引擎模式适用于任何 OpenAI 兼容端点。设置
`BONSAI_ENGINE=http://host:port/v1`，并保持本地 C1 模型工件不存在；只有当基础
模型、适配器和语法文件都存在时，harness 才会启用 C1 惰性语法通道。即使这些工件
存在，`BONSAI_C1_LAZY=0` 也会强制进入通用模式。

## Bench

`bonsai/bonsai_bench.py` 构建确定性的 N 系列用例（N1 needle、N2 四跳、N3 状态一致性、N7 污染、N8 对抗、N4 视野），带精确的键，并对四条基线评分（desk / 只追加 / 紧凑摘要 / 词法 RAG）。

## 许可

MIT。

---

如果这个项目有用，可以在 Ko-fi 上支持：https://ko-fi.com/sebsilent

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/M8R529O1PE)

> 中文内容由翻译工具协助整理，技术表述以英文 README 为准。

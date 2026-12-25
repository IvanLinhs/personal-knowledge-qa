# 个人知识库问答 · 本地 RAG

一个可在本地运行的检索增强生成（RAG）应用。把技术手册、PDF 和项目笔记放进同一个知识库，用中文提问，展开回答下方的引用就能核对原文、章节和文档版本。

> **展台模型最终交付目录是什么？**
>
> 展台模型最终交付目录为 `delivery/final`。交付文件名是 `booth.glb`。
>
> [展台项目.md](examples/blender/展台项目.md) · 春季展台 → 交付记录 · 第 1 段

## Blender 手册与项目笔记

以一次 Blender 展台交付为例，先导入官方手册，查询导出选项。再把一篇只有两段的项目笔记加入同一个库，查找模型和预览图的实际存放位置。

| 问题 | 命中的内容 | 引用位置 |
| --- | --- | --- |
| Alembic 导出选中的物体 | 勾选该选项后只导出所选物体 | `files/import_export/alembic.html` |
| 展台模型最终交付目录是什么？ | `delivery/final`，文件名为 `booth.glb` | 《展台项目》→ 交付记录 |
| 展台的预览图存放在哪里？ | `previews/` | 《展台项目》→ 预览图 |

### 本地实测

| Blender 5.2 LTS 简体中文手册 | 导入耗时 | 写入片段 | 单次查询耗时 |
| --- | ---: | ---: | ---: |
| 353.7 MiB，含 2,361 个 HTML 文件 | 95.06 秒 | 50,677 | 0.50–0.52 秒 |

测试环境为 Windows、Python 3.12 和 SQLite。通过 FastAPI 测试客户端向空库导入一次 ZIP，计时覆盖本地请求、HTML 解析和数据库写入。查询耗时取自上表三个问题，均使用原文摘录模式。

## 系统架构

```mermaid
flowchart TD
    UI[Streamlit] --> API[FastAPI]
    API -->|导入| Parse[解析正文与位置]
    Parse -->|原文与片段| Store[(SQLite 或 PostgreSQL)]
    Parse -->|批量编码| Embed[Ollama 向量模型]
    Embed -->|片段向量| Store
    API -->|提问| Search[限定知识库、版本与向量模型]
    Search -->|关键词或向量检索| Store
    Store -->|最佳匹配| Quote[原文摘录]
    Store -->|最多五段| Model[Ollama 对话模型]
    Model --> Check[校验引用编号]
    Check --> View[回答与原文出处]
    Quote --> View
```

### 检索与引用

- **按文档结构切分。** Markdown 保留标题层级，PDF 按物理页码定位，HTML 手册保留压缩包内路径和章节。长段落按 1,200 字符切分。批量导入跳过图片、脚本和空目录页。
- **两种检索方式。** 原文摘录模式匹配相邻汉字对和英文词，直接展示得分最高的片段。向量问答模式将标题与正文一起编码，按余弦相似度选出最多五段。SQLite 在应用内计算相似度，PostgreSQL 使用 pgvector 在数据库端排序。
- **让模型选择证据。** 模型返回答案和本轮候选段落的编号。服务端校验编号范围，再从数据库记录中填入引用信息。没有可用依据时，页面会提示资料不足。展开引用可以逐句核对回答。

### 文档更新后，旧引用指向哪里？

同一个库内以文件名识别文档，以文件内容的 SHA-256 摘要和向量模型名称识别版本。重复上传相同内容时可以复用已有片段与向量。

例如，交付目录从 `delivery/v1` 改为 `delivery/final`。新片段全部写入后，事务才会切换生效版本。更新中途失败时，旧版仍可查询。更新成功后，新问题只检索新版，之前保存的片段 ID 仍可通过引用接口读取旧版原文。删除文档会同时清除各版本及片段。

### 如何处理有歧义的问题？

实测中，“如何导出选中的物体？”命中了 Alembic 的说明。如果用户准备交付 GLB，这条引用虽然包含“导出”和“选中”，却无法说明 GLB 导出面板里的具体操作。

**多轮问答设计**可以把这类歧义转化为一次澄清。系统先问“你要导出哪种格式？”，用户回答“GLB”后，再用“如何只把选中的物体导出为 GLB？”检索手册。评测这类问题时，引用的适用格式也要和用户目标一致。

## 本地运行

使用 Python 3.12，在仓库根目录打开两个 PowerShell 终端。第一个终端安装依赖并启动接口服务。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m uvicorn backend.main:app --port 8071
```

第二个终端启动页面。

```powershell
.\.venv\Scripts\python -m streamlit run ui/app.py --server.address 127.0.0.1 --server.port 8501
```

打开[知识库](http://127.0.0.1:8501)，首次使用时点击「载入 Blender 示例」即可复现交付目录问答。也可在「资料」页导入[示例笔记](examples/blender/展台项目.md)和 [Blender 中文手册](https://docs.blender.org/manual/zh-hans/5.2/index.html)的 HTML 离线包。接口可在 [FastAPI 交互文档](http://127.0.0.1:8071/docs)中调试。

<details>
<summary>配置 Ollama 和 PostgreSQL</summary>

默认使用 SQLite 和原文摘录。启用向量问答时，在启动后端的终端中设置模型名称，对应模型需已在 Ollama 中安装。

```powershell
$env:KB_EMBED_MODEL = "bge-m3"
$env:KB_CHAT_MODEL = "qwen2.5:3b"
$env:OLLAMA_HOST = "http://127.0.0.1:11434"
```

设置 `DATABASE_URL` 可连接安装了 pgvector 的 PostgreSQL 实例。启动时应用会创建表并启用扩展。更换向量模型或切换检索模式后，重新导入资料以匹配对应的索引。

</details>

## 验证与评测

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
```

[页面测试](tests/test_ui.py)启动临时后端，载入示例并核对答案与引用。[接口测试](tests/test_workflow.py)覆盖跨库访问、版本切换、导入失败和文档删除，并通过模拟 Ollama 响应验证服务中断和越界引用的处理。

评估问答质量时，给每道题标注期望文档、版本和证据段落。对有答案的问题，分别统计前五段命中率和人工核验的引用支持率。对资料缺失的问题，统计系统正确提示依据不足的比例。

[页面交互](ui/app.py) · [接口与事务](backend/main.py) · [文档解析与模型调用](backend/engine.py) · [数据表与连接管理](backend/store.py)

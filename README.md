# Build A InferFramework from scratch

这是一个推理引擎（inference engine，就是"把训练好的模型权重加载进来、一步步吐字"的那个程序），用 PyTorch 重新实现了 karpathy 的 [llama2.c](https://github.com/karpathy/llama2.c)。C 版本怎么做，这里就怎么做——不是"功能类似"，而是**逐字节一致**：同样的权重文件、同样的分词器、同样的随机种子，两个引擎吐出完全相同的文字。

你拿到这个仓库能干三件事：

1. 跑起来：一行命令用 stories260K（一个 26 万参数的迷你故事模型）生成一段英文小故事。
2. 验证它没骗你：`tests/test_parity.py` 会把输出和 llama2.c 官方测试锁定的"已知正确答案"逐字节比对。
3. 读懂它：`infer/` 下每个文件的注释都标注了它对应 `run.c` 的哪几行，配合《Build A InferFramework from scratch》这本书（`docs/` 目录）逐个模块拆开看。

## 这本书讲什么

书在 `docs/` 目录，共六章加一个附录，按"一个 token 走完整条流水线"的顺序展开，每章都对应 [Build-A-Large-Language-Model-CN](https://github.com/skindhu/Build-A-Large-Language-Model-CN)（rasbt《Build a Large Language Model (From Scratch)》的中文翻译项目）的相关章节——那本书讲"怎么训练"，这本讲"训练完的权重怎么变成一个能吐字的程序"，两本拼起来正好是完整的闭环：

| 章节 | 讲什么 | 对照原书 |
|---|---|---|
| [1.理解推理框架](docs/1.理解推理框架.md) | 推理引擎是什么、全书地图与对齐契约 | 第 1 章 |
| [2.权重文件](docs/2.权重文件.md) | 权重文件的字节布局：头、正负号开关、占位段 | 第 5.4 节、附录 A |
| [3.分词器](docs/3.分词器.md) | 文本 ↔ token id：encode 五步、decode、字节兜底 | 第 2.1-2.5 节 |
| [4.前向计算](docs/4.前向计算.md) | 一次前向全流程：RMSNorm、KV 缓存、RoPE、注意力、SwiGLU | 第 3、4 章 |
| [5.采样器](docs/5.采样器.md) | temperature、top-p、xorshift64 随机数的逐位复刻 | 第 5.3 节 |
| [6.生成循环](docs/6.生成循环.md) | generate/chat 循环、结束信号、CLI 参数 | 第 5.1.1、4.7 节 |
| [附录A.行号对照表](docs/附录A.行号对照表.md) | 全书引用的 run.c 行号 → 位置索引 | — |

书可以直接在本地起一个 docsify 站点读：`cd docs && python -m http.server 8834`，打开 <http://127.0.0.1:8834>。

## 快速开始

依赖：Python 3.10+、PyTorch（CPU 就够，迷你模型不需要 GPU）、aria2c（只在下载模型时用）。

```bash
# 1. 下载模型（stories260K 约 1MB，stories15M 约 58MB，tokenizer 约 0.4MB）
bash scripts/download_models.sh

# 2. 用 stories260K 贪心生成 200 步
python run.py -m generate -i "" -z models/tok512.bin -t 0 -n 200 models/stories260K.bin

# 3. 用 stories15M（1500 万参数）聊天
python run.py -m chat -z models/tokenizer.bin models/stories15M.bin

# 4. 跑对齐测试
python tests/test_parity.py
```

## 代码地图：每个文件对应 run.c 哪一段

| 本仓库 | 对应 run.c | 干什么 |
|---|---|---|
| `infer/config.py` | L19-27（Config 结构体）+ L142-162（read_checkpoint 文件头解析） | 读权重文件开头 28 或 256 字节的"配置头"，拿到模型有几层、多宽 |
| `infer/weights.py` | memory_map_weights（L111-140 一带） | 按固定顺序把大文件切成一个个权重矩阵 |
| `infer/tokenizer.py` | build_tokenizer / encode / decode（L385-571） | 文本 ↔ token id 的互译，包括"字典里查不到的字符拆成字节"的兜底 |
| `infer/model.py` | rmsnorm / matmul / forward（L182-362） | 一次前向：embedding → 6 个 Transformer 层 → 分类头 |
| `infer/sampler.py` | Sampler 全部（L577-714） | 从 logits 里挑下一个 token：贪心 / 多项采样 / top-p |
| `infer/engine.py` | generate / chat（L729-884） | 生成循环和聊天模板 |
| `run.py` | main + CLI 解析（L891-972） | 命令行入口，参数和 run.c 一致 |

行号对应的是 llama2.c 仓库 master 分支（本仓库开发时 clone 的版本，commit 350e04f，2026-12-16）。想逐行对照 C 代码，clone 一份 [karpathy/llama2.c](https://github.com/karpathy/llama2.c) 放到本仓库旁边即可，书里的附录 A 提供了全部行号的索引。

## 对齐验证：跑过什么，结果是什么

测试最近一次实跑于 2026-12-17，命令和输出原文如下（`python tests/test_parity.py`）：

```text
PASS stories260K 贪心 200 步 == test_all.py expected_stdout
PASS stories15M 贪心 256 步 == run.c 实测输出
PASS stories260K 采样 120 步 == run.c（种子 42）
```

三条各自验证什么：

- **第 1 条**：stories260K + tok512 分词器 + 贪心（temperature=0）200 步的输出，与 llama2.c 官方 `test_all.py` 第 38 行的 `expected_stdout` 逐字节相等。这个期望值是 karpathy 自己锁定的"已知正确答案"——他的 C 引擎和 PyTorch 参考实现都必须等于它（`test_all.py` 的 `test_runc` 和 `test_python` 两个测试都在断言它）。
- **第 2 条**：stories15M（32000 词表）贪心 256 步，与本机编译的 `llama2.c/run`（`-t 0 -s 0 -n 256`）的 stdout 逐字节相等。
- **第 3 条**：stories260K 温度 1.0 + top-p 0.9 + 种子 42 采样 120 步，与 `run` 的 stdout 逐字节相等——验证两个实现的随机数生成器（xorshift64）和采样算法走的确实是同一条路径。

## 边界与已知差异（读代码前必看）

- **贪心保证一致，采样不保证**。两个实现用同一个随机流、同一个算法，但 float32 矩阵乘的累加顺序不同（C 是手写循环，PyTorch 走 BLAS），logits 有约 1e-5 量级的相对误差。当某一步 top-2 概率差小于这个误差带时，采样可能翻到另一个 token。实测：chat 模式 120 步里有 12 步概率差落在 0.002~0.02，temperature=1.0 时在这种步上确实翻转过。这不是 bug——karpathy 官方测试也只锁定贪心输出（见 `test_all.py`）。
- **只支持 float32 未量化权重**。run.c 还有 int8 量化格式（v2），本仓库没实现。
- **开发时踩过的坑（也写进了书）**：RoPE 旋转的实现里，如果"读旧值"用的是张量视图而不是拷贝，写回第一列会污染第二列的输入——pos=0 时旋转恰好是恒等变换所以看不出问题，pos≥1 全错。这个 bug 的定位过程记录在书里。

## 自测钩子

读完代码后，试着不看书回答：

1. 权重文件开头为什么要区分 28 字节和 256 字节两种头？（提示：`infer/config.py` 的 `MAGIC_V1`）
2. 26 万参数的 stories260K 和 1500 万参数的 stories15M，配置头里哪几个字段不一样？`od -A d -t d4 -N 28 models/stories260K.bin` 自己看。
3. 为什么 stories15M 必须配 32000 词表的 tokenizer.bin，配 tok512.bin 会报 "failed read"？（这个报错来自 run.c 的哪一行？）
4. `infer/model.py` 里 KV 缓存的形状是 `(n_layers, seq_len, kv_dim)`，为什么是 kv_dim 而不是 dim？
5. 采样时 top-p 的 cutoff 是怎么算出来的？在 `infer/sampler.py` 里找到那一行，并解释 `(1-topp)/(n-1)` 的直觉。

## 致谢与定位

本项目是公益教学项目，不用于任何商业目的。它站在四个优秀项目的肩膀上，向它们的作者致敬：

- [karpathy/llama2.c](https://github.com/karpathy/llama2.c)：Andrei Karpathy 用约 700 行纯 C 实现了 Llama 2 的完整推理，代码清晰、注释诚实（连"这里没仔细测过"都写在注释里），是本项目逐字节对齐的对象与全部机制描述的出处。llama2.c 采用 MIT 协议，本项目与其同协议开源。
- [skindhu/Build-A-Large-Language-Model-CN](https://github.com/skindhu/Build-A-Large-Language-Model-CN)：rasbt《Build a Large Language Model (From Scratch)》的中文翻译，翻译准确、排版用心。本书每一章开头都给出对应原书章节的链接——"训练侧"看它，"推理侧"看这本。
- [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)：Sebastian Rasbt 的原作，教学节奏极好，"先机制后代码、每个例子小到能口算"的风格直接影响本书的写法。
- [MLNLP-World/LLMs-from-scratch-CN](https://github.com/MLNLP-World/LLMs-from-scratch-CN)：另一份高质量中文翻译，术语表的译法为本书中文表述提供了参考。

一句话概括这个项目想做的事：**把 "build an LLM from scratch"（训练）和 "build inference from scratch"（推理）彻底衔接上**——你在原书里训练出的权重，交给这个引擎加载，就能一步步吐出文字；每一步都能在 C 和 Python 两个实现之间逐字节互证。

## 官方依据

- karpathy/llama2.c 仓库（run.c、export.py、test_all.py、tokenizer.bin、README）：<https://github.com/karpathy/llama2.c>（本机 clone，commit 350e04f）
- `test_all.py` L38 `expected_stdout` 与 L62 的"剥掉最后一个 \n"注释：逐字节期望值的官方出处
- 模型权重：karpathy/tinyllamas 发布页（hf-mirror.com 为其镜像）：<https://hf-mirror.com/karpathy/tinyllamas>（4 个下载 URL 于 2026-12-16 逐一 HEAD 验证返回 200，其中 tokenizer.bin 的 HF 路径 404、改用 GitHub raw 验证 200）
- Llama 2 架构与 RoPE 的论文出处、以及各模块逐行出处，见书 `docs/` 目录各章末尾的【官方依据】

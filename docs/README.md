# Build A InferFramework from scratch

用 PyTorch 从零重实现 karpathy 的 [llama2.c](https://github.com/karpathy/llama2.c)：加载权重、执行前向、采样、循环——每一步都与 C 版逐字节对齐。

本书是《Build A Large Language Model (From Scratch)》中文版的姊妹篇：那本书教你**造模型**，本书教你**用模型**（推理框架）。章节结构一一呼应，可以对照阅读。

- 从 [1.理解推理框架](./1.理解推理框架.md) 开始阅读
- 代码仓库：本站的上级目录，`infer/` 是引擎本体，`tests/test_parity.py` 是逐字节对齐验收
- 阅读方式：`python -m http.server 8834 --directory docs` 后打开 `http://localhost:8834`

所有事实性断言都标注了出处（llama2.c 源码行号、arXiv 论文、官方页面），所有数字都可复算。

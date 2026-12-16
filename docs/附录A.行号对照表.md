# 附录A. 与 run.c 的行号对照表

**这一页是全书的"接口文档"。** 读书或写代码时想核对某个机制的原文，先来这里查行号，再翻开 `../llama2.c/run.c`。所有行号在 2026-12-17 用全文重读 + 函数清单 grep 双重核实，对应 llama2.c master 分支 commit `350e04fe35433e6d2941dce5a1f53308f87058eb`（2024-05-29，本机 clone）〔依据：`git log -1` 实测；run.c 全文共 973 行〕。

## A.1 run.c 全函数地图

| 行号 | 名字 | 干什么 | 本仓库对应 |
|---|---|---|---|
| L19-27 | `Config`（结构体） | 文件头的 7 个整数 | `infer/config.py` |
| L29-48 | `TransformerWeights`（结构体） | 各权重矩阵的指针 | `infer/weights.py` |
| L50-65 | `RunState`（结构体） | 中间缓存（x/xb/k/v/att/logits…） | `infer/model.py` 的局部张量 |
| L67-75 | `Transformer`（结构体） | config + weights + state 的打包 | `infer/engine.py` 的 `Transformer` 类 |
| L77-96 | `malloc_run_state` | 分配中间缓存，**含 KV 缓存 calloc（L86-87）** | `Llama2CModel.__init__` |
| L98-108 | `free_run_state` | 释放 | Python 交 GC |
| L111-140 | `memory_map_weights` | 按约定顺序把文件切成矩阵 | `infer/weights.py` |
| L142-162 | `read_checkpoint` | 读 28 字节头 + mmap | `infer/config.py` + `weights.py` |
| L164-169 | `build_transformer` | 组装 | `Transformer.__init__` |
| L182-195 | `rmsnorm` | ss = mean(x²)+1e-5，缩放 | `model.rmsnorm` |
| L197-215 | `softmax` | 减最大值 + exp + 归一化 | `model.softmax` |
| L217-229 | `matmul` | W(out,in) @ x | `xb @ W.T` |
| L231-362 | `forward` | 一次前向（第 4 章主角） | `Llama2CModel.forward` |
| L367-379 | `TokenIndex`/`Tokenizer`（结构体） | 词表与查询索引 | `infer/tokenizer.py` |
| L381-383 | `compare_tokens` | qsort 比较器（懒惰构建 sorted_vocab 用） | Python 直接用 dict |
| L385-409 | `build_tokenizer` | 读词表文件 | `Tokenizer.__init__` |
| L418-429 | `decode` | id → 字节片段（剥空格 + `<0xXX>`） | `decode_bytes` |
| L431-443 | `safe_printf` | 过滤不可打印字节 | `engine.safe_print` |
| L445-450 | `str_lookup` | 片段 → id（bsearch） | `self._lookup` 字典 |
| L452-571 | `encode` | 文本 → id 列表（第 3 章主角） | `Tokenizer.encode` |
| L577-588 | `ProbIndex`/`Sampler`（结构体） | 采样参数 + 随机状态 | `infer/sampler.py` |
| L590-601 | `sample_argmax` | 贪心 | `sample_argmax` |
| L603-614 | `sample_mult` | 全分布 CDF 采样 | `sample_mult` |
| L616-622 | `compare` | top-p 排序比较器 | stable argsort |
| L624-665 | `sample_topp` | 核采样三步 | `sample_topp` |
| L667-678 | `build_sampler`/`free_sampler` | 初始化 | `Sampler.__init__` |
| L680-689 | `random_u32`/`random_f32` | xorshift64\* 硬币 | 同名方法 |
| L691-714 | `sample` | 采样入口分流 | `Sampler.sample` |
| L719-726 | `time_in_ms` | 计时 | `time.time()*1000` |
| L729-783 | `generate` | 生成循环（第 6 章主角） | `engine.generate` |
| L785-794 | `read_stdin` | 读一行用户输入 | `input()` |
| L802-884 | `chat` | 对话循环 | `engine.chat` |
| L891-904 | `error_usage` | 用法报错 | argparse |
| L906-972 | `main` | CLI 入口 | `run.py main` |

〔依据：`grep -n` 对 run.c 全部顶层定义的实测输出，2026-12-17；总行数 973 由 `wc -l` 确认。〕

## A.2 forward 内部（L231-362）的分段行号

第 4 章引用最密集，单独一张表：

| 行号 | 内容 | 本仓库 |
|---|---|---|
| L239-242 | kv_dim / kv_mul / head_size 计算 | `config.py` 三个 property |
| L244-246 | embedding 查表拷贝 | `forward` 首行 |
| L252 | 注意力前 RMSNorm | `rms_att_weight` |
| L254-257 | k/v 直接指向 KV 缓存槽位 | `key_cache[l, pos] = k` |
| L259-262 | q/k/v 三个 matmul | 三个 `@ .T` |
| L265-279 | RoPE（频率 L267、角度 L268、rotn L271、旋转 L274-277） | `_rope_` |
| L284-319 | 逐头注意力（取键 L292、分数 L293-298、softmax L304、加权求和 L306-318） | einsum 两行 |
| L321-327 | wo 投影 + 残差 | `x = x + …` |
| L329-335 | 前馈 RMSNorm + w1/w3 | `w1/w3` |
| L337-345 | SwiGLU（silu 注释 L340） | `hb * sigmoid(hb) * hb2` |
| L347-353 | w2 + 残差 | `x = x + …` |
| L356-360 | 最终 RMSNorm（L357）+ 分类头（L360） | `logits = x @ wcls.T` |

〔依据：2026-12-17 全文重读 run.c L231-362 的分段记录。〕

## A.3 encode 内部（L452-571）的分段行号

| 行号 | 内容 |
|---|---|
| L457-465 | 懒惰构建 sorted_vocab + qsort |
| L475-476 | BOS（=1） |
| L478-485 | dummy prefix（空格 token；含 TODO 注释） |
| L496-534 | UTF-8 码点切分循环 |
| L525-532 | 字节兜底（+3；注释"so the individual bytes only start at index 3"） |
| L536-565 | 贪心合并循环 |
| L567-568 | EOS（=2） |

〔依据：2026-12-17 全文重读 + sed 逐段核对。〕

## A.4 使用姿势

两个典型场景：

1. **读书时**：正文里的〔依据：run.c Lxxx〕都可在 A.1/A.2/A.3 直接定位；想看上下文就 `sed -n '250,262p' ../llama2.c/run.c`。
2. **改代码时**：改任何 `infer/` 文件后跑 `python tests/test_parity.py`——三条 PASS 是"对齐契约"仍然成立的证据；附录 A 的行号不受影响（改的是 Python 侧）。

动手验收：

```bash
# 1. 确认你手里的 run.c 就是本表对应的版本
cd ../llama2.c && git log -1 --format='%H'
#    期望输出: 350e04fe35433e6d2941dce5a1f53308f87058eb

# 2. 验证总行数
wc -l run.c    # 期望: 973
```

## 官方依据

- karpathy/llama2.c master 分支，commit `350e04fe35433e6d2941dce5a1f53308f87058eb`（2024-05-29），run.c 共 973 行：<https://github.com/karpathy/llama2.c>（2026-12-16 本机 clone，行号 2026-12-17 双重核实）
- 本仓库 `infer/` 各模块文件头注释中的行号声明（与上表一致，修订历史见 git log）

## 交付说明

本页全部内容是"位置索引"，不承载机制断言；行号本身经 grep 全函数清单 + 分段 sed 核对两遍。"本仓库对应"列只写文件/函数名，具体机制以正文各章为准。

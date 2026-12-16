# -*- coding: utf-8 -*-
"""Config：.bin 文件头的 7 个超参数（对照 run.c L19-27 的 Config 结构体）。

字段顺序与 run.c 完全一致，用 int32 逐个读出：
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len
约定（〔依据：karpathy/llama2.c run.c L142-162, export.py L83-88〕）：
  - vocab_size < 0 表示 classifier 权重不与 embedding 共享（负号是共享标志的 hack）；
  - v0（legacy）头部只有这 7 个 int，共 28 字节；
  - v1 头部是 256 字节：magic("ak42") + version + 7 int + shared_classifier(u8) + 0 填充。
"""
from dataclasses import dataclass
import struct

# v1 文件头的魔数：ASCII "ak42"（export.py L142: struct.pack('I', 0x616b3432)）
MAGIC_V1 = 0x616B3432
HEADER_BYTES_V0 = 28   # 7 个 int32
HEADER_BYTES_V1 = 256  # 魔数 4 + version 4 + 7 int + shared 1 + 填充


@dataclass
class Config:
    dim: int          # transformer 主维度
    hidden_dim: int   # FFN 中间层维度
    n_layers: int     # 层数
    n_heads: int      # query 头数
    n_kv_heads: int   # key/value 头数（可小于 n_heads，即 GQA/MQ）
    vocab_size: int   # 词表大小（已取绝对值，负号被解析为共享标志）
    seq_len: int      # 最大序列长度

    @property
    def head_size(self) -> int:
        # run.c L242: head_size = dim / n_heads（约定 dim == n_heads * head_size）
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        # run.c L79/L239: kv_dim = (dim * n_kv_heads) / n_heads
        return (self.dim * self.n_kv_heads) // self.n_heads

    @property
    def kv_mul(self) -> int:
        # run.c L240: kv_mul = n_heads / n_kv_heads（每个 kv 头被几个 q 头共享）
        return self.n_heads // self.n_kv_heads


def read_header(path: str):
    """读取 .bin 文件头，返回 (Config, shared_weights: bool, header_bytes: int, version: int)。

    兼容 v0（legacy 28 字节）与 v1（"ak42" 256 字节头）两种格式；
    对照 run.c L142-162（v0 读取路径）与 export.py L132-157（v1 写入路径）。
    """
    with open(path, "rb") as f:
        # v0 的第 1 个 int 是 dim；v1 的第 1 个 uint32 是魔数 "ak42"
        first = struct.unpack("<I", f.read(4))[0]
        if first == MAGIC_V1:
            rest = f.read(HEADER_BYTES_V1 - 4)
            version = struct.unpack("<i", rest[:4])[0]
            dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab, seq_len = \
                struct.unpack("<7i", rest[4:32])
            shared = bool(rest[32])  # v1 用显式字节做共享标志（export.py L153-154）
            cfg = Config(dim, hidden_dim, n_layers, n_heads, n_kv_heads,
                         abs(vocab), seq_len)
            return cfg, shared, HEADER_BYTES_V1, version
        # v0：负 vocab_size 表示不共享 classifier（run.c L148-150）
        hidden_dim, n_layers, n_heads, n_kv_heads, vocab_signed, seq_len = \
            struct.unpack("<6i", f.read(24))
        cfg = Config(first, hidden_dim, n_layers, n_heads, n_kv_heads,
                     abs(vocab_signed), seq_len)
        return cfg, vocab_signed > 0, HEADER_BYTES_V0, 0

# -*- coding: utf-8 -*-
"""Tokenizer：读取 llama2.c 的 tokenizer.bin，encode/decode 与 run.c 逐行对应。

tokenizer.bin 格式（对照 run.c build_tokenizer L385-409）：
  [int32 max_token_length]
  然后 vocab_size 个条目，每个条目：
  [float32 score][int32 len][len 字节的 UTF-8 片段]

encode 的算法（run.c encode L452-571）：
  1. 可选加 BOS(=1)；
  2. 文本非空时先加一个「空格」token（SentencePiece 的 dummy prefix）；
  3. 按 UTF-8 码点切分，逐码点查词表；查不到就做 byte_fallback：每个字节 +3
     （词表前 3 个是 <unk>/<s>/</s>，裸字节从 3 号开始）；
  4. 反复合并「得分最高的相邻对」，直到没有可合并的对；
  5. 可选加 EOS(=2)。

decode（run.c decode L418-429）：
  - 前一个 token 是 BOS 且当前片段以空格开头时，去掉这个空格（PR #89）；
  - 形如 <0xXX> 的是裸字节 token，转回真实字节。
"""
import struct

BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2


class Tokenizer:
    def __init__(self, path: str, vocab_size: int):
        self.vocab_size = vocab_size
        self.vocab = []        # list[bytes]
        self.scores = []       # list[float]
        with open(path, "rb") as f:
            self.max_token_length = struct.unpack("<i", f.read(4))[0]
            for _ in range(vocab_size):
                score = struct.unpack("<f", f.read(4))[0]
                length = struct.unpack("<i", f.read(4))[0]
                piece = f.read(length)
                self.scores.append(score)
                self.vocab.append(piece)
        # str -> id 的字典，代替 run.c 里懒惰构建的 sorted_vocab+bsearch（L457-465）
        self._lookup = {p: i for i, p in enumerate(self.vocab)}
        # 256 个裸字节片段，decode 时用（run.c byte_pieces L392-395）
        self.byte_pieces = [bytes([i]) for i in range(256)]

    # ---------------- encode ----------------

    def encode(self, text: str, bos: bool, eos: bool):
        """文本 -> token id 列表；bos/eos 控制是否首尾加 <s>/</s>。"""
        tokens = []
        if bos:
            tokens.append(BOS_TOKEN_ID)
        # dummy prefix：非空文本先补一个「空格」token（run.c L482-485）
        if text:
            tokens.append(self._lookup[b" "])
        # 按 UTF-8 码点切分：一个码点可能是 1~4 字节（run.c L496-534 的 C 写法
        # 靠检测「非续字节」来分段；Python 里直接按字符迭代，语义相同）
        buf = b""
        for ch in text:
            codepoint_bytes = ch.encode("utf-8")
            # run.c 会累积最多 4 字节；这里一个字符天然就是一个码点
            buf = codepoint_bytes
            tid = self._lookup.get(buf, -1)
            if tid != -1:
                tokens.append(tid)
            else:
                # byte_fallback：码点不在词表，逐字节编码（run.c L526-532）
                for b in buf:
                    tokens.append(b + 3)
        # 贪心合并：每轮找「拼接后在词表中且得分最高」的相邻对（run.c L537-565）
        while True:
            best_score = -1e10
            best_id = -1
            best_idx = -1
            for i in range(len(tokens) - 1):
                merged = self.vocab[tokens[i]] + self.vocab[tokens[i + 1]]
                tid = self._lookup.get(merged, -1)
                if tid != -1 and self.scores[tid] > best_score:
                    best_score = self.scores[tid]
                    best_id = tid
                    best_idx = i
            if best_idx == -1:
                break
            tokens[best_idx] = best_id
            del tokens[best_idx + 1]
        if eos:
            tokens.append(EOS_TOKEN_ID)
        return tokens

    # ---------------- decode ----------------

    def decode_bytes(self, prev_token: int, token: int) -> bytes:
        """字节级 decode：返回原始字节片段，供引擎按 run.c safe_printf（L431-443）
        的语义做流式打印（跳过不可打印的控制字节）。"""
        piece = self.vocab[token]
        if prev_token == BOS_TOKEN_ID and piece.startswith(b" "):
            piece = piece[1:]
        if len(piece) == 6 and piece.startswith(b"<0x") and piece.endswith(b">"):
            try:
                byte_val = int(piece[3:5], 16)
                return self.byte_pieces[byte_val]
            except ValueError:
                pass
        return piece

    def decode(self, prev_token: int, token: int) -> str:
        piece = self.decode_bytes(prev_token, token)
        return piece.decode("utf-8", errors="replace")

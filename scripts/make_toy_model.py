#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_toy_model.py —— 造一个 188 个参数的"苔藓 GPT"（moss），每个数字都能画在纸上。

产出两个文件（写入 models/ 目录，该目录被 .gitignore 排除）：
  moss.bin      780 字节 = 28 字节头（7 个 int32）+ 188 个 float32
  tok_moss.bin   75 字节 = 6 个条目的迷你词表（<unk>/<s>/</s>/空格/猫/狗）

配置与第 3 章 3.3 节的手推表完全一致：
  dim=4  hidden_dim=8  n_layers=1  n_heads=2  n_kv_heads=1  vocab_size=6  seq_len=4
  head_size = dim ÷ n_heads = 2；kv_dim = dim × n_kv_heads ÷ n_heads = 2

权重是固定种子的随机数：苔藓 GPT 没受过训练，生成的是 6 个 token 之间的
"胡言乱语"。这正好演示第 1 章那句话——换一组权重数字，输出就换一种走向；
也让你在进入第 4 章前，手里就有一个每个矩阵都摊得开的模型可玩。

块顺序与 export.py legacy_export / run.c memory_map_weights（L111-140）逐块对应：
  词嵌入 → rms_att → wq → wk → wv → wo → rms_ffn → w1 → w2 → w3 → rms_final
  → freqs_cos 占位（run.c L137 跳过）→ freqs_sin 占位（run.c L138 跳过）
  分类头 wcls 没有独立块：vocab_size 为正 = 与词嵌入共享（run.c L148-150）。
RoPE 两段按 export.py L117-119 的口径写入（head_size=2 只有一个频率 theta=1，
即 cos(t·1)/sin(t·1)）——推理引擎现场重算旋转角，从不读这两段（第 3 章 3.4 节）。
"""
import argparse
import struct
from pathlib import Path

import numpy as np

DIM, HIDDEN, LAYERS, HEADS, KV_HEADS, VOCAB, SEQ = 4, 8, 1, 2, 1, 6, 4
KV_DIM = DIM * KV_HEADS // HEADS  # = 2（wk/wv 只有 2 行——GQA 省的那一半）

# (块名, float 个数, 形状)——顺序与 run.c memory_map_weights L111-140 一致
BLOCKS = [
    ("token_embedding_table", VOCAB * DIM,          (VOCAB, DIM)),
    ("rms_att_weight",        LAYERS * DIM,         (LAYERS, DIM)),
    ("wq",  LAYERS * DIM * DIM,    (LAYERS, DIM, DIM)),
    ("wk",  LAYERS * DIM * KV_DIM, (LAYERS, KV_DIM, DIM)),
    ("wv",  LAYERS * DIM * KV_DIM, (LAYERS, KV_DIM, DIM)),
    ("wo",  LAYERS * DIM * DIM,    (LAYERS, DIM, DIM)),
    ("rms_ffn_weight",        LAYERS * DIM,         (LAYERS, DIM)),
    ("w1",  LAYERS * HIDDEN * DIM, (LAYERS, HIDDEN, DIM)),
    ("w2",  LAYERS * DIM * HIDDEN, (LAYERS, DIM, HIDDEN)),
    ("w3",  LAYERS * HIDDEN * DIM, (LAYERS, HIDDEN, DIM)),
    ("rms_final_weight",      DIM,                  (DIM,)),
]


def write_tokenizer(path: Path) -> None:
    """tok_moss.bin：与 tokenizer.bin 同款条目格式
    [f32 得分][i32 长度][片段]（run.c build_tokenizer L399-407）。"""
    entries = [
        (0.0,  b"<unk>"),
        (0.0,  b"\n<s>\n"),
        (0.0,  b"\n</s>\n"),
        (-1.0, b" "),
        (-2.0, "猫".encode("utf-8")),
        (-3.0, "狗".encode("utf-8")),
    ]
    max_len = max(len(p) for _, p in entries)
    with open(path, "wb") as f:
        f.write(struct.pack("<i", max_len))
        for score, piece in entries:
            f.write(struct.pack("<f", score))
            f.write(struct.pack("<i", len(piece)))
            f.write(piece)


def main() -> None:
    ap = argparse.ArgumentParser(description="造 188 参数苔藓 GPT：moss.bin + tok_moss.bin")
    ap.add_argument("--seed", type=int, default=42, help="权重随机种子（默认 42）")
    ap.add_argument("--out-dir", default="models", help="输出目录（默认 models/）")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    header = struct.pack("<7i", DIM, HIDDEN, LAYERS, HEADS, KV_HEADS, VOCAB, SEQ)
    payload = bytearray()
    print("苔藓 GPT 逐块对账（块顺序 = run.c memory_map_weights L111-140）：")
    print("  块                      形状          float  字节区间")
    offset = len(header)
    for name, n, shape in BLOCKS:
        vals = rng.normal(0.0, 0.5, n).astype("<f4")
        payload += vals.tobytes()
        print(f"  {name:<24}{str(shape):<14}{n:>5}  [{offset}, {offset + 4 * n})")
        offset += 4 * n
    # RoPE 占位：引擎现场重算旋转角，从不读这两段（run.c L137-138 的 skip）
    t = np.arange(SEQ, dtype=np.float32)
    freqs_cos = np.cos(t * 1.0).astype("<f4")  # head_size=2 → 只有一个频率 theta=1
    freqs_sin = np.sin(t * 1.0).astype("<f4")
    payload += freqs_cos.tobytes() + freqs_sin.tobytes()
    print(f"  RoPE 占位（引擎不读）    2x4            8  [{offset}, {offset + 32})")
    offset += 32

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    moss_path = out / "moss.bin"
    tok_path = out / "tok_moss.bin"
    moss_path.write_bytes(header + bytes(payload))
    write_tokenizer(tok_path)

    # 写后自检：字节数必须与手推对账一致，否则格式写错了
    assert moss_path.stat().st_size == offset == 780, "moss.bin 字节数与对账不符"
    assert tok_path.stat().st_size == 75, "tok_moss.bin 字节数不符（4 + 6×(8+len) 逐条累加）"

    params = sum(n for _, n, _ in BLOCKS)
    print(f"参数 {params} + RoPE 占位 8 = {params + 8} 个 float × 4 字节 + 28 字节头 = {offset} 字节")
    print(f"已写 {out / 'moss.bin'}（{offset} 字节）和 {out / 'tok_moss.bin'}（75 字节，seed={args.seed}）")
    print('试跑：python run.py models/moss.bin -z models/tok_moss.bin -t 0 -n 4 -i ""')


if __name__ == "__main__":
    main()

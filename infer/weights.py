# -*- coding: utf-8 -*-
"""权重加载：把 .bin 里的裸 float32 数组按 run.c 的内存布局切成 torch 张量。

对照 run.c L111-140 memory_map_weights 的顺序逐段切片；
v1 头比 v0 大，切片起点不同，但权重排列顺序与 v0 完全一致
（export.py version1_export 的写入顺序与 legacy_export 相同，
只有 freqs_cos/freqs_sin 两段在 v1 里已经不写了——所以 run.c 里那两行 skip
只对 v0 有意义。实际上 run.c L137-138 对 v0 也只是跳过不读，
两种格式可以共用同一张“布局表”，只是跳过段在 v1 中长度为 0。）

注意：.bin 里的矩阵是行主序的 (out_features, in_features)，
即 run.c matmul（L217-229）里的 W(d, n)，PyTorch 里算 x @ W.T。
"""
import numpy as np
import torch

from .config import read_header


def _slice(mm, offset, numel, shape):
    """从 memmap 的 float32 视图上按元素数切片，返回 reshape 好的 torch 张量（只读）。"""
    t = torch.from_numpy(np.asarray(mm[offset:offset + numel]))
    return t.view(*shape)


def load_model(path: str, device: str = "cpu"):
    """加载 .bin，返回 (config, weights_dict, device)。

    weights_dict 的键名与 run.c TransformerWeights（L29-48）一一对应。
    """
    cfg, shared, header_bytes, _version = read_header(path)
    D, H, L = cfg.dim, cfg.hidden_dim, cfg.n_layers
    V, S = cfg.vocab_size, cfg.seq_len
    hs, kvd = cfg.head_size, cfg.kv_dim

    # float32 视图：头部按 int 存，直接从第 header_bytes//4 个 float 开始切片
    raw = np.memmap(path, dtype=np.float32, mode="r")
    off = header_bytes // 4

    w = {}
    # 1) token embedding（run.c L115-116）
    w["token_embedding_table"] = _slice(raw, off, V * D, (V, D)); off += V * D
    # 2) 每层 attention rmsnorm（L117-118）
    w["rms_att_weight"] = _slice(raw, off, L * D, (L, D)); off += L * D
    # 3) wq/wk/wv/wo（L119-126），注意 wo 的形状是 (head*hs, dim) = (dim, dim)
    w["wq"] = _slice(raw, off, L * D * D, (L, D, D)); off += L * D * D
    w["wk"] = _slice(raw, off, L * D * kvd, (L, kvd, D)); off += L * D * kvd
    w["wv"] = _slice(raw, off, L * D * kvd, (L, kvd, D)); off += L * D * kvd
    w["wo"] = _slice(raw, off, L * D * D, (L, D, D)); off += L * D * D
    # 4) 每层 ffn rmsnorm（L127-128）
    w["rms_ffn_weight"] = _slice(raw, off, L * D, (L, D)); off += L * D
    # 5) w1/w2/w3（L129-134）
    w["w1"] = _slice(raw, off, L * H * D, (L, H, D)); off += L * H * D
    w["w2"] = _slice(raw, off, L * D * H, (L, D, H)); off += L * D * H
    w["w3"] = _slice(raw, off, L * H * D, (L, H, D)); off += L * H * D
    # 6) final rmsnorm（L135-136）
    w["rms_final_weight"] = _slice(raw, off, D, (D,)); off += D
    # 7) v0 里跟着两段已废弃的 RoPE 频率表（run.c L137-138 只是跳过不读）；v1 没有这两段。
    #    用“跳过/不跳过后剩余量是否恰好等于 wcls 大小（或 0）”来判定当前是哪种布局。
    rest = raw.size - off
    expected_wcls = 0 if shared else V * D
    skip = 2 * (S * hs // 2)  # freqs_cos + freqs_sin 各 S*hs/2 个 float（export.py L117-119）
    if rest == expected_wcls:
        pass                      # v1：没有频率表
    elif rest - skip == expected_wcls:
        off += skip               # v0：跳过两段废弃频率表
    else:
        raise ValueError(f"文件大小与布局不匹配：rest={rest}, shared={shared}")
    # 8) classifier（L139：shared 时直接指向 token embedding）
    w["wcls"] = w["token_embedding_table"] if shared else _slice(raw, off, V * D, (V, D))

    # 与 C 不同，torch 里做矩阵乘时需要 (d_out, d_in) 转置后右乘；
    # 这里直接存原布局，forward 里用 x @ W.T。
    return cfg, w, device

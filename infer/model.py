# -*- coding: utf-8 -*-
"""模型前向：把 run.c forward()（L231-362）逐段翻成 PyTorch。

对应关系（都是 run.c 行号）：
  - rmsnorm            L182-195
  - softmax            L197-215（max 减除 + exp + 归一化）
  - matmul             L217-229（W (d,n) @ x (n,)，行主序）
  - RoPE               L265-279（相邻配对旋转，freq = 10000^(-2j/head_size)）
  - 多头注意力 + KV 缓存  L254-319（k/v 直接写进缓存，GQA 用 h//kv_mul 取共享 kv）
  - SwiGLU FFN         L329-353（silu(w1 x) * w3 x，再 w2）
  - 最终 rmsnorm + classifier  L356-361

设计选择：保持 run.c 的「一次喂一个 token、一个位置」的接口（token, pos），
KV 缓存张量 (n_layers, seq_len, kv_dim) 与 C 的 key_cache/value_cache 布局一致，
这样书里能一行行对照讲解数据流。
"""
import torch

from .config import Config


def rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """run.c L182-195：ss = mean(x²) + 1e-5；o = weight * rsqrt(ss) * x。"""
    ss = x.float().pow(2).mean()
    ss = ss + 1e-5
    ss = 1.0 / torch.sqrt(ss)
    return weight * (ss * x)


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """run.c L197-215 的直接翻译：减最大值防溢出，再 exp、归一化。"""
    x = x - x.max(dim=dim, keepdim=True).values
    e = torch.exp(x)
    return e / e.sum(dim=dim, keepdim=True)


class Llama2CModel:
    """单 token 前向 + KV 缓存；权重来自 infer.weights.load_model。"""

    def __init__(self, cfg: Config, w: dict, device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        self.w = {k: v.to(device).float() for k, v in w.items()}
        hs, kvd = cfg.head_size, cfg.kv_dim
        # KV 缓存：与 run.c L86-87 同布局 (layer, seq_len, kv_dim)
        self.key_cache = torch.zeros(cfg.n_layers, cfg.seq_len, kvd, device=device)
        self.value_cache = torch.zeros(cfg.n_layers, cfg.seq_len, kvd, device=device)
        # GQA：q 头 h 使用第 h//kv_mul 个 kv 头（run.c L292 的 (h / kv_mul)）
        q_to_kv = torch.arange(cfg.n_heads) // cfg.kv_mul
        self.q_to_kv = q_to_kv.to(device)  # (n_heads,)
        # RoPE 频率：pair j 的 freq = 10000^(-2j/head_size)（run.c L266-267）
        # q 覆盖全部 dim（每 head hs/2 对），k 只覆盖 kv_dim
        self.freqs_q = 1.0 / (10000 ** (torch.arange(0, hs, 2, device=device).float() / hs)
                              ).repeat(cfg.n_heads)          # (dim/2,)
        self.freqs_k = 1.0 / (10000 ** (torch.arange(0, hs, 2, device=device).float() / hs)
                              ).repeat(cfg.n_kv_heads)       # (kv_dim/2,)

    def _rope_(self, vec: torch.Tensor, freqs: torch.Tensor, pos: int) -> None:
        """原地做 RoPE（run.c L274-277）：
        [v0, v1] -> [v0*cos - v1*sin, v0*sin + v1*cos]，配对是相邻的 (2j, 2j+1)。
        注意：v0/v1 必须先 clone 再写回——v[:,0] 是步长为 2 的视图，
        直接写第一列会让第二列的公式读到新值（C 里是先读入局部变量）。"""
        v = vec.view(-1, 2)
        angle = pos * freqs
        fcr = torch.cos(angle)
        fci = torch.sin(angle)
        v0 = v[:, 0].clone()
        v1 = v[:, 1].clone()
        v[:, 0] = v0 * fcr - v1 * fci
        v[:, 1] = v0 * fci + v1 * fcr

    @torch.no_grad()
    def forward(self, token: int, pos: int) -> torch.Tensor:
        cfg, w = self.cfg, self.w
        hs, kv_mul = cfg.head_size, cfg.kv_mul
        n_heads, n_kv = cfg.n_heads, cfg.n_kv_heads

        # token embedding：直接取第 token 行（run.c L245-246）
        x = w["token_embedding_table"][token].clone()

        for l in range(cfg.n_layers):
            # --- attention 部分 ---
            xb = rmsnorm(x, w["rms_att_weight"][l])
            q = xb @ w["wq"][l].T                       # (dim,)
            k = xb @ w["wk"][l].T                       # (kv_dim,)
            v = xb @ w["wv"][l].T                       # (kv_dim,)
            # k/v 写入缓存当前位置（run.c L254-257：k/v 指向缓存槽位）
            self.key_cache[l, pos] = k
            self.value_cache[l, pos] = v
            # RoPE：q 全量旋转；k 直接在缓存槽位上原地旋转（run.c L265-279：
            # rotn=2 表示 q、k 都转，v 不转；配对是相邻 (2j, 2j+1)）
            self._rope_(q, self.freqs_q, pos)
            self._rope_(self.key_cache[l, pos], self.freqs_k, pos)

            # 多头注意力：q (n_heads, hs)；keys/values 从缓存取前 pos+1 个位置
            qh = q.view(n_heads, hs)
            keys = self.key_cache[l, : pos + 1].view(pos + 1, n_kv, hs)
            values = self.value_cache[l, : pos + 1].view(pos + 1, n_kv, hs)
            # GQA 头共享：把每个 q 头映射到它用的 kv 头（run.c L292 h/kv_mul）
            keys_h = keys[:, self.q_to_kv]     # (pos+1, n_heads, hs)
            values_h = values[:, self.q_to_kv]
            # 分数 = q·k / sqrt(head_size)（run.c L296-298）
            att = torch.einsum("hd,thd->ht", qh, keys_h) / (hs ** 0.5)
            att = softmax(att, dim=-1)          # 只在 0..pos 上归一化（run.c L304）
            xb = torch.einsum("ht,thd->hd", att, values_h).reshape(cfg.dim)
            # 输出投影 + 残差（run.c L321-327）
            x = x + xb @ w["wo"][l].T

            # --- ffn 部分 ---
            xb = rmsnorm(x, w["rms_ffn_weight"][l])
            hb = xb @ w["w1"][l].T              # (hidden_dim,)
            hb2 = xb @ w["w3"][l].T             # (hidden_dim,)
            # SwiGLU：silu(hb) * hb2，silu(x)=x*sigmoid(x)（run.c L337-345）
            hb = hb * torch.sigmoid(hb) * hb2
            x = x + hb @ w["w2"][l].T           # 残差（run.c L348-353）

        # 最终 rmsnorm + classifier（run.c L356-360）
        x = rmsnorm(x, w["rms_final_weight"])
        logits = x @ w["wcls"].T                # (vocab_size,)
        return logits

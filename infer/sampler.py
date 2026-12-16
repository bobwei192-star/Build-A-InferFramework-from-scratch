# -*- coding: utf-8 -*-
"""Sampler：与 run.c L577-714 逐行对应的采样器。

关键点：
  - 随机源是 xorshift64（run.c random_u32 L680-686），
    random_f32 = (u32 >> 8) / 2**24（L687-689）——我们用 Python 整数精确复刻，
    保证同 seed 下 coin 序列与 C 一致；
  - temperature == 0 → 纯 argmax（run.c L694-696）；
  - 否则 logits /= temperature → softmax → 抛硬币；
    topp<=0 或 >=1 走全分布采样（sample_mult），否则 top-p（sample_topp）；
  - top-p 的实现细节（L624-665）：先按 cutoff=(1-topp)/(n-1) 粗筛候选，
    降序排序，累加超过 topp 的位置截断，再在截断集合里按 CDF 采样。

边界说明：C 里 softmax/累加都是 float32，Python 侧用 numpy float32 对齐；
浮点求和顺序与 C 逐元素累加一致（cumsum 是顺序累加），但 exp 的最后一位
可能有 ulp 级差异，极端情况下（概率接近并列）采样结果可能与 C 不同——
这在书里作为边界单独说明。
"""
import numpy as np


class Sampler:
    def __init__(self, vocab_size: int, temperature: float, topp: float, rng_seed: int):
        self.vocab_size = vocab_size
        self.temperature = temperature
        self.topp = topp
        # 与 C 的 unsigned long long 状态一致，运算时始终截断到 64 位
        self.rng_state = rng_seed & 0xFFFFFFFFFFFFFFFF

    # ---- xorshift64 随机数（run.c L680-689）----

    def random_u32(self) -> int:
        s = self.rng_state
        s ^= (s >> 12)
        s ^= (s << 25) & 0xFFFFFFFFFFFFFFFF
        s ^= (s >> 27)
        self.rng_state = s
        return ((s * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF) >> 32

    def random_f32(self) -> float:
        return (self.random_u32() >> 8) / 16777216.0

    # ---- 三种采样路径 ----

    @staticmethod
    def sample_argmax(probabilities: np.ndarray) -> int:
        # run.c L590-601：取最大概率的下标（并列时取先出现的）
        return int(np.argmax(probabilities))

    @staticmethod
    def sample_mult(probabilities: np.ndarray, coin: float) -> int:
        # run.c L603-614：沿 CDF 走，coin < cdf 的位置即为采样结果。
        # np.cumsum(float32) 与 C 的顺序累加等价；searchsorted(side='right')
        # 给出的正是第一个 cdf[i] > coin 的下标（相等时跳过，与 C 的严格小于一致）。
        cdf = np.cumsum(probabilities, dtype=np.float32)
        i = int(np.searchsorted(cdf, np.float32(coin), side="right"))
        return min(i, len(probabilities) - 1)  # 舍入误差兜底

    def sample_topp(self, probabilities: np.ndarray, coin: float) -> int:
        # run.c L624-665
        n = len(probabilities)
        cutoff = (1.0 - self.topp) / (n - 1)
        candidates = np.where(probabilities >= cutoff)[0]
        order = np.argsort(-probabilities[candidates], kind="stable")
        idx = candidates[order]                      # 概率降序
        probs = probabilities[idx]
        # 截断：累加概率首次 > topp 的位置（run.c L645-653，严格大于）
        cum = np.cumsum(probs, dtype=np.float32)
        over = np.searchsorted(cum, np.float32(self.topp), side="right")
        last = min(int(over), len(idx) - 1)          # 舍入误差兜底：全保留
        # 在截断集合里按 CDF 采样（run.c L655-664）
        r = np.float32(coin) * cum[last]
        cdf = np.cumsum(probs[: last + 1], dtype=np.float32)
        i = int(np.searchsorted(cdf, r, side="right"))
        return int(idx[min(i, last)])

    def sample(self, logits: np.ndarray) -> int:
        """入口：logits (vocab_size,) float32 numpy 数组（run.c L691-714）。"""
        logits = logits.astype(np.float32, copy=True)
        if self.temperature == 0.0:
            return self.sample_argmax(logits)
        logits /= np.float32(self.temperature)
        # softmax（run.c L197-215）
        logits -= logits.max()
        e = np.exp(logits)
        probabilities = e / e.sum()
        coin = self.random_f32()
        if self.topp <= 0 or self.topp >= 1:
            return self.sample_mult(probabilities, coin)
        return self.sample_topp(probabilities, coin)

# -*- coding: utf-8 -*-
"""引擎：把 Config/权重/tokenizer/sampler 组装成可推理的 Transformer，
generate 与 chat 两个循环逐行对应 run.c L729-884。

generate（run.c L729-783）：
  encode(prompt, bos=1, eos=0) → 从 prompt 第一个 token 起步；
  每步 forward(token, pos) 得 logits；还在 prompt 里就直接取下一个 prompt token，
  否则采样；next==1（BOS）提前终止；每步把 token 解码打印。

chat（run.c L802-884）：
  按 Llama 2 Chat 模板渲染轮次（system 模板 / user 模板，L845-849），
  EOS(=2) 结束助手回合、交还用户（L867），助手回合内边生成边打印。
"""
import sys
import time

import numpy as np
import torch

from .config import Config
from .model import Llama2CModel
from .tokenizer import BOS_TOKEN_ID, EOS_TOKEN_ID, Tokenizer
from .sampler import Sampler

# Llama 2 Chat 的对话模板（run.c L845-849 的字符串原文）
SYSTEM_TEMPLATE = "[INST] <<SYS>>\n{}\n<</SYS>>\n\n{} [/INST]"
USER_TEMPLATE = "[INST] {} [/INST]"


class Transformer:
    """对应 run.c 的 Transformer 结构体（L67-75）：config + weights + model 状态。"""

    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        from .weights import load_model  # 延迟导入避免循环依赖
        self.config, weights, device = load_model(checkpoint_path, device)
        self.model = Llama2CModel(self.config, weights, device)

    def forward(self, token: int, pos: int) -> np.ndarray:
        """单步前向，返回 float32 numpy logits（给 numpy 采样器用）。"""
        logits = self.model.forward(token, pos)
        return logits.cpu().numpy()


def safe_print(piece: bytes) -> None:
    """run.c safe_printf（L431-443）：单字节片段若是不可打印控制字符就跳过。"""
    if not piece:
        return
    if len(piece) == 1:
        b = piece[0]
        # isprint/isspace 的 ASCII 近似：0x20~0x7E 可打印，\t\n\r\f\v 空白
        if not (0x20 <= b <= 0x7E or b in (9, 10, 11, 12, 13)):
            return
    sys.stdout.write(piece.decode("utf-8", errors="replace"))
    sys.stdout.flush()


def generate(transformer: Transformer, tokenizer: Tokenizer, sampler: Sampler,
             prompt: str | None, steps: int) -> None:
    """对照 run.c generate（L729-783）。"""
    prompt = prompt or ""
    prompt_tokens = tokenizer.encode(prompt, bos=True, eos=False)
    if len(prompt_tokens) < 1:
        raise ValueError("something is wrong, expected at least 1 prompt token")

    start = 0
    token = prompt_tokens[0]   # 从 prompt 第一个 token 起步（L745）
    pos = 0
    while pos < steps:
        logits = transformer.forward(token, pos)
        if pos < len(prompt_tokens) - 1:
            # 还在处理 prompt：直接吃下一个 prompt token（L753-755）
            next_token = prompt_tokens[pos + 1]
        else:
            next_token = sampler.sample(logits)
        pos += 1
        if next_token == BOS_TOKEN_ID:  # BOS 表示序列边界（L762-763）
            break
        piece = tokenizer.decode_bytes(token, next_token)
        safe_print(piece)
        token = next_token
        if start == 0:
            start = time.time() * 1000  # 首步之后才开始计时（L771-772）
    print()
    if pos > 1:
        end = time.time() * 1000
        print(f"achieved tok/s: {(pos - 1) / (end - start) * 1000:.6f}", file=sys.stderr)


def chat(transformer: Transformer, tokenizer: Tokenizer, sampler: Sampler,
         cli_user_prompt: str | None, cli_system_prompt: str | None, steps: int) -> None:
    """对照 run.c chat（L802-884）。"""
    user_turn = True
    next_token = None
    token = None
    pos = 0
    user_idx = 0
    prompt_tokens = []
    while pos < steps:
        if user_turn:
            # 第 0 步读（可选）system prompt（L823-834）
            if pos == 0 and cli_system_prompt is not None:
                system_prompt = cli_system_prompt
            elif pos == 0:
                system_prompt = input("Enter system prompt (optional): ")
            else:
                system_prompt = ""
            if pos == 0 and cli_user_prompt is not None:
                user_prompt = cli_user_prompt
            else:
                user_prompt = input("User: ")
            # 渲染成 Llama 2 Chat 模板（L843-850）
            if pos == 0 and system_prompt:
                rendered = SYSTEM_TEMPLATE.format(system_prompt, user_prompt)
            else:
                rendered = USER_TEMPLATE.format(user_prompt)
            prompt_tokens = tokenizer.encode(rendered, bos=True, eos=False)
            user_idx = 0
            user_turn = False
            print("Assistant: ", end="")
        # 决定喂给模型的 token（L858-865）
        if user_idx < len(prompt_tokens):
            token = prompt_tokens[user_idx]
            user_idx += 1
        else:
            token = next_token
        if token == EOS_TOKEN_ID:  # EOS 结束助手回合（L867）
            user_turn = True
        logits = transformer.forward(token, pos)
        next_token = sampler.sample(logits)
        pos += 1
        if user_idx >= len(prompt_tokens) and next_token != EOS_TOKEN_ID:
            piece = tokenizer.decode_bytes(token, next_token)
            safe_print(piece)
        if next_token == EOS_TOKEN_ID:
            print()
    print()

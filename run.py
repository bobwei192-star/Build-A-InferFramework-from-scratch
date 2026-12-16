#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run.py —— 命令行入口，参数与 run.c main()（L891-965）一一对应。

用法（与 C 版完全同形）：
    python run.py stories15M.bin -n 256 -i "Once upon a time"
    python run.py stories15M.bin -t 0.0 -n 64          # 贪心解码，结果可复现
    python run.py stories15M.bin -m chat -i "你叫什么？"
    python run.py stories15M.bin --device cuda          # ROCm/CUDA GPU（可选）

参数：
  -t <float>  temperature，默认 1.0（0 = 贪心确定性）
  -p <float>  top-p，默认 0.9
  -s <int>    随机种子，默认取当前时间
  -n <int>    生成步数，默认 256；0 = 用满 seq_len
  -i <string> 输入 prompt
  -z <string> tokenizer 路径，默认 tokenizer.bin
  -m <string> generate|chat，默认 generate
  -y <string> chat 模式的 system prompt
  --device    cpu（默认）或 cuda（torch 的 ROCm/CUDA 后端）
"""
import argparse
import sys
import time

from infer.config import Config
from infer.engine import Transformer, chat, generate
from infer.sampler import Sampler
from infer.tokenizer import Tokenizer


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Inference for Llama-2 Transformer model in pure PyTorch "
                    "(llama2.c run.c 的 Python 重实现)",
        epilog="示例：python run.py stories15M.bin -n 256 -i \"Once upon a time\"",
    )
    ap.add_argument("checkpoint", help="模型 .bin 文件路径")
    ap.add_argument("-t", "--temperature", type=float, default=1.0,
                    help="temperature in [0,inf], default 1.0")
    ap.add_argument("-p", "--topp", type=float, default=0.9,
                    help="top-p (nucleus) sampling in [0,1], default 0.9")
    ap.add_argument("-s", "--seed", type=int, default=0,
                    help="random seed, default time(NULL)")
    ap.add_argument("-n", "--steps", type=int, default=256,
                    help="number of steps, default 256, 0 = max_seq_len")
    ap.add_argument("-i", "--prompt", type=str, default=None, help="input prompt")
    ap.add_argument("-z", "--tokenizer", type=str, default="tokenizer.bin",
                    help="tokenizer.bin 路径")
    ap.add_argument("-m", "--mode", choices=["generate", "chat"], default="generate",
                    help="mode: generate|chat")
    ap.add_argument("-y", "--system-prompt", type=str, default=None,
                    help="(chat 模式) system prompt")
    ap.add_argument("--device", type=str, default="cpu",
                    help="cpu | cuda（ROCm/CUDA），default cpu")
    args = ap.parse_args()

    # 与 run.c L938-942 相同的参数校验
    rng_seed = args.seed if args.seed > 0 else int(time.time())
    temperature = max(args.temperature, 0.0)
    topp = args.topp if 0.0 <= args.topp <= 1.0 else 0.9
    steps = max(args.steps, 0)

    transformer = Transformer(args.checkpoint, device=args.device)
    if steps == 0 or steps > transformer.config.seq_len:
        steps = transformer.config.seq_len  # run.c L947

    tokenizer = Tokenizer(args.tokenizer, transformer.config.vocab_size)
    sampler = Sampler(transformer.config.vocab_size, temperature, topp, rng_seed)

    if args.mode == "generate":
        generate(transformer, tokenizer, sampler, args.prompt, steps)
    else:
        chat(transformer, tokenizer, sampler, args.prompt, args.system_prompt, steps)


if __name__ == "__main__":
    main()

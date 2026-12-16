# -*- coding: utf-8 -*-
"""Build A InferFramework from scratch —— llama2.c run.c 的 PyTorch 重实现。

模块一览：
  config    .bin 文件头解析（v0/v1）
  weights   按 run.c 内存布局切片权重
  tokenizer tokenizer.bin 的 encode/decode
  model     单 token 前向 + KV 缓存
  sampler   贪心/全分布/top-p 采样（xorshift64 随机源）
  engine    generate / chat 主循环
"""
from .config import Config, read_header
from .engine import Transformer, chat, generate
from .sampler import Sampler
from .tokenizer import Tokenizer

__all__ = ["Config", "read_header", "Transformer", "chat", "generate", "Sampler", "Tokenizer"]

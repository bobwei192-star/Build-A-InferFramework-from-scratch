#!/usr/bin/env bash
# 下载本仓库需要的模型权重和分词器。
#
# 来源都是 karpathy 官方镜像站 hf-mirror.com（Hugging Face 的国内直连镜像）：
#   - stories260K.bin / tok512.bin : hf-mirror.com/karpathy/tinyllamas 下的
#     stories260K/ 子目录（注意：260K 的三个文件都在子目录里，根目录没有）
#   - stories15M.bin               : hf-mirror.com/karpathy/tinyllamas 根目录
#   - tokenizer.bin                : 32000 词表的 Llama-2 分词器，
#     stories15M.bin 的头里写的 vocab_size=32000 指的就是它。
#     stories260K 用的 tok512.bin 是 512 词表的精简版，两者不要混用——
#     用错会直接报 "failed read"（词表条数对不上）。
#
# 下载工具用 aria2c -x16（16 连接直链加速），不用任何 SDK。
set -euo pipefail

MODELS_DIR="$(cd "$(dirname "$0")/.." && pwd)/models"
mkdir -p "$MODELS_DIR"
cd "$MODELS_DIR"

BASE="https://hf-mirror.com/karpathy/tinyllamas/resolve/main"

# (url, 目标文件名)
FILES=(
  "$BASE/stories260K/stories260K.bin|stories260K.bin"
  "$BASE/stories260K/tok512.bin|tok512.bin"
  "$BASE/stories15M.bin|stories15M.bin"
)

for entry in "${FILES[@]}"; do
  url="${entry%%|*}"
  name="${entry##*|}"
  if [ -s "$name" ] && [ ! -f "$name.aria2" ]; then
    echo "已有 $name（非空且无未完成的 .aria2 断点文件），跳过"
    continue
  fi
  echo "下载 $name ..."
  aria2c -x16 -s16 --file-allocation=none -o "$name" "$url"
done

# tokenizer.bin（32000 词表）来自官方 llama2.c 仓库，它被 git 跟踪在
# karpathy/llama2.c 的 master 分支里（git ls-files 可查，2026-12-16 验证
# raw URL 返回 200）。优先用旁边已 clone 的 llama2.c，没有就走 raw URL。
# 注意：hf-mirror.com/karpathy/llama2.c 的 HF 路径是 404（2026-12-16 实测），
# 不要用。
if [ ! -s tokenizer.bin ]; then
  if [ -s "$MODELS_DIR/../llama2.c/tokenizer.bin" ]; then
    echo "从本机 ../llama2.c/tokenizer.bin 复制（32000 词表，stories15M 用）"
    cp "$MODELS_DIR/../llama2.c/tokenizer.bin" tokenizer.bin
  else
    echo "从 GitHub raw 下载 tokenizer.bin（32000 词表，stories15M 用）..."
    aria2c --file-allocation=none -o tokenizer.bin \
      "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin"
  fi
fi

echo "---- 下载结果 ----"
ls -l "$MODELS_DIR"

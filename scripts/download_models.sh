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
#
# 关于代理（2026-12-20 实测）：
#   aria2 只认 http:// https:// ftp:// 前缀的代理环境变量。env 里的
#   all_proxy=socks://... 会让它报 "unrecognized proxy format"，然后把代理
#   丢掉、一声不吭地走直连——而 hf-mirror 的最终文件源 cas-bridge.xethub.hf.co
#   国内直连经常卡在 0B/s。所以本脚本把 socks 系代理从 aria2 的环境里摘掉，
#   并给 aria2 加上断线/无数据超时；直连失败时会打印补救办法（换 http://
#   前缀的代理重跑，断点续传不用从头下）。
set -euo pipefail

MODELS_DIR="$(cd "$(dirname "$0")/.." && pwd)/models"
mkdir -p "$MODELS_DIR"
cd "$MODELS_DIR"

BASE="https://hf-mirror.com/karpathy/tinyllamas/resolve/main"

# 把 socks 系代理从 aria2 的环境里摘掉：aria2 解析不了它们（报 unrecognized
# proxy format 后直接丢弃），留着只会让"以为挂了代理实际在裸连"。
for var in all_proxy ALL_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY; do
  case "${!var:-}" in
    socks://*|socks4://*|socks5://*)
      echo "提示：环境变量 $var 是 socks 代理（${!var}），aria2 只认 http:// 前缀，本次忽略它、走直连。"
      unset "$var"
      ;;
  esac
done

# -c 断点续传；connect-timeout/timeout 让"连不上/连上但没数据"在 30 秒内
# 暴露并重试，而不是卡在 0B/s 假装还在下。
ARIA2=(aria2c -c -x16 -s16 --file-allocation=none
       --connect-timeout=15 --timeout=30 --max-tries=3 --retry-wait=3)

# 下载 <文件名> <url>：aria2 主力（16 连接），失败时退回 curl 再试同一 URL。
# 为什么要 curl 兜底（2026-12-20 实测）：aria2 的 TLS 实现（GnuTLS）走某些
# 代理时握手必挂（raw.githubusercontent.com 经 Clash Verge 的 mixed 端口，
# aria2 报 "SSL/TLS handshake failure"，同环境 curl 正常）。
# curl 侧的 --speed-limit/--speed-time = 若 30 秒平均速度低于 1KB/s 就断开，
# 用来把"连上了但不出数据"的假下载变成明确的失败，而不是无限等待。
download() {
  local name="$1" url="$2"
  if [ -s "$name" ] && [ ! -f "$name.aria2" ]; then
    echo "已有 $name（非空且无未完成的 .aria2 断点文件），跳过"
    return 0
  fi
  echo "下载 $name ..."
  if "${ARIA2[@]}" -o "$name" "$url"; then
    return 0
  fi
  echo "aria2 失败，退回 curl 重试同一 URL ..."
  rm -f "$name" "$name.aria2"
  if curl -fL --retry 3 --retry-delay 3 --connect-timeout 15 \
        --speed-limit 1024 --speed-time 30 -o "$name" "$url"; then
    return 0
  fi
  cat <<'EOF'

下载失败（aria2 与 curl 都试过了）。两个最常见的原因（2026-12-20 实测定位）：

1. 裸连卡 0B/s：hf-mirror 会把文件 302 到最终源 cas-bridge.xethub.hf.co，
   这个源国内直连经常连上但不出数据。如果你在用 Clash 类代理，用它同时收
   HTTP 的 mixed 端口、加 http:// 前缀写给下载工具，再重跑本脚本
   （已下的部分不浪费：aria2 靠 .aria2 断点文件续传，curl 靠文件大小续传）：

     export http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897

   （7897 是 Clash Verge 的默认 mixed 端口，换成你自己查到的端口）

2. 代理变量是 socks:// 前缀：aria2 不认这个格式（运行开头有提示），需要
   按 1 的写法换成 http:// 前缀。
EOF
    exit 1
}

download stories260K.bin "$BASE/stories260K/stories260K.bin"
download tok512.bin     "$BASE/stories260K/tok512.bin"
download stories15M.bin "$BASE/stories15M.bin"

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
    download tokenizer.bin \
      "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin"
  fi
fi

echo "---- 下载结果 ----"
ls -l "$MODELS_DIR"

#!/bin/bash
# Download the files the app needs.   bash app/download_models.sh [depth|sgg-atd|m-range]
set -e
cd "$(dirname "$0")/.."
want=${1:-all}
get() { [ -s "$2" ] && echo "have $2" && return; mkdir -p "$(dirname "$2")"; echo "$2"; curl -fL --retry 5 -C - -o "$2.part" "$1"; mv "$2.part" "$2"; }

if [ "$want" = all ] || [ "$want" = depth ]; then
  gpt=https://huggingface.co/openai-community/gpt2-xl/resolve/15ea56dee5df4983c59b2538573817e1667135e2
  lens=https://huggingface.co/spaces/AlignmentResearch/tuned-lens/resolve/1ac7285852a22309f571c2555efc37375d0c4cda/lens/gpt2-xl
  for f in config.json merges.txt vocab.json tokenizer.json tokenizer_config.json model.safetensors; do
    get "$gpt/$f" "depth/models/gpt2-xl/$f"
  done
  get "$lens/params.pt" depth/models/lens-gpt2-xl/params.pt
fi

if [ "$want" = all ] || [ "$want" = sgg-atd ]; then
  bin=baselines/sgg-atd/models/cc.en.300.bin
  if [ ! -s "$bin" ]; then
    get https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.en.300.bin.gz "$bin.gz"
    gunzip "$bin.gz"
  fi
fi

if [ "$want" = all ] || [ "$want" = m-range ]; then
  proxy=baselines/mrange/data/models/Llama-3.2-1B
  for file in config.json model.safetensors tokenizer.json tokenizer_config.json; do
    if [ ! -s "$proxy/$file" ]; then
      python="$PWD/.venv/bin/python"
      [ -x "$python" ] || python=$(command -v python3)
      if ! (cd baselines/mrange && "$python" fetch_proxy.py Llama-3.2-1B); then
        echo "Check access to meta-llama/Llama-3.2-1B and run .venv/bin/hf auth login." >&2
        [ "$want" = all ] || exit 1
      fi
      break
    fi
  done
fi
echo done

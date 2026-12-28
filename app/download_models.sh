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
  # Copy of meta-llama/Llama-3.2-1B that needs no account; model.safetensors has the same SHA-256 as Meta's file.
  # Downloading it means accepting the Llama 3.2 Community License (baselines/mrange/licenses/Llama-3.2-1B).
  llama=https://huggingface.co/unsloth/Llama-3.2-1B/resolve/9535bd9b1d1dea6acafbdc4813b728796aeb28da
  proxy=baselines/mrange/data/models/Llama-3.2-1B
  for f in config.json tokenizer.json tokenizer_config.json model.safetensors; do
    get "$llama/$f" "$proxy/$f"
  done
  echo "68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a  $proxy/model.safetensors" | shasum -a 256 -c -
fi
echo done

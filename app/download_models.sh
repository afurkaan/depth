#!/bin/bash
# Download the files the app needs. They stay out of git.   bash app/download_models.sh [depth|sgg-atd|m-range]
# Only for the experiments in depth/ and baselines/binoculars, not for the app:         bash app/download_models.sh [gpt2|llama2-base]
set -e
cd "$(dirname "$0")/.."
want=${1:-all}
HF=https://huggingface.co
get() { [ -s "$2" ] && echo "have $2" && return; mkdir -p "$(dirname "$2")"; echo "$2"; curl -fL --retry 5 -C - -o "$2.part" "$1"; mv "$2.part" "$2"; }
files() { local from=$1 to=$2; shift 2; for f in "$@"; do get "$from/$f" "$to/$f"; done; }
llama2="config.json generation_config.json LICENSE.txt special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json"
weights="model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors"
lens=$HF/spaces/AlignmentResearch/tuned-lens/resolve/1ac7285852a22309f571c2555efc37375d0c4cda/lens

if [ "$want" = all ] || [ "$want" = depth ]; then
  # Copy of meta-llama/Llama-2-7b-chat-hf that needs no account. Downloading it means accepting the Llama 2 licence (LICENSE.txt).
  chat=depth/models/llama2-chat packed=depth/models/llama2-chat-nf4/model.safetensors
  from=$HF/NousResearch/Llama-2-7b-chat-hf/resolve/351844e75ed0bcbbe3f10671b3c808d2b83894ee
  files $from $chat $llama2
  get $lens/meta-llama/Llama-2-7b-chat-hf/params.pt depth/models/lens-llama2-chat/params.pt
  if command -v nvidia-smi > /dev/null; then
    files $from $chat $weights
  elif [ ! -s "$packed" ]; then
    files $from $chat $weights
    .venv/bin/python -m depth.nf4          # 13.5 GB -> 4 GB
    echo "$chat/model-0000*.safetensors (13.5 GB) are no longer needed by the app and can be deleted."
  fi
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
  proxy=baselines/mrange/data/models/Llama-3.2-1B
  files $HF/unsloth/Llama-3.2-1B/resolve/9535bd9b1d1dea6acafbdc4813b728796aeb28da $proxy config.json tokenizer.json tokenizer_config.json model.safetensors
  echo "68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a  $proxy/model.safetensors" | shasum -a 256 -c -
fi

if [ "$want" = gpt2 ]; then
  files $HF/openai-community/gpt2-xl/resolve/15ea56dee5df4983c59b2538573817e1667135e2 depth/models/gpt2-xl \
    config.json merges.txt vocab.json tokenizer.json tokenizer_config.json model.safetensors
  get $lens/gpt2-xl/params.pt depth/models/lens-gpt2-xl/params.pt
fi
if [ "$want" = llama2-base ]; then
  files $HF/NousResearch/Llama-2-7b-hf/resolve/8efe6c9b93655b934e27bd9981e3ec13e55aee9d depth/models/llama2 $llama2 $weights
fi
echo done

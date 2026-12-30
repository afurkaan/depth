#!/bin/bash
# Download the files the app needs. They stay out of git.
#
#   bash app/download_models.sh                 what a laptop runs: depth, sgg-atd, m-range (17 GB)
#   bash app/download_models.sh <part> [...]    one or more parts
#
#   depth          GPT-2-XL and its tuned lens, 7 GB
#   sgg-atd        fastText vectors, 7 GB (4.5 GB to download)
#   m-range        Llama-3.2-1B, 2.5 GB
#   m-range-qwen   Qwen2.5-1.5B, 3 GB        M-RangeDetector on another language model
#   m-range-3b     Llama-3.2-3B, 6.5 GB      the same
#   llama2         Llama-2-7B-chat and its tuned lens, Llama-2-7B, 27 GB. For DEPTH on Llama-2, Binoculars and the combined
#                  verdicts. NVIDIA card with 11 GB (12 GB for Binoculars, or a second card)
#   magret         GGUF files of the four models that rewrite texts, 25 GB. NVIDIA card with 11 GB and llama.cpp
#   seqxgpt        the same four models for SeqXGPT, 60 GB
#
# Downloading Llama models means accepting their licences (baselines/mrange/licenses/; LICENSE.txt in depth/models/llama2).
set -e
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- depth sgg-atd m-range
HF=https://huggingface.co
get() { [ -s "$2" ] && echo "have $2" && return; mkdir -p "$(dirname "$2")"; echo "$2"; curl -fL --retry 5 -C - -o "$2.part" "$1"; mv "$2.part" "$2"; }
check() { echo "$1  $2" | shasum -a 256 -c -; }                      # stops here if the file is not the expected one
files() { local from=$1 to=$2; shift 2; for f in "$@"; do get "$from/$f" "$to/$f"; done; }
cached() { "${PYTHON:-.venv/bin/python}" -c 'import sys; from huggingface_hub import hf_hub_download, snapshot_download
repo, revision, *names = sys.argv[1:]
for n in names: print(hf_hub_download(repo, n, revision=revision))
if not names: print(snapshot_download(repo, revision=revision, ignore_patterns=["*.bin", "*.pth", "*.gguf"]))' "$@"; }      # into the Hugging Face cache

for want in "$@"; do case "$want" in
depth)
  files $HF/openai-community/gpt2-xl/resolve/15ea56dee5df4983c59b2538573817e1667135e2 depth/models/gpt2-xl \
    config.json merges.txt vocab.json tokenizer.json tokenizer_config.json model.safetensors
  get $HF/spaces/AlignmentResearch/tuned-lens/resolve/1ac7285852a22309f571c2555efc37375d0c4cda/lens/gpt2-xl/params.pt depth/models/lens-gpt2-xl/params.pt ;;
sgg-atd)
  bin=baselines/sgg-atd/models/cc.en.300.bin
  if [ ! -s "$bin" ]; then
    get https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.en.300.bin.gz "$bin.gz"
    gunzip "$bin.gz"
  fi ;;
m-range)
  # Copy of meta-llama/Llama-3.2-1B that needs no account; model.safetensors has the same SHA-256 as Meta's file.
  proxy=baselines/mrange/data/models/Llama-3.2-1B
  files $HF/unsloth/Llama-3.2-1B/resolve/9535bd9b1d1dea6acafbdc4813b728796aeb28da $proxy config.json tokenizer.json tokenizer_config.json model.safetensors
  check 68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a $proxy/model.safetensors ;;
m-range-qwen)
  proxy=baselines/mrange/data/models/Qwen2.5-1.5B
  files $HF/Qwen/Qwen2.5-1.5B/resolve/8faed761d45a263340a0528343f099c05c9a4323 $proxy config.json merges.txt vocab.json tokenizer.json tokenizer_config.json model.safetensors
  check a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796 $proxy/model.safetensors ;;
m-range-3b)
  # Copy of meta-llama/Llama-3.2-3B; both weight files are identical to Meta's.
  proxy=baselines/mrange/data/models/Llama-3.2-3B
  files $HF/unsloth/Llama-3.2-3B/resolve/d4446454d87d51aa42e1fb174f25acc5f8762331 $proxy config.json tokenizer.json tokenizer_config.json \
    model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors
  check 584d8d3e3f82f7964955174dfe5e3b1cf117a9d859f022cfdf7fcb884856e002 $proxy/model-00001-of-00002.safetensors
  check 4719a04514ec2f060240711b7c33ab21187cac730ecaba3040b7a0fd95a9cefb $proxy/model-00002-of-00002.safetensors ;;
llama2)
  # Copies of meta-llama/Llama-2-7b(-chat)-hf that need no account.
  names="config.json generation_config.json LICENSE.txt special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json"
  names="$names model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors"
  files $HF/NousResearch/Llama-2-7b-chat-hf/resolve/351844e75ed0bcbbe3f10671b3c808d2b83894ee depth/models/llama2-chat $names
  files $HF/NousResearch/Llama-2-7b-hf/resolve/8efe6c9b93655b934e27bd9981e3ec13e55aee9d depth/models/llama2 $names
  get $HF/spaces/AlignmentResearch/tuned-lens/resolve/1ac7285852a22309f571c2555efc37375d0c4cda/lens/meta-llama/Llama-2-7b-chat-hf/params.pt depth/models/lens-llama2-chat/params.pt ;;
magret)
  cached TheBloke/Llama-2-7B-Chat-GGUF 191239b3e26b2882fb562ffccdd1cf0f65402adb llama-2-7b-chat.Q6_K.gguf
  cached bartowski/WizardLM-2-7B-GGUF 134f8ce4ff3167556d7c3f458b19f7ff68b702e1 WizardLM-2-7B-Q6_K.gguf
  cached Qwen/Qwen2-7B-Instruct-GGUF c3024c6fff0a02d52119ecee024bbb93d4b4b8e4 qwen2-7b-instruct-q6_k.gguf
  cached bartowski/glm-4-9b-chat-GGUF 74a33eafa149550a60bff0fdafcdd34caa6df9f0 glm-4-9b-chat-Q6_K.gguf ;;
seqxgpt)
  cached NousResearch/Llama-2-7b-chat-hf 351844e75ed0bcbbe3f10671b3c808d2b83894ee
  cached dreamgen/WizardLM-2-7B b5f2d7bff91445a47331dcce588aee009d11d255
  cached Qwen/Qwen2-7B-Instruct f2826a00ceef68f0f2b946d945ecc0477ce4450c
  cached zai-org/glm-4-9b-chat-hf 8599336fc6c125203efb2360bfaf4c80eef1d1bf ;;
*) echo "unknown part: $want"; sed -n '2,17p' "$0"; exit 2 ;;
esac; done
echo done

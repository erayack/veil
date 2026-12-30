#!/bin/bash
# Aparte (ODC-BY 1.0). Keep the external evaluation set separate from training.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
case "${1:-}" in
  train)
    repo=aparte-secrets-data
    revision=e787b53d325dc0c3f475bc800f4397e3f3459168
    files=(data/templates data/configs data/http data/negatives)
    ;;
  test|gold)
    repo=aparte-secrets-gold
    revision=efca9c0004ac8435ef58c0dcaec61c88605fbb76
    if [[ "$1" == gold ]]; then
      files=(gold/gold)
    else
      files=(chat-fresh/chat-fresh chat-fresh-json/chat-fresh-json)
    fi
    ;;
  *) echo 'Usage: bash scripts/fetch-data.sh train|test|gold' >&2; exit 2 ;;
esac
mkdir -p ".build/$1"
for path in "${files[@]}"; do
  out=".build/$1/${path##*/}.jsonl"
  curl -q --proto '=https' --proto-redir '=https' -fsSL --retry 2 \
    "https://huggingface.co/datasets/apartejs/$repo/resolve/$revision/$path.jsonl" -o "$out.part"
  mv "$out.part" "$out"
done

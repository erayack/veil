#!/bin/bash
# Optional external comparison tools, macOS arm64. Downloads third-party code and weights.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build/{cbx,lacuna}
uv pip install --python .venv/bin/python 'transformers==5.21.0' 'onnxruntime==1.32.0' \
  'lacuna-scanner @ git+https://github.com/leverage-computer/lacuna.git@b28c6878bae7b2cd90b925c05a22719c44e2fe2b'
cd .build
npm install --prefix . --ignore-scripts --no-audit --no-fund @aparte/secrets@1.1.1
download() {
  curl -q --proto '=https' --proto-redir '=https' -fsSL --retry 2 "$1" -o "$2.part"
  mv "$2.part" "$2"
}
download https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_darwin_arm64.tar.gz gl.tar.gz
echo 'b40ab0ae55c505963e365f271a8d3846efbc170aa17f2607f13df610a9aeb6a5  gl.tar.gz' | shasum -a 256 -c -
tar -xzf gl.tar.gz gitleaks
for f in cbx_secrets.py secrets_config.json tokenizer.json tokenizer_config.json config.json model.safetensors; do
  download "https://huggingface.co/CobuildX-AI/cbx-secrets-detector-32M/resolve/5c6b9b247c458996e68b3ab4b3b62bdebf3c59a1/$f" "cbx/$f"
done
echo '71859292876c2912cbc703af7e5b6a250511d3194ba140ea6c6c606f670a75c2  cbx/cbx_secrets.py' | shasum -a 256 -c -
for f in config.json crf_params.npz crf_params.json tokenizer.json tokenizer_config.json checksums.txt model_int8.onnx; do
  download "https://huggingface.co/leverage-computer/lacuna/resolve/ce4c6368ea0dbb15aa507e2b684e578fc991e207/$f" "lacuna/$f"
done
(cd lacuna && shasum -a 256 -c --ignore-missing checksums.txt)

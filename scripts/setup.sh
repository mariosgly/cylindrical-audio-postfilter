#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-training}" in
  training)
    project='.'
    torch_packages=(torch==2.7.1 torchaudio==2.7.1)
    ;;
  scoring)
    project='.[scoring]'
    torch_packages=(torch==2.7.1 torchaudio==2.7.1 torchvision==0.22.1)
    ;;
  *)
    echo "Usage: bash scripts/setup.sh [training|scoring]" >&2
    exit 2
    ;;
esac

python -m pip install "${torch_packages[@]}" --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e "$project"

if [[ ! -d external/FlowDec/.git ]]; then
  mkdir -p external
  git clone https://github.com/facebookresearch/FlowDec.git external/FlowDec
fi
git -C external/FlowDec checkout --detach 26ec106281f061a720e0399b0edfd3c3c020d7ab
python scripts/patch_flowdec.py

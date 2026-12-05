#!/usr/bin/env bash
# Install only inside this project. Tested on Linux x86_64 with Python 3.12.
set -euo pipefail
cd -- "$(dirname -- "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu' 'torchaudio==2.8.0+cpu'
.venv/bin/python -m pip install -r requirements.txt
mkdir -p models
ckpt=models/small0.ckpt
sha=6074be2c4d490c5f6101fcc374a1ec72ae93456e23bb6019783b849f5dc7d47b
if [[ ! -f "$ckpt" ]]; then
    tmp=$(mktemp models/small0.XXXXXX)
    trap 'rm -f "$tmp"' EXIT
    curl --fail --location --retry 3 --connect-timeout 10 -o "$tmp" 'https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/small0.ckpt'
    echo "$sha  $tmp" | sha256sum -c -
    mv -- "$tmp" "$ckpt"
fi
echo "$sha  $ckpt" | sha256sum -c -

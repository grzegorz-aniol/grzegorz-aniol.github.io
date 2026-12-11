#!/usr/bin/env bash
# Mirror the calculator to the static Hugging Face Space gangel/llm-arch (free, no hardware).
# Needs the hf CLI logged in as gangel. Uploads only the runtime files and replaces everything else.
set -euo pipefail
cd "$(dirname "$0")/.."
SPACE=${SPACE:-gangel/llm-arch}

node tools/build.mjs
node --test tests/ >/dev/null

out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
cp index.html llm-arch.bundle.js LICENSE "$out"/
cp tools/hf-space/README.md "$out"/README.md

hf repos create "$SPACE" --type space --sdk static --exist-ok
rev=$(git rev-parse --short HEAD 2>/dev/null || echo local)
hf upload "$SPACE" "$out" . --repo-type space --delete '*' --commit-message "llm-arch $rev"
echo "https://huggingface.co/spaces/$SPACE"

#!/usr/bin/env bash
# Build the browser version of the OCaml pipeline and place it in site/.
set -euo pipefail

cd "$(dirname "$0")/.."

opam exec -- dune build --profile release
install -m 644 _build/default/bin/js_api.bc.js site/diffcaml.js

echo "Built site/diffcaml.js ($(du -h site/diffcaml.js | cut -f1))"
echo "Open site/index.html in a browser, or copy the whole site/ folder to a Static Space."

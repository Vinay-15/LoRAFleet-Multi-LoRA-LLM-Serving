#!/bin/bash
# Puts all adapters in $ADAPTER_DIR (no GPU needed, ~1 min; run on a compile node or inside setup):
#   - the team's trained adapters from adapters/trained/ (customer_support, text_to_sql, test_adapter)
#   - 100 random adapters with exactly the same layout (rand-000 ... rand-099)
set -eo pipefail
source "$(pwd)/config.sh"
mkdir -p "$ADAPTER_DIR"
for d in "$LF_ROOT"/adapters/trained/*/; do
  name=$(basename "$d")
  mkdir -p "$ADAPTER_DIR/$name"
  cp "$d/adapter_config.json" "$d/adapter_model.safetensors" "$ADAPTER_DIR/$name/"
done
"$ENV_DIR/bin/python" "$LF_ROOT/adapters/make_random_adapters.py" --template "$LF_ROOT/adapters/trained/test_adapter" \
  --out "$ADAPTER_DIR" --n "${N_RANDOM:-100}"
echo "adapters in $ADAPTER_DIR: $(ls "$ADAPTER_DIR" | wc -l) (expect 103)"

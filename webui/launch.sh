#!/usr/bin/env bash
# Launch HeartMuLa web UI on vast.ai (RTX 3090 / 24GB defaults).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL_PATH="${HEARTMULA_MODEL_PATH:-./ckpt}"
# Local listen port. On vast.ai open this port; the public mapped port is $VAST_TCP_PORT_<port>.
PORT="${PORT:-7860}"
LISTEN="${HEARTMULA_LISTEN:-0.0.0.0}"
VERSION="${HEARTMULA_VERSION:-3B}"
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN=python
  else
    PYTHON_BIN=python3
  fi
fi

if [[ ! -d "$MODEL_PATH/HeartMuLa-oss-$VERSION" || ! -d "$MODEL_PATH/HeartCodec-oss" ]]; then
  echo "Checkpoints missing under $MODEL_PATH — downloading…"
  command -v hf >/dev/null 2>&1 || pip install -U "huggingface_hub[cli]"
  hf download --local-dir "$MODEL_PATH" HeartMuLa/HeartMuLaGen
  hf download --local-dir "$MODEL_PATH/HeartMuLa-oss-3B" HeartMuLa/HeartMuLa-oss-3B-happy-new-year
  hf download --local-dir "$MODEL_PATH/HeartCodec-oss" HeartMuLa/HeartCodec-oss-20260123
fi

PUBLIC_IP="${PUBLIC_IPADDR:-${VAST_TCP_ADDRESS:-}}"
PUBLIC_PORT_VAR="VAST_TCP_PORT_${PORT}"
PUBLIC_PORT="${!PUBLIC_PORT_VAR:-}"
echo "============================================================"
echo "Listening on ${LISTEN}:${PORT}"
if [[ -n "$PUBLIC_IP" && -n "$PUBLIC_PORT" ]]; then
  echo "vast.ai URL → http://${PUBLIC_IP}:${PUBLIC_PORT}"
  echo "  (external ${PUBLIC_PORT} → internal ${PORT})"
elif [[ -n "$PUBLIC_IP" ]]; then
  echo "PUBLIC_IPADDR=${PUBLIC_IP}"
  echo "WARNING: \$${PUBLIC_PORT_VAR} unset → port ${PORT} not opened."
  echo "  Add to docker options:  -p ${PORT}:${PORT}"
  echo "  Or run with share:      bash webui/launch.sh --share"
else
  echo "No PUBLIC_IPADDR. Use --share for a public Gradio link."
fi
echo "============================================================"

# --no-lazy_load: keep HeartMuLa + HeartCodec resident in VRAM between songs
exec "$PYTHON_BIN" webui/app.py \
  --model_path "$MODEL_PATH" \
  --version "$VERSION" \
  --listen "$LISTEN" \
  --port "$PORT" \
  --no-lazy_load \
  "$@"

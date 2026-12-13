#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR=""
for candidate in "$SCRIPT_DIR/.venv" "$SCRIPT_DIR/venv" "$SCRIPT_DIR/../.venv" "$SCRIPT_DIR/../venv"; do
    if [[ -f "$candidate/bin/activate" ]]; then
        VENV_DIR="$candidate"
        break
    fi
done

if [[ -z "$VENV_DIR" ]]; then
    echo "Error: virtualenv not found in embed_api/ or project root." >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

read -r HOST PORT < <(python -c "from config import settings; print(settings.host, settings.port)")

echo "Starting embed_api with $VENV_DIR on http://${HOST}:${PORT}"
exec uvicorn app:app --host "$HOST" --port "$PORT" "$@"


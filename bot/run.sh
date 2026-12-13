#!/usr/bin/env bash
set -euo pipefail

BOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$BOT_DIR/.." && pwd)"

VENV_DIR=""
for candidate in "$BOT_DIR/.venv" "$BOT_DIR/venv" "$ROOT_DIR/.venv" "$ROOT_DIR/venv"; do
    if [[ -f "$candidate/bin/activate" ]]; then
        VENV_DIR="$candidate"
        break
    fi
done

if [[ -z "$VENV_DIR" ]]; then
    echo "Error: virtualenv not found in bot/ or project root." >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

cd "$ROOT_DIR"
echo "Starting Discord bot with $VENV_DIR"
exec python -m bot.main "$@"


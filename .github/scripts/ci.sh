#!/usr/bin/env bash
# Same checks as the `ci` job in .github/workflows/ci.yml; used by Claude Code hooks.
# Usage: ci.sh [install|quick|full]
set -euo pipefail
MODE="${1:-full}"
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
case "$MODE" in
  install)
    python -m pip install -r requirements.txt pytest
    (cd mobile && npm ci)
    ;;
  quick)
    python -m pytest -q
    (cd mobile && npm run lint)
    ;;
  full)
    python -m pytest -q
    (cd mobile && npm run lint && npm run build)
    ;;
  *) echo "usage: $0 [install|quick|full]" >&2; exit 2 ;;
esac
echo "ci.sh $MODE: ok"

#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

command -v uv >/dev/null || { echo "uv is required: brew install uv" >&2; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg is required: brew install ffmpeg" >&2; exit 1; }

requirements_dir="$(mktemp -d "${TMPDIR:-/tmp}/dub-machine-locks.XXXXXX")"
trap 'rm -rf "$requirements_dir"' EXIT

sync_environment() {
  local environment="$1"
  shift
  local requirements="$requirements_dir/${environment#.}.txt"
  if [[ ! -x "$environment/bin/python" ]]; then
    uv venv "$environment" --python 3.11
  fi
  uv export \
    --frozen \
    --no-dev \
    --no-emit-project \
    --no-hashes \
    "$@" \
    --output-file "$requirements"
  uv pip sync --python "$environment/bin/python" "$requirements"
  uv pip install --python "$environment/bin/python" --no-deps -e .
}

sync_environment .venv-app --extra analysis
sync_environment .venv-mlx --extra analysis --extra mlx
sync_environment .venv-vc --extra analysis --extra vc
sync_environment .venv-moss --extra analysis --extra moss
if [[ "${DUB_INSTALL_LICENSED_EVALUATION:-0}" == "1" ]]; then
  sync_environment .venv-diarization --extra analysis --extra diarization
  sync_environment .venv-comet --extra analysis --extra comet
  sync_environment .venv-translategemma --extra analysis --extra translategemma
fi
sync_environment .venv-eval --extra analysis --extra evaluation

echo "Lock-synchronized app, MLX, Chatterbox, MOSS, and speaker-evaluation environments are ready."
if [[ "${DUB_INSTALL_LICENSED_EVALUATION:-0}" == "1" ]]; then
  echo "Optional pyannote, COMET, and TranslateGemma environments are also ready; their model terms must still be accepted explicitly."
else
  echo "Optional pyannote/COMET/TranslateGemma environments were not installed. Set DUB_INSTALL_LICENSED_EVALUATION=1 to add them."
fi
echo "Cache exact revisions with scripts/cache_models.py before enabling local offline mode."

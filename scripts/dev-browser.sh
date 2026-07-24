#!/bin/sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
api_token=${DUB_API_TOKEN:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')}
api_port=${DUB_API_PORT:-8000}
api_pid=""

cleanup() {
  if [ -n "$api_pid" ] && kill -0 "$api_pid" 2>/dev/null; then
    kill -TERM "$api_pid"
    wait "$api_pid" || true
  fi
}
trap cleanup EXIT HUP INT TERM

export DUB_API_TOKEN="$api_token"
export DUB_API_PORT="$api_port"
export DUB_REQUIRE_API_TOKEN=true

(
  cd "$repo_root"
  uv run dub-api
) &
api_pid=$!

attempt=0
until curl --silent --fail \
  --header "Authorization: Bearer $api_token" \
  "http://127.0.0.1:$api_port/api/health" >/dev/null
do
  attempt=$((attempt + 1))
  if ! kill -0 "$api_pid" 2>/dev/null || [ "$attempt" -ge 100 ]; then
    printf '%s\n' "The local API did not become ready." >&2
    exit 1
  fi
  sleep 0.1
done

cd "$repo_root/apps/web"
npm run dev

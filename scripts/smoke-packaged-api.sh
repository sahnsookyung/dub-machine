#!/bin/sh
set -eu

repo_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
sidecar="$repo_root/apps/desktop/src-tauri/target/release/bundle/macos/Dub Machine.app/Contents/Resources/dub-api-runtime/dub-api"
manifest="$repo_root/apps/desktop/src-tauri/target/release/bundle/macos/Dub Machine.app/Contents/Resources/models/manifest.lock.json"
smoke_root=$(mktemp -d "${TMPDIR:-/tmp}/dub-machine-packaged-smoke.XXXXXXXX")
api_log="$smoke_root/api.log"
api_token="packaged-smoke-token"
readiness_attempts=600
api_port=$(python3 -c \
  'import socket; sock=socket.socket(); sock.bind(("127.0.0.1", 0)); print(sock.getsockname()[1]); sock.close()')
api_pid=""

cleanup() {
  if [ -n "$api_pid" ] && kill -0 "$api_pid" 2>/dev/null; then
    kill -TERM "$api_pid"
    wait "$api_pid" || true
  fi
  rm -rf "$smoke_root"
}
trap cleanup EXIT HUP INT TERM

if [ ! -x "$sidecar" ]; then
  printf '%s\n' "Packaged API is missing: $sidecar" >&2
  exit 1
fi

env \
  DUB_API_HOST=127.0.0.1 \
  DUB_API_PORT="$api_port" \
  DUB_REQUIRE_API_TOKEN=true \
  DUB_API_TOKEN="$api_token" \
  DUB_MODEL_BACKEND=demo \
  DUB_OFFLINE=true \
  DUB_DATA_ROOT="$smoke_root/projects" \
  DUB_DATABASE_PATH="$smoke_root/projects/dub-machine.sqlite3" \
  DUB_MODEL_MANIFEST="$manifest" \
  "$sidecar" >"$api_log" 2>&1 &
api_pid=$!

attempt=0
until curl --silent --fail \
  --header "Authorization: Bearer $api_token" \
  "http://127.0.0.1:$api_port/api/health" >/dev/null
do
  attempt=$((attempt + 1))
  if ! kill -0 "$api_pid" 2>/dev/null || [ "$attempt" -ge "$readiness_attempts" ]; then
    cat "$api_log" >&2
    exit 1
  fi
  sleep 0.1
done

unauthorized_status=$(curl --silent --output /dev/null --write-out '%{http_code}' \
  "http://127.0.0.1:$api_port/api/health")
if [ "$unauthorized_status" != "401" ]; then
  printf '%s\n' "Expected unauthenticated health request to return 401; got $unauthorized_status" >&2
  exit 1
fi

kill -TERM "$api_pid"
set +e
wait "$api_pid"
exit_status=$?
set -e
api_pid=""
if [ "$exit_status" -ne 0 ] && [ "$exit_status" -ne 143 ]; then
  cat "$api_log" >&2
  exit "$exit_status"
fi
printf '%s\n' "Packaged API smoke passed on loopback port $api_port."

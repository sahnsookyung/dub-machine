#!/bin/sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
target_triple=$(rustc -vV | awk '/host:/ {print $2}')
app_version=$(node -e \
  'const fs=require("fs");process.stdout.write(JSON.parse(fs.readFileSync(process.argv[1],"utf8")).version)' \
  "$repo_root/apps/desktop/src-tauri/tauri.conf.json")
sidecar_dist="$repo_root/.build/pyinstaller-dist"
sidecar_requirements="$repo_root/.build/package-requirements.txt"
app_path="$repo_root/apps/desktop/src-tauri/target/release/bundle/macos/Dub Machine.app"
dmg_dir="$repo_root/apps/desktop/src-tauri/target/release/bundle/dmg"
dmg_path="$dmg_dir/Dub Machine_${app_version}_${target_triple%%-*}.dmg"

mkdir -p "$repo_root/.build"
uv export --quiet \
  --frozen \
  --no-dev \
  --extra package \
  --no-emit-project \
  --format requirements-txt \
  --output-file "$sidecar_requirements"
(
  cd "${TMPDIR:-/tmp}"
  uv run \
    --isolated \
    --python 3.11 \
    --with-requirements "$sidecar_requirements" \
    pyinstaller \
    --clean \
    --noconfirm \
    --onedir \
    --name "dub-api" \
    --paths "$repo_root" \
    "$repo_root/scripts/tauri_api_entry.py" \
    --distpath "$sidecar_dist" \
    --workpath "$repo_root/.build/pyinstaller" \
    --specpath "$repo_root/.build"
)

npm --prefix "$repo_root/apps/web" ci
npm --prefix "$repo_root/apps/desktop" ci
npm --prefix "$repo_root/apps/desktop" run build -- \
  --config "$repo_root/apps/desktop/src-tauri/tauri.package.conf.json"

if [ "$(uname -s)" = "Darwin" ]; then
  if [ -z "${APPLE_SIGNING_IDENTITY:-}" ]; then
    codesign --force --sign - "$app_path/Contents/Resources/dub-api-runtime/dub-api"
    codesign --force --sign - "$app_path/Contents/MacOS/dub-machine-desktop"
    codesign --force --sign - "$app_path"
  fi
  codesign --verify --deep --strict --verbose=2 "$app_path"

  staging_dir=$(mktemp -d "${TMPDIR:-/tmp}/dub-machine-dmg.XXXXXXXX")
  cleanup() {
    rm -rf "$staging_dir"
  }
  trap cleanup EXIT HUP INT TERM

  mkdir -p "$dmg_dir"
  cp -R "$app_path" "$staging_dir/Dub Machine.app"
  ln -s /Applications "$staging_dir/Applications"
  rm -f "$dmg_path"
  hdiutil create \
    -volname "Dub Machine" \
    -srcfolder "$staging_dir" \
    -format UDZO \
    -ov \
    "$dmg_path"

  if [ -n "${APPLE_SIGNING_IDENTITY:-}" ]; then
    codesign --force --sign "$APPLE_SIGNING_IDENTITY" "$dmg_path"
  fi
  if [ -n "${DUB_NOTARYTOOL_PROFILE:-}" ]; then
    xcrun notarytool submit "$dmg_path" \
      --keychain-profile "$DUB_NOTARYTOOL_PROFILE" \
      --wait
    xcrun stapler staple "$dmg_path"
  fi
fi

printf '%s\n' "App: $app_path"
printf '%s\n' "DMG: $dmg_path"

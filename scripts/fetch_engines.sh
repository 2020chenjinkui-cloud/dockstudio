#!/usr/bin/env bash
# 下载各平台官方 AutoDock Vina 二进制到 resources/bin/（支持断点续传、SHA256 校验与离线导入）
set -euo pipefail

VERSION="${VINA_VERSION:-1.2.7}"
BASE="https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v${VERSION}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/resources/bin"

LOCAL_FILE=""
LOCAL_PLATFORM="linux-x86_64"
EXPECTED_SHA256=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --local-file)
      LOCAL_FILE="${2:-}"
      shift 2
      ;;
    --platform)
      LOCAL_PLATFORM="${2:-linux-x86_64}"
      shift 2
      ;;
    --sha256)
      EXPECTED_SHA256="${2:-}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--local-file <path> --platform <windows|linux-x86_64|linux-aarch64|mac-x86_64|mac-aarch64>] [--sha256 <hex>]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    python3 -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$1"
  fi
}

verify_sha256() {
  local file="$1" expected="$2"
  if [[ -z "$expected" ]]; then
    return 0
  fi
  local actual
  actual="$(sha256_of "$file")"
  if [[ "$actual" != "$expected" ]]; then
    echo "SHA256 mismatch for $file: expected=$expected actual=$actual" >&2
    rm -f "$file"
    exit 1
  fi
  echo "SHA256 OK: $file ($actual)"
}

if [[ -n "$LOCAL_FILE" ]]; then
  if [[ ! -f "$LOCAL_FILE" ]]; then
    echo "Local file not found: $LOCAL_FILE" >&2
    exit 2
  fi
  verify_sha256 "$LOCAL_FILE" "$EXPECTED_SHA256"
  EXT=""
  if [[ "$LOCAL_PLATFORM" == "windows" ]]; then EXT=".exe"; fi
  DEST="$BIN/$LOCAL_PLATFORM/vina$EXT"
  mkdir -p "$(dirname "$DEST")"
  cp "$LOCAL_FILE" "$DEST"
  chmod +x "$DEST"
  echo "Imported offline binary: $DEST (sha256=$(sha256_of "$DEST"))"
  exit 0
fi

fetch() {  # fetch <asset> <dest>
  local asset="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [[ -f "$dest" ]]; then
    echo "exists: $dest (sha256=$(sha256_of "$dest"))"
    return
  fi
  echo "downloading $asset (resumable)"
  curl -fL -C - --retry 5 --retry-delay 2 -o "${dest}.part" "$BASE/$asset"
  mv "${dest}.part" "$dest"
  chmod +x "$dest"
  echo "installed: $dest (sha256=$(sha256_of "$dest"))"
}

fetch "vina_${VERSION}_win.exe"          "$BIN/windows/vina.exe"
fetch "vina_${VERSION}_linux_x86_64"     "$BIN/linux-x86_64/vina"
fetch "vina_${VERSION}_linux_aarch64"    "$BIN/linux-aarch64/vina"
fetch "vina_${VERSION}_mac_x86_64"       "$BIN/mac-x86_64/vina"
fetch "vina_${VERSION}_mac_aarch64"      "$BIN/mac-aarch64/vina"
echo "done. verify with: each binary --version"

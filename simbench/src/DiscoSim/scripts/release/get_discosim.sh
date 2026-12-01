#!/usr/bin/env sh
# Download a DiscoSim release bundle for Linux, check it, unpack it, run its self-test.
#   sh get_discosim.sh --list                 versions and their bundles
#   sh get_discosim.sh [VERSION|latest] [--scope full|gesture|multimodal|radar-only] [--headless] [--cuda]
#                      [--dir DIR] [--no-verify] [--no-selftest]
# Default: --scope full with window (GUI). --headless: CLI only (no Qt). --cuda: CUDA torch (downloaded in parts, joined).
# Checks: SHA-256 against the release's SHA256SUMS.txt; if the GitHub CLI is installed, also the build attestation
# (proves the archive was built by DiscoSim's GitHub Actions from that tag). Private repo: export GITHUB_TOKEN=...
set -e
REPO=${DISCOSIM_GH_REPO:-ceciljoseph97/DiscoSim}
VER=latest; DIR=.; VERIFY=1; SELFTEST=1; LIST=0; SCOPE=full; GUI=-gui; CUDA=""
while [ $# -gt 0 ]; do
  case "$1" in
    --list) LIST=1 ;; --dir) DIR=$2; shift ;; --no-verify) VERIFY=0 ;; --no-selftest) SELFTEST=0 ;;
    --scope) SCOPE=$2; shift ;; --headless) GUI="" ;; --gui|--window) GUI=-gui ;; --cuda) CUDA=-cuda ;;
    -h|--help) sed -n 2,9p "$0"; exit 0 ;; *) VER=$1 ;;
  esac; shift
done
api() { curl -fsSL ${GITHUB_TOKEN:+-H "Authorization: Bearer $GITHUB_TOKEN"} -H "Accept: application/vnd.github+json" "https://api.github.com/repos/$REPO/$1"; }
if [ "$LIST" = 1 ]; then
  api "releases?per_page=50" | python3 -c "import json,sys,re; [print(r['tag_name'].lstrip('v'), r['published_at'][:10], ' '.join(sorted({re.sub(r'^DiscoSim-[^-]+-|-x64.*|\\.(zip|tar\\.gz).*', '', a['name']) for a in r['assets'] if a['name'].startswith('DiscoSim-')}))) for r in json.load(sys.stdin)]"
  exit 0
fi
if [ "$VER" = latest ]; then VER=$(api releases/latest | python3 -c "import json,sys; print(json.load(sys.stdin)['tag_name'].lstrip('v'))"); fi
ARCH=x64; [ "$(uname -m)" = aarch64 ] && ARCH=arm64
NAME="DiscoSim-$VER-$SCOPE$GUI-linux-$ARCH$CUDA"; BASE="https://github.com/$REPO/releases/download/v$VER"
mkdir -p "$DIR"; cd "$DIR"
echo "DiscoSim $VER -> $(pwd)/$NAME"
get() { curl -fL --progress-bar ${GITHUB_TOKEN:+-H "Authorization: Bearer $GITHUB_TOKEN"} -o "$1" "$BASE/$1"; }
if ! get "$NAME.tar.gz" 2>/dev/null; then                     # large (CUDA) bundles: .part00, .part01, ... joined here
  i=0; rm -f "$NAME.tar.gz"
  while get "$NAME.tar.gz.part$(printf %02d $i)" 2>/dev/null; do cat "$NAME.tar.gz.part$(printf %02d $i)" >> "$NAME.tar.gz"; rm "$NAME.tar.gz.part$(printf %02d $i)"; i=$((i+1)); done
  [ "$i" -gt 0 ] || { echo "no $NAME in release v$VER (see --list)"; exit 1; }
  echo "joined $i parts"
fi
if [ "$VERIFY" = 1 ]; then
  curl -fsSL ${GITHUB_TOKEN:+-H "Authorization: Bearer $GITHUB_TOKEN"} -o SHA256SUMS.txt "$BASE/SHA256SUMS.txt"
  grep " $NAME.tar.gz\$" SHA256SUMS.txt | sha256sum -c - || { echo "CHECKSUM MISMATCH - do not use this download"; exit 1; }
  if command -v gh >/dev/null 2>&1; then gh attestation verify "$NAME.tar.gz" --repo "$REPO" || \
      { [ "$DISCOSIM_REQUIRE_ATTESTATION" = 1 ] && { echo "ATTESTATION FAILED"; exit 1; }; echo "(no build attestation: private repository or older release; SHA-256 checked)"; }
  else echo "(install the GitHub CLI 'gh' to also verify the build attestation)"; fi
fi
tar xzf "$NAME.tar.gz"
if [ "$SELFTEST" = 1 ]; then
  PRE=""; [ -z "$DISPLAY" ] && command -v xvfb-run >/dev/null 2>&1 && PRE="xvfb-run -a"
  NR=""; [ -z "$DISPLAY" ] && [ -z "$PRE" ] && NR="--no-render" && echo "(no display and no xvfb-run: self-test without camera render)"
  $PRE "./$NAME/discosim-cli" verify $NR
fi
if [ -n "$GUI" ]; then echo "ready: $(pwd)/$NAME/DiscoSim   (tools: $(pwd)/$NAME/discosim-cli --help)"
else echo "ready: $(pwd)/$NAME/discosim-cli --help   (headless build)"; fi

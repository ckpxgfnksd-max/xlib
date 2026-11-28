#!/bin/sh
# Copy xlib code and the local data directory to an embedding host, then run `xlib embed` there.
#
#   scripts/deploy-remote.sh <ssh_target> [wsl_distro]
#
# Remote layout: code in /opt/xlib, data in /var/lib/xlib, config in /root/.config/xlib/config.toml
# (write that file on the host once; it names the local endpoint and key_file). Safe to rerun:
# code is replaced, vectors already cached stay and only new or changed posts are embedded.
# Archives are built to files first, so a failed tar stops the script before anything is sent.
set -eu
TARGET=$1
DISTRO=${2:-}
DATA=${XLIB_DATA_DIR:-$HOME/.local/share/xlib}
HERE=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

RUN=""
[ -n "$DISTRO" ] && RUN="wsl.exe -d $DISTRO --"

test -f "$DATA/posts.jsonl" || { echo "no $DATA/posts.jsonl; run xlib ingest first" >&2; exit 2; }
DATA_FILES="posts.jsonl"
[ -d "$DATA/raw" ] && DATA_FILES="$DATA_FILES raw"
[ -f "$DATA/thresholds.json" ] && DATA_FILES="$DATA_FILES thresholds.json"

tar --no-xattrs -C "$HERE" -cf "$TMP/code.tar" bin xlib eval
# shellcheck disable=SC2086
tar --no-xattrs -C "$DATA" -cf "$TMP/data.tar" $DATA_FILES

ssh -o BatchMode=yes "$TARGET" "$RUN mkdir -p /opt/xlib /var/lib/xlib"
ssh -o BatchMode=yes "$TARGET" "$RUN tar -xf - -C /opt/xlib" < "$TMP/code.tar"
ssh -o BatchMode=yes "$TARGET" "$RUN tar -xf - -C /var/lib/xlib" < "$TMP/data.tar"
ssh -o BatchMode=yes "$TARGET" "$RUN sh /opt/xlib/bin/remote-setup.sh"
ssh -o BatchMode=yes "$TARGET" "$RUN /opt/xlib/run embed"

#!/bin/sh
# Copy xlib code and the local data directory to an embedding host, then run `xlib embed` there.
#
#   scripts/deploy-remote.sh <ssh_target> [wsl_distro]
#
# Remote layout: code in /opt/xlib, data in /var/lib/xlib, config in /root/.config/xlib/config.toml
# (write that file on the host once; it names the local endpoint and key_file). Safe to rerun:
# code is replaced, vectors already cached stay and only new or changed posts are embedded.
set -eu
TARGET=$1
DISTRO=${2:-}
DATA=${XLIB_DATA_DIR:-$HOME/.local/share/xlib}
HERE=$(cd "$(dirname "$0")/.." && pwd)

if [ -n "$DISTRO" ]; then
  RUN="wsl.exe -d $DISTRO --"
else
  RUN=""
fi

ssh -o BatchMode=yes "$TARGET" "$RUN mkdir -p /opt/xlib /var/lib/xlib"
tar --no-xattrs -C "$HERE" -cf - bin xlib eval | ssh -o BatchMode=yes "$TARGET" "$RUN tar -xf - -C /opt/xlib"
tar --no-xattrs -C "$DATA" -cf - posts.jsonl raw | ssh -o BatchMode=yes "$TARGET" "$RUN tar -xf - -C /var/lib/xlib"
ssh -o BatchMode=yes "$TARGET" "$RUN sh /opt/xlib/bin/remote-setup.sh"
ssh -o BatchMode=yes "$TARGET" "$RUN /opt/xlib/run embed"

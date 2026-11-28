#!/bin/sh
# Runs on the embedding host: create the venv once and the /opt/xlib/run launcher. Safe to rerun.
set -eu
if [ ! -x /opt/xlib/venv/bin/python ]; then
  python3 -m venv /opt/xlib/venv
  /opt/xlib/venv/bin/pip install -q numpy
fi
cat > /opt/xlib/run <<'EOF'
#!/bin/sh
exec /opt/xlib/venv/bin/python -P /opt/xlib/bin/xlib "$@"
EOF
chmod +x /opt/xlib/run
test -f /root/.config/xlib/config.toml || { echo "missing /root/.config/xlib/config.toml" >&2; exit 2; }

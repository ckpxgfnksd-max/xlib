"""Runtime configuration. Defaults are generic; private values come from environment or a local TOML file.

Environment: XLIB_BASE_URL, XLIB_MODEL, XLIB_API_KEY, XLIB_KEYCHAIN_SERVICE, XLIB_KEYCHAIN_ACCOUNT, XLIB_DATA_DIR.
File: ~/.config/xlib/config.toml with the same names in lower case and without the prefix.
The API key never goes into argv or logs.
"""
from __future__ import annotations

import os
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_FILE = Path(os.environ.get("XLIB_CONFIG", Path.home() / ".config/xlib/config.toml"))


@dataclass
class Config:
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3-embedding:8b"
    data_dir: Path = Path("data")
    keychain_service: str | None = None
    keychain_account: str | None = None
    key_file: str | None = None
    query_instruction: str = "Given a question, retrieve X posts that answer it or bear on it"
    batch_size: int = 32
    max_chars: int = 3000
    timeout: int = 600
    offline: bool = bool(os.environ.get("XLIB_OFFLINE"))

    def api_key(self) -> str:
        if os.environ.get("XLIB_API_KEY"):
            return os.environ["XLIB_API_KEY"].strip()
        if self.key_file:
            for line in Path(self.key_file).read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    return line
        if self.keychain_service:
            cmd = ["/usr/bin/security", "find-generic-password", "-s", self.keychain_service, "-w"]
            if self.keychain_account:
                cmd[3:3] = ["-a", self.keychain_account]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
        return "none"


def load_config() -> Config:
    values: dict = {}
    if CONFIG_FILE.exists():
        values.update(tomllib.loads(CONFIG_FILE.read_text()))
    for field in ("base_url", "model", "data_dir", "keychain_service", "keychain_account", "key_file"):
        env = os.environ.get("XLIB_" + field.upper())
        if env:
            values[field] = env
    if "data_dir" in values:
        values["data_dir"] = Path(values["data_dir"]).expanduser()
    return Config(**{k: v for k, v in values.items() if k in Config.__dataclass_fields__})

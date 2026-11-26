"""Secret storage for API keys entered in the UI.

Preference order:
1. OS keyring (Windows Credential Manager, macOS Keychain, Secret Service) when a real backend exists.
2. Fernet-encrypted file in the data dir. The encryption key is supplied from OUTSIDE the
   database and data dir: the ``DRA_MASTER_KEY`` env var, or a 0600 key file in the user config dir.

Plaintext keys are never written to SQLite, logs, exports or error messages.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Optional, Protocol

from cryptography.fernet import Fernet, InvalidToken

from deep_research.utils.paths import APP_NAME, user_config_path

SERVICE = APP_NAME


class SecretBackend(Protocol):
    name: str

    def get(self, alias: str) -> Optional[str]: ...
    def set(self, alias: str, secret: str) -> None: ...
    def delete(self, alias: str) -> None: ...


class KeyringBackend:
    name = "os-keyring"

    def __init__(self) -> None:
        import keyring
        from keyring.backends.fail import Keyring as FailKeyring

        backend = keyring.get_keyring()
        if isinstance(backend, FailKeyring) or getattr(backend, "priority", 1) <= 0:
            raise RuntimeError("no usable OS keyring backend")
        self._kr = keyring

    def get(self, alias: str) -> Optional[str]:
        return self._kr.get_password(SERVICE, alias)

    def set(self, alias: str, secret: str) -> None:
        self._kr.set_password(SERVICE, alias, secret)

    def delete(self, alias: str) -> None:
        try:
            self._kr.delete_password(SERVICE, alias)
        except Exception:  # already gone
            pass


class EncryptedFileBackend:
    name = "encrypted-file"

    def __init__(self, data_dir: Path) -> None:
        self.path = Path(data_dir) / "secrets.enc"
        self._fernet = Fernet(self._load_master_key())

    @staticmethod
    def _load_master_key() -> bytes:
        env = os.environ.get("DRA_MASTER_KEY", "").strip()
        if env:
            return env.encode()
        key_file = user_config_path() / "master.key"
        if not key_file.exists():
            key_file.write_bytes(Fernet.generate_key())
            try:
                os.chmod(key_file, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass  # Windows: ACLs of the user profile apply
        return key_file.read_bytes().strip()

    def _read(self) -> dict[str, str]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, data: dict[str, str]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, self.path)
        try:
            os.chmod(self.path, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass

    def get(self, alias: str) -> Optional[str]:
        token = self._read().get(alias)
        if not token:
            return None
        try:
            return self._fernet.decrypt(token.encode()).decode()
        except InvalidToken:
            return None  # master key changed; the UI reports the key as unreadable

    def set(self, alias: str, secret: str) -> None:
        data = self._read()
        data[alias] = self._fernet.encrypt(secret.encode()).decode()
        self._write(data)

    def delete(self, alias: str) -> None:
        data = self._read()
        if data.pop(alias, None) is not None:
            self._write(data)


class SecretStore:
    def __init__(self, data_dir: Path, prefer_keyring: bool = True) -> None:
        backend: SecretBackend
        if prefer_keyring and os.environ.get("DRA_DISABLE_KEYRING") != "1":
            try:
                backend = KeyringBackend()
            except Exception:
                backend = EncryptedFileBackend(data_dir)
        else:
            backend = EncryptedFileBackend(data_dir)
        self.backend = backend

    @property
    def backend_name(self) -> str:
        return self.backend.name

    def get(self, alias: str) -> Optional[str]:
        return self.backend.get(alias)

    def set(self, alias: str, secret: str) -> None:
        self.backend.set(alias, secret.strip())

    def delete(self, alias: str) -> None:
        self.backend.delete(alias)

"""The user-only credential file: the fallback when no OS credential store works.

Protection model. The file ``credentials.json`` sits in a per-user directory
outside every workspace and project. Access is restricted to the current user:
on POSIX the directory is mode 0700 and the file 0600, both owned by the user;
on Windows both carry a protected DACL (no inherited entries) that allows only
the user's SID, and the user owns them. Restrictions are checked before every
read and after every write, and any deviation (wider access, another owner, a
link in place of the directory or file) refuses the operation; ARC does not
read or write a file it cannot verify.

Limitations. Values are stored as plain text inside that file. Anyone who can
act as the user (their processes, malware running as them), administrators,
SYSTEM or root, and backups or disk images of the profile can read them. There
is no encryption: a key kept next to the ciphertext would add nothing, and the
OS credential store is the place for at-rest protection. Writes are atomic
(a private temporary file in the same directory, flushed, then renamed over
the old file); a crash can leave a temporary file, which is equally
restricted and is removed by the next write. There is no cross-process lock:
two processes writing at the same moment can lose one update, never corrupt
the file.
"""

from __future__ import annotations

import json
import os
import secrets
import stat
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from credentials.errors import CredentialStoreCorrupt, CredentialStoreFailure, CredentialStoreInsecure
from credentials.reference import is_reference, reference_key, value_problem
from credentials.store import MappingStore

FILE_NAME = "credentials.json"
FORMAT_VERSION = 1
MAX_FILE_BYTES = 1024 * 1024
_TEMPORARY_GLOB = f".{FILE_NAME}.*.tmp"


class FileProtection(Protocol):
    """Establishes and verifies owner-only access. Raises ``CredentialStoreInsecure`` when it cannot."""

    def prepare_directory(self, path: Path) -> None: ...

    def create_private_file(self, path: Path) -> int:
        """Create ``path`` exclusively with owner-only access; return a descriptor open for binary writing."""

    def verify_file(self, path: Path) -> None: ...


class PosixProtection:
    """Directory 0700 and file 0600, owned by the effective user; links refused."""

    def prepare_directory(self, path: Path) -> None:
        failure: str | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.mkdir(path, 0o700)
            except FileExistsError:
                pass
            info = os.lstat(path)
            if stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and info.st_mode & 0o077:
                os.chmod(path, 0o700)
                info = os.lstat(path)
        except OSError as exc:
            failure = type(exc).__name__
        if failure is not None:
            raise CredentialStoreInsecure(f"the credential directory could not be prepared ({failure})")
        if not stat.S_ISDIR(info.st_mode):
            raise CredentialStoreInsecure("the credential directory is not a plain directory")
        if info.st_uid != os.geteuid():
            raise CredentialStoreInsecure("the credential directory is owned by another user")
        if info.st_mode & 0o077:
            raise CredentialStoreInsecure("the credential directory is accessible to other users")

    def create_private_file(self, path: Path) -> int:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        descriptor = os.open(path, flags, 0o600)
        os.fchmod(descriptor, 0o600)
        return descriptor

    def verify_file(self, path: Path) -> None:
        failure: str | None = None
        try:
            info = os.lstat(path)
        except OSError as exc:
            failure = type(exc).__name__
        if failure is not None:
            raise CredentialStoreInsecure(f"the credential file could not be checked ({failure})")
        if not stat.S_ISREG(info.st_mode):
            raise CredentialStoreInsecure("the credential file is not a regular file")
        if info.st_uid != os.geteuid():
            raise CredentialStoreInsecure("the credential file is owned by another user")
        if info.st_mode & 0o077:
            raise CredentialStoreInsecure("the credential file is accessible to other users")


def platform_protection() -> FileProtection:
    if sys.platform == "win32":
        from credentials.windows import WindowsProtection

        return WindowsProtection()
    return PosixProtection()


class UserFileCredentialStore(MappingStore):
    """Credentials in ``<directory>/credentials.json`` with owner-only access. See the module notes."""

    backend = "user_file"

    def __init__(self, directory: Path | str, *, exclude: Iterable[Path | str] = (), protection: FileProtection | None = None) -> None:
        self.directory = Path(os.path.abspath(directory))
        for root in exclude:
            base = Path(os.path.abspath(root))
            if self.directory == base or base in self.directory.parents:
                raise CredentialStoreInsecure("the credential directory is inside a workspace or project; keep credentials outside it")
        self.path = self.directory / FILE_NAME
        self.protection = protection if protection is not None else platform_protection()

    def __repr__(self) -> str:
        return f"UserFileCredentialStore(directory={str(self.directory)!r})"

    def _read(self) -> dict[str, tuple[str, str]]:
        self.protection.prepare_directory(self.directory)
        if not os.path.lexists(self.path):
            return {}
        self.protection.verify_file(self.path)
        failure: str | None = None
        raw = b""
        try:
            with open(self.path, "rb") as handle:
                raw = handle.read(MAX_FILE_BYTES + 1)
        except OSError as exc:
            failure = type(exc).__name__
        if failure is not None:
            raise CredentialStoreFailure(f"the credential file could not be read ({failure})")
        if len(raw) > MAX_FILE_BYTES:
            raise CredentialStoreCorrupt("the credential file is larger than expected; nothing was read from it")
        payload = None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            payload = None
        return _entries(payload)

    def _write(self, entries: dict[str, tuple[str, str]]) -> None:
        body = {
            "version": FORMAT_VERSION,
            "credentials": {key: {"reference": reference, "value": value} for key, (reference, value) in sorted(entries.items())},
        }
        data = json.dumps(body, sort_keys=True, indent=2).encode("utf-8") + b"\n"
        self.protection.prepare_directory(self.directory)
        self._remove_temporaries()
        temporary = self.directory / f".{FILE_NAME}.{secrets.token_hex(8)}.tmp"
        failure: str | None = None
        insecure: CredentialStoreInsecure | None = None
        try:
            descriptor = self.protection.create_private_file(temporary)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            self.protection.verify_file(temporary)
            os.replace(temporary, self.path)
        except CredentialStoreInsecure as exc:
            insecure = CredentialStoreInsecure(exc.message)
        except OSError as exc:
            failure = type(exc).__name__
        finally:
            if os.path.lexists(temporary):
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
        if insecure is not None:
            raise insecure
        if failure is not None:
            raise CredentialStoreFailure(f"the credential file could not be written ({failure}); the previous file is unchanged")
        self.protection.verify_file(self.path)

    def _remove_temporaries(self) -> None:
        for leftover in self.directory.glob(_TEMPORARY_GLOB):
            try:
                os.unlink(leftover)
            except OSError:
                pass


def _entries(payload: object) -> dict[str, tuple[str, str]]:
    malformed = CredentialStoreCorrupt("the credential file is malformed; nothing was read from it")
    if not isinstance(payload, dict) or set(payload) != {"version", "credentials"} or payload["version"] != FORMAT_VERSION:
        raise malformed
    stored = payload["credentials"]
    if not isinstance(stored, dict):
        raise malformed
    entries: dict[str, tuple[str, str]] = {}
    for key, item in stored.items():
        if not isinstance(item, dict) or set(item) != {"reference", "value"}:
            raise malformed
        reference, value = item["reference"], item["value"]
        if not is_reference(reference) or key != reference_key(reference) or value_problem(value) is not None:
            raise malformed
        entries[key] = (reference, value)
    return entries

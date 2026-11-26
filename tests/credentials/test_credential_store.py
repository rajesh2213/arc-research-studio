"""Credential stores, the user-only file, backend selection and write-only management.

Every value is a synthetic sentinel. No test reads the developer's credential
stores: the Windows Credential Manager and keyring are replaced by fakes, and
the one real Credential Manager test is opt-in (``ARC_OS_CREDENTIAL_TEST=1``)
and uses a unique namespace it removes again.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import sys
import traceback
import uuid
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from credentials import (
    Credential,
    CredentialCollision,
    CredentialDeleted,
    CredentialFailure,
    CredentialListing,
    CredentialManager,
    CredentialNotFound,
    CredentialResolver,
    CredentialState,
    CredentialStored,
    CredentialStoreCorrupt,
    CredentialStoreFailure,
    CredentialStoreInsecure,
    CredentialStoreUnavailable,
    CredentialSubmission,
    InMemoryCredentialStore,
    InvalidCredentialReference,
    InvalidCredentialValue,
    KeyringCredentialStore,
    default_directory,
    select_credential_store,
)
from credentials.file_store import FILE_NAME, PosixProtection, UserFileCredentialStore
from credentials.windows import WindowsApiError, WindowsCredentialStore, private_problem

SENTINEL = "fake-SENTINEL-mp02-store-7f3a9c"
OTHER = "fake-SENTINEL-mp02-other-41d2e8"
_WINDOWS = sys.platform == "win32"


                                                                              


class FakeCredentialApi:
    """Stands in for the Windows Credential Manager: case-insensitive targets, optional failures."""

    def __init__(self, fail: dict[str, int] | None = None) -> None:
        self.entries: dict[str, tuple[str, str | None, bytes]] = {}
        self.fail = fail or {}

    def _check(self, name: str) -> None:
        if name in self.fail:
            raise WindowsApiError(f"Cred{name}", self.fail[name])

    def write(self, target: str, user_name: str, blob: bytes) -> None:
        self._check("write")
        self.entries[target.lower()] = (target, user_name, blob)

    def read(self, target: str) -> tuple[str | None, bytes] | None:
        self._check("read")
        entry = self.entries.get(target.lower())
        return None if entry is None else (entry[1], entry[2])

    def delete(self, target: str) -> bool:
        self._check("delete")
        return self.entries.pop(target.lower(), None) is not None

    def enumerate(self, pattern: str) -> list[tuple[str, str | None]]:
        self._check("enumerate")
        prefix = pattern.rstrip("*").lower()
        return [(target, user) for key, (target, user, _blob) in self.entries.items() if key.startswith(prefix)]


class KeyringLocked(Exception):
    pass


class FakeKeyring:
    """The subset of the ``keyring`` module API ARC uses."""

    class _Backend:
        def __init__(self, priority: float) -> None:
            self.priority = priority

    def __init__(self, *, priority: float = 1, locked: bool = False) -> None:
        self.values: dict[tuple[str, str], str] = {}
        self.priority = priority
        self.locked = locked

    def get_keyring(self) -> Any:
        return self._Backend(self.priority)

    def _guard(self) -> None:
        if self.locked:
            raise KeyringLocked(f"locked while holding {SENTINEL}")

    def get_password(self, service: str, user: str) -> str | None:
        self._guard()
        return self.values.get((service, user))

    def set_password(self, service: str, user: str, value: str) -> None:
        self._guard()
        self.values[(service, user)] = value

    def delete_password(self, service: str, user: str) -> None:
        self._guard()
        del self.values[(service, user)]


class OpenProtection:
    """Creates ordinary files and verifies nothing: for testing write mechanics, never storage security."""

    def prepare_directory(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)

    def create_private_file(self, path: Path) -> int:
        return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)

    def verify_file(self, path: Path) -> None:
        return None


class RefusingProtection(OpenProtection):
    def prepare_directory(self, path: Path) -> None:
        raise CredentialStoreInsecure("the credential directory is accessible to other users")


def _stores(tmp_path: Path) -> dict[str, Any]:
    return {
        "memory": InMemoryCredentialStore(),
        "file": UserFileCredentialStore(tmp_path / "file", protection=OpenProtection()),
        "keyring": KeyringCredentialStore(FakeKeyring()),
        "windows": WindowsCredentialStore(api=FakeCredentialApi()),
    }


_KINDS = ["memory", "file", "keyring", "windows"]


def _exposed(error: BaseException) -> str:
    return "\n".join([str(error), repr(error), repr(error.args), "".join(traceback.format_exception(type(error), error, error.__traceback__))])


                                                                                         


@pytest.mark.parametrize("kind", _KINDS)
def test_store_resolve_replace_check_list_and_delete(kind: str, tmp_path: Path) -> None:
    store = _stores(tmp_path)[kind]
    assert store.references() == ()
    assert store.contains("openai-main") is False

    assert store.put("openai-main", SENTINEL) is False
    assert store.contains("openai-main") is True
    resolved = store.get("openai-main")
    assert isinstance(resolved, Credential) and resolved.reveal() == SENTINEL

    assert store.put("openai-main", OTHER) is True
    assert store.get("openai-main").reveal() == OTHER
    store.put("Local.Server_2", SENTINEL)
    assert store.references() == ("Local.Server_2", "openai-main")

    assert store.delete("openai-main") is True
    assert store.delete("openai-main") is False
    assert store.contains("openai-main") is False
    with pytest.raises(CredentialNotFound) as caught:
        store.get("openai-main")
    assert caught.value.reference == "openai-main" and caught.value.code == "not_found"
    assert store.references() == ("Local.Server_2",)


@pytest.mark.parametrize("kind", _KINDS)
def test_names_differing_only_in_case_collide(kind: str, tmp_path: Path) -> None:
    store = _stores(tmp_path)[kind]
    store.put("OpenAI", SENTINEL)
    for operation in (lambda: store.put("openai", OTHER), lambda: store.get("openai"), lambda: store.contains("OPENAI")):
        with pytest.raises(CredentialCollision):
            operation()
    assert store.get("OpenAI").reveal() == SENTINEL


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    "reference",
    ["../etc/passwd", "..", "a/b", "a\\b", "C:\\creds", "", " key", "key\n", "a b", "a\x00b", "x" * 65, "1key", "sk-abc", "sk_abc", SENTINEL + "/x", 5, None],
)
def test_invalid_references_are_refused_without_being_repeated(kind: str, reference: Any, tmp_path: Path) -> None:
    store = _stores(tmp_path)[kind]
    calls = [(store.put, (reference, SENTINEL)), (store.get, (reference,)), (store.contains, (reference,)), (store.delete, (reference,))]
    for operation, args in calls:
        with pytest.raises(InvalidCredentialReference) as caught:
            operation(*args)
        assert caught.value.reference is None
        if isinstance(reference, str) and len(reference) > 5:
            assert reference not in _exposed(caught.value)
        assert SENTINEL not in _exposed(caught.value)
    assert not (tmp_path / "file" / FILE_NAME).exists()


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("value", ["", f" {SENTINEL}", f"{SENTINEL}\n", f"{SENTINEL}\x00", "x" * 2049, 42, None])
def test_invalid_values_are_refused_without_being_repeated(kind: str, value: Any, tmp_path: Path) -> None:
    store = _stores(tmp_path)[kind]
    with pytest.raises(InvalidCredentialValue) as caught:
        store.put("cloud", value)
    assert caught.value.reference == "cloud"
    assert SENTINEL not in _exposed(caught.value) and "x" * 64 not in _exposed(caught.value)
    assert store.contains("cloud") is False


def test_the_workspace_and_the_stores_share_one_reference_rule() -> None:
    from config.workspace import WorkspaceConfigError, validate_config

    def provider(reference: str) -> dict[str, Any]:
        cloud = {"kind": "openai_compatible", "locality": "remote", "base_url": "https://api.example.invalid/v1", "credential": reference}
        return {"schema_version": 1, "providers": {"cloud": cloud}}

    assert validate_config(provider("Cloud.Key_2")).providers["cloud"].credential == "Cloud.Key_2"
    for reference in ("cloud-key\n", "../cloud", "sk-cloud"):
        with pytest.raises(WorkspaceConfigError):
            validate_config(provider(reference))
        with pytest.raises(InvalidCredentialReference):
            InMemoryCredentialStore().put(reference, SENTINEL)


def test_a_credential_is_redacted_and_cannot_be_pickled_or_copied() -> None:
    import copy

    credential = Credential(SENTINEL)
    assert SENTINEL not in f"{credential!r} {credential!s} {credential}"
    for attempt in (lambda: pickle.dumps(credential), lambda: copy.copy(credential), lambda: copy.deepcopy(credential)):
        with pytest.raises(TypeError):
            attempt()
    with pytest.raises(TypeError):
        json.dumps({"key": credential})


def test_the_resolver_and_manager_expose_no_store_or_value() -> None:
    store = InMemoryCredentialStore()
    store.put("cloud", SENTINEL)
    resolver, manager = CredentialResolver(store), CredentialManager(store)
    assert {name for name in dir(manager) if not name.startswith("_")} == {"backend", "delete", "list", "status", "store", "submit"}
    assert {name for name in dir(resolver) if not name.startswith("_")} == {"backend", "exists", "resolve"}
    for item in (store, resolver, manager):
        assert SENTINEL not in repr(item)
    for item in (resolver, manager):
        with pytest.raises(TypeError):
            pickle.dumps(item)


                                                                                           


def test_the_file_store_writes_atomically_and_keeps_the_previous_file_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = UserFileCredentialStore(tmp_path / "creds", protection=OpenProtection())
    store.put("cloud", SENTINEL)
    before = store.path.read_bytes()

    for name in ("replace", "fsync"):
        def broken(*args: Any, **kwargs: Any) -> Any:
            raise OSError(f"disk full while writing {OTHER}")

        with monkeypatch.context() as patch:
            patch.setattr(os, name, broken)
            with pytest.raises(CredentialStoreFailure) as caught:
                store.put("cloud", OTHER)
        assert caught.value.__context__ is None
        assert OTHER not in _exposed(caught.value) and SENTINEL not in _exposed(caught.value)
        assert store.path.read_bytes() == before
        assert store.get("cloud").reveal() == SENTINEL
        assert list(store.directory.glob("*.tmp")) == []


def test_a_temporary_file_left_by_a_crash_is_removed_by_the_next_write(tmp_path: Path) -> None:
    store = UserFileCredentialStore(tmp_path / "creds", protection=OpenProtection())
    store.put("cloud", SENTINEL)
    leftover = store.directory / f".{FILE_NAME}.0123456789abcdef.tmp"
    leftover.write_bytes(b'{"partial": ')
    assert store.get("cloud").reveal() == SENTINEL
    store.put("local", OTHER)
    assert not leftover.exists()


@pytest.mark.parametrize(
    "content",
    [
        b'{"version": 1, "credentials": {"cloud": {"reference": "cloud", "value": "' + SENTINEL.encode() + b'"',
        b"\xff\xfe" + SENTINEL.encode(),
        json.dumps({"version": 2, "credentials": {}}).encode(),
        json.dumps({"version": 1, "credentials": {"cloud": {"reference": "Cloud2", "value": SENTINEL}}}).encode(),
        json.dumps({"version": 1, "credentials": {"cloud": {"reference": "cloud", "value": SENTINEL, "note": "x"}}}).encode(),
        json.dumps({"version": 1, "credentials": {"../x": {"reference": "../x", "value": SENTINEL}}}).encode(),
        json.dumps({"version": 1, "credentials": {"cloud": {"reference": "cloud", "value": SENTINEL + "\n"}}}).encode(),
        json.dumps({"version": 1, "credentials": [SENTINEL]}).encode(),
        json.dumps([SENTINEL]).encode(),
    ],
)
def test_malformed_file_data_fails_closed_and_is_never_overwritten(tmp_path: Path, content: bytes) -> None:
    store = UserFileCredentialStore(tmp_path / "creds", protection=OpenProtection())
    store.directory.mkdir(parents=True)
    store.path.write_bytes(content)
    for operation in (lambda: store.get("cloud"), lambda: store.references(), lambda: store.put("other", OTHER), lambda: store.delete("cloud")):
        with pytest.raises(CredentialStoreCorrupt) as caught:
            operation()
        assert caught.value.__context__ is None
        assert SENTINEL not in _exposed(caught.value)
    assert store.path.read_bytes() == content


def test_the_file_store_refuses_a_directory_inside_a_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    for inside in (workspace, workspace / ".arc" / "credentials"):
        with pytest.raises(CredentialStoreInsecure, match="outside"):
            UserFileCredentialStore(inside, exclude=[workspace], protection=OpenProtection())
    UserFileCredentialStore(tmp_path / "elsewhere", exclude=[workspace], protection=OpenProtection())


def test_storage_whose_protection_cannot_be_established_is_not_used(tmp_path: Path) -> None:
    store = UserFileCredentialStore(tmp_path / "creds", protection=RefusingProtection())
    for operation in (lambda: store.put("cloud", SENTINEL), lambda: store.get("cloud"), lambda: store.references()):
        with pytest.raises(CredentialStoreInsecure):
            operation()
    assert not (tmp_path / "creds" / FILE_NAME).exists()


def test_the_default_directory_is_per_user_and_outside_the_repository(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert default_directory("win32") == tmp_path / "local" / "ARC" / "credentials"
    assert default_directory("linux") == tmp_path / "xdg" / "arc" / "credentials"
    assert default_directory("darwin") == Path.home() / "Library" / "Application Support" / "ARC" / "credentials"
    repository = Path(__file__).resolve().parents[2]
    for platform in ("win32", "linux", "darwin"):
        assert repository not in default_directory(platform).parents


@pytest.mark.parametrize(
    "sddl, problem",
    [
        ("O:S-1-5-21-1D:P(A;;FA;;;S-1-5-21-1)", None),
        ("O:S-1-5-21-1D:PAI(A;OICI;FA;;;S-1-5-21-1)(D;;FA;;;WD)", None),
        ("O:BAD:P(A;;FA;;;S-1-5-21-1)", "not owned"),
        ("O:S-1-5-21-1D:AI(A;;FA;;;S-1-5-21-1)", "inherits"),
        ("O:S-1-5-21-1D:P(A;;FA;;;S-1-5-21-1)(A;;FR;;;WD)", "another account"),
        ("O:S-1-5-21-1D:P(A;OICIID;FA;;;SY)", "another account"),
        ("O:S-1-5-21-1D:NO_ACCESS_CONTROL", "inherits"),
        ("O:S-1-5-21-1", "no access control list"),
    ],
)
def test_windows_descriptors_are_accepted_only_when_owner_only(sddl: str, problem: str | None) -> None:
    found = private_problem(sddl, "S-1-5-21-1")
    assert (found is None) if problem is None else (found is not None and problem in found)


@pytest.mark.skipif(not _WINDOWS, reason="Windows ACLs")
def test_windows_file_store_creates_owner_only_directory_and_file(tmp_path: Path) -> None:
    from credentials.windows import current_user_sid, security_sddl

    store = UserFileCredentialStore(tmp_path / "creds")
    store.put("cloud", SENTINEL)
    sid = current_user_sid()
    for path in (store.directory, store.path):
        assert private_problem(security_sddl(path), sid) is None
    assert store.get("cloud").reveal() == SENTINEL
    store.put("cloud", OTHER)
    assert private_problem(security_sddl(store.path), sid) is None
    assert list(store.directory.glob("*.tmp")) == []


@pytest.mark.skipif(not _WINDOWS, reason="Windows ACLs")
def test_windows_restricts_an_existing_directory_that_inherits_access(tmp_path: Path) -> None:
    from credentials.windows import current_user_sid, security_sddl

    existing = tmp_path / "existing"
    existing.mkdir()
    assert private_problem(security_sddl(existing), current_user_sid()) is not None
    UserFileCredentialStore(existing).put("cloud", SENTINEL)
    assert private_problem(security_sddl(existing), current_user_sid()) is None


@pytest.mark.skipif(not _WINDOWS, reason="Windows ACLs")
def test_windows_refuses_a_credential_file_readable_by_others_or_written_without_protection(tmp_path: Path) -> None:
    from credentials import windows

    store = UserFileCredentialStore(tmp_path / "creds")
    store.put("cloud", SENTINEL)
    sid = windows.current_user_sid()
    with windows._Descriptor(f"D:P(A;;FA;;;{sid})(A;;FR;;;WD)") as descriptor:
        assert windows._advapi32.SetFileSecurityW(str(store.path), 0x4 | 0x80000000, descriptor.pointer)
    with pytest.raises(CredentialStoreInsecure, match="another account") as caught:
        store.get("cloud")
    assert SENTINEL not in _exposed(caught.value)

    store.path.unlink()
    store.path.write_text(json.dumps({"version": 1, "credentials": {}}), encoding="utf-8")
    with pytest.raises(CredentialStoreInsecure, match="inherits"):
        store.references()
    with pytest.raises(CredentialStoreInsecure):
        store.put("cloud", OTHER)


@pytest.mark.skipif(_WINDOWS, reason="POSIX modes")
def test_posix_file_store_uses_0700_and_0600_and_refuses_wider_modes(tmp_path: Path) -> None:
    store = UserFileCredentialStore(tmp_path / "creds", protection=PosixProtection())
    store.put("cloud", SENTINEL)
    assert os.stat(store.directory).st_mode & 0o777 == 0o700
    assert os.stat(store.path).st_mode & 0o777 == 0o600
    os.chmod(store.path, 0o644)
    with pytest.raises(CredentialStoreInsecure, match="other users"):
        store.get("cloud")
    os.chmod(store.path, 0o600)
    os.chmod(store.directory, 0o755)
    assert store.get("cloud").reveal() == SENTINEL
    assert os.stat(store.directory).st_mode & 0o777 == 0o700


@pytest.mark.skipif(_WINDOWS, reason="POSIX links")
def test_posix_file_store_refuses_a_linked_file(tmp_path: Path) -> None:
    store = UserFileCredentialStore(tmp_path / "creds", protection=PosixProtection())
    store.put("cloud", SENTINEL)
    target = tmp_path / "elsewhere.json"
    os.replace(store.path, target)
    os.symlink(target, store.path)
    with pytest.raises(CredentialStoreInsecure, match="regular file"):
        store.get("cloud")


                                                                                                


def test_os_store_failures_are_typed_and_carry_no_value() -> None:
    unavailable = WindowsCredentialStore(api=FakeCredentialApi(fail={"read": 1312, "enumerate": 1312}))
    with pytest.raises(CredentialStoreUnavailable, match="no logon session"):
        unavailable.get("cloud")
    failing = WindowsCredentialStore(api=FakeCredentialApi(fail={"write": 5}))
    with pytest.raises(CredentialStoreFailure, match="Windows error 5") as caught:
        failing.put("cloud", SENTINEL)
    assert caught.value.__context__ is None and SENTINEL not in _exposed(caught.value)

    locked = KeyringCredentialStore(FakeKeyring(locked=True))
    with pytest.raises(CredentialStoreUnavailable, match="KeyringLocked") as caught:
        locked.put("cloud", SENTINEL)
    assert caught.value.__context__ is None and SENTINEL not in _exposed(caught.value)


def test_corrupt_os_store_entries_are_reported() -> None:
    api = FakeCredentialApi()
    store = WindowsCredentialStore(api=api)
    api.entries["arc:credential:cloud"] = ("ARC:credential:cloud", "cloud", b"\xff\xfe")
    with pytest.raises(CredentialStoreCorrupt):
        store.get("cloud")
    api.entries["arc:credential:other"] = ("ARC:credential:other", "../x", b"v")
    with pytest.raises(CredentialStoreCorrupt):
        store.references()
    keyring = FakeKeyring()
    keyring.values[("arc", KeyringCredentialStore.INDEX)] = json.dumps({"x": "../y"})
    with pytest.raises(CredentialStoreCorrupt):
        KeyringCredentialStore(keyring).references()


def test_the_os_store_is_selected_when_it_works() -> None:
    api = FakeCredentialApi()
    selection = select_credential_store(platform="win32", windows_api=api)
    assert selection.describe() == {"backend": "windows_credential_manager", "fallback_reason": None}
    selection.store.put("cloud", SENTINEL)
    assert next(iter(api.entries.values()))[:2] == ("ARC:credential:cloud", "cloud")
    keyring = select_credential_store(platform="linux", keyring_module=FakeKeyring())
    assert keyring.backend == "keyring" and keyring.fallback_reason is None


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"platform": "win32", "windows_api": FakeCredentialApi(fail={"enumerate": 1312})}, "no logon session"),
        ({"platform": "linux", "keyring_module": FakeKeyring(priority=0)}, "no usable backend"),
        ({"platform": "linux", "keyring_module": FakeKeyring(locked=True)}, "KeyringLocked"),
    ],
)
def test_an_unusable_os_store_is_refused_unless_the_file_fallback_is_allowed(
    options: dict[str, Any], reason: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(CredentialStoreUnavailable, match=reason):
        select_credential_store(**options)
    caplog.set_level(logging.WARNING)
    selection = select_credential_store(allow_file_fallback=True, directory=tmp_path / "creds", **options)
    assert selection.backend == "user_file" and reason in (selection.fallback_reason or "")
    assert "user-only file store" in caplog.text and reason in caplog.text
    assert SENTINEL not in caplog.text


def test_without_keyring_installed_a_non_windows_platform_needs_the_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("credentials.store.load_keyring", lambda: None)
    with pytest.raises(CredentialStoreUnavailable, match="keyring package is not installed"):
        select_credential_store(platform="linux")
    selection = select_credential_store(platform="linux", allow_file_fallback=True, directory=tmp_path / "c", exclude=[tmp_path / "ws"])
    assert isinstance(selection.store, UserFileCredentialStore)


@pytest.mark.skipif(os.environ.get("ARC_OS_CREDENTIAL_TEST") != "1" or not _WINDOWS, reason="Set ARC_OS_CREDENTIAL_TEST=1 on Windows to exercise the real Credential Manager")
def test_the_real_windows_credential_manager_round_trip() -> None:
    namespace = "ARCTEST" + uuid.uuid4().hex[:12]
    store = WindowsCredentialStore(namespace=namespace)
    try:
        assert store.references() == ()
        assert store.put("cloud", SENTINEL) is False
        assert store.get("cloud").reveal() == SENTINEL
        assert store.put("cloud", OTHER) is True and store.get("cloud").reveal() == OTHER
        with pytest.raises(CredentialCollision):
            store.get("CLOUD")
        assert store.references() == ("cloud",)
    finally:
        store.delete("cloud")
    assert store.references() == () and store.contains("cloud") is False


                                                                                              


def _dumps(response: Any) -> str:
    return response.model_dump_json() + json.dumps(response.model_dump(mode="json")) + repr(response)


def test_management_responses_carry_names_and_state_only(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    manager = CredentialManager(InMemoryCredentialStore())

    stored = manager.store("cloud", SENTINEL)
    assert isinstance(stored, CredentialStored)
    assert stored.model_dump() == {"ok": True, "operation": "store", "reference": "cloud", "configured": True, "replaced": False, "backend": "memory"}

    again = manager.store("cloud", OTHER)
    assert isinstance(again, CredentialFailure) and again.code == "already_configured"
    replaced = manager.submit(CredentialSubmission(reference="cloud", secret=SecretStr(OTHER), replace=True))
    assert isinstance(replaced, CredentialStored) and replaced.replaced is True

    manager.store("local-server", SENTINEL)
    listing = manager.list()
    assert isinstance(listing, CredentialListing)
    assert listing.model_dump() == {
        "ok": True,
        "operation": "list",
        "backend": "memory",
        "credentials": ({"reference": "cloud", "configured": True}, {"reference": "local-server", "configured": True}),
    }
    status = manager.status("cloud")
    assert isinstance(status, CredentialState) and status.configured is True

    deleted = manager.delete("cloud")
    assert isinstance(deleted, CredentialDeleted) and deleted.model_dump() == {
        "ok": True, "operation": "delete", "reference": "cloud", "deleted": True, "backend": "memory",
    }
    assert manager.status("cloud").configured is False  # type: ignore[union-attr]

    for response in (stored, again, replaced, listing, status, deleted):
        assert SENTINEL not in _dumps(response) and OTHER not in _dumps(response)
    assert SENTINEL not in caplog.text and OTHER not in caplog.text
    assert "credential cloud stored in memory" in caplog.text


def test_management_failures_never_repeat_the_value_or_an_invalid_name(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    manager = CredentialManager(InMemoryCredentialStore())
    bad_value = manager.store("cloud", f"{SENTINEL}\n")
    assert isinstance(bad_value, CredentialFailure)
    assert (bad_value.code, bad_value.reference) == ("invalid_value", "cloud")
    pasted_as_name = manager.store(SENTINEL + "/", OTHER)
    assert isinstance(pasted_as_name, CredentialFailure)
    assert (pasted_as_name.code, pasted_as_name.reference) == ("invalid_reference", None)
    for response in (bad_value, pasted_as_name, manager.delete(SENTINEL + "/"), manager.status("sk-" + SENTINEL)):
        assert response.ok is False
        assert SENTINEL not in _dumps(response) and OTHER not in _dumps(response)
    assert SENTINEL not in caplog.text and OTHER not in caplog.text


def test_management_reports_store_failures_by_type_only(caplog: pytest.LogCaptureFixture) -> None:
    class Broken(InMemoryCredentialStore):
        def put(self, reference: str, value: str) -> bool:
            raise RuntimeError(f"backend echoed {value}")

        def references(self) -> tuple[str, ...]:
            raise CredentialStoreUnavailable("the OS credential store is unavailable during listing (KeyringLocked)")

    caplog.set_level(logging.DEBUG)
    manager = CredentialManager(Broken())
    failed = manager.store("cloud", SENTINEL)
    assert isinstance(failed, CredentialFailure)
    assert (failed.code, failed.message) == ("store_failed", "the credential store failed (RuntimeError)")
    listing = manager.list()
    assert isinstance(listing, CredentialFailure) and listing.code == "store_unavailable"
    assert SENTINEL not in _dumps(failed) + _dumps(listing) + caplog.text


def test_response_schemas_have_no_field_that_could_hold_a_value() -> None:
    from credentials.management import CredentialStatus

    expected = {
        CredentialStored: {"ok", "operation", "reference", "configured", "replaced", "backend"},
        CredentialDeleted: {"ok", "operation", "reference", "deleted", "backend"},
        CredentialState: {"ok", "operation", "reference", "configured", "backend"},
        CredentialListing: {"ok", "operation", "backend", "credentials"},
        CredentialStatus: {"reference", "configured"},
        CredentialFailure: {"ok", "operation", "reference", "code", "message"},
    }
    for model, fields in expected.items():
        assert set(model.model_fields) == fields
        assert set(model.model_json_schema()["properties"]) == fields
        assert model.model_config.get("extra") == "forbid"
        with pytest.raises(Exception):
            model.model_validate({**{name: None for name in fields}, "secret": SENTINEL})


def test_a_submission_masks_its_secret_everywhere_it_is_rendered() -> None:
    submission = CredentialSubmission(reference="cloud", secret=SecretStr(SENTINEL))
    rendered = [repr(submission), str(submission), submission.model_dump_json(), json.dumps(submission.model_dump(mode="json"))]
    assert all(SENTINEL not in text for text in rendered)
    assert submission.secret.get_secret_value() == SENTINEL

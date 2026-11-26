"""Windows protection: the Credential Manager store and owner-only ACLs for the fallback file.

Both use ``advapi32`` through ``ctypes``; no extra package. The module imports
on every platform, and its Windows calls raise ``CredentialStoreUnavailable``
elsewhere.

Credential Manager entries are generic credentials named
``<namespace>:credential:<lowercased reference>``, persisted for this user on
this machine (``CRED_PERSIST_LOCAL_MACHINE``, not roamed). The exact reference
is kept as the entry's user name, so names differing only in case are detected
as a collision. Values are UTF-8, at most 2048 bytes (the API's limit is 2560).

File ACLs: directories and files are created with the security descriptor
``O:<user SID>D:P(A;...;FA;;;<user SID>)``: owned by the user, a protected DACL
with one entry granting the user full access, so nothing is inherited from the
profile. ``private_problem`` checks an existing object's descriptor: the user
owns it, the DACL is protected, and every entry other than a deny names the user.
"""

from __future__ import annotations

import ctypes
import os
import re
import stat
import sys
import time
from pathlib import Path
from typing import Any

from credentials.errors import (
    CredentialStoreCorrupt,
    CredentialStoreFailure,
    CredentialStoreInsecure,
    CredentialStoreUnavailable,
)
from credentials.reference import is_reference, reference_key, value_problem
from credentials.store import check_reference, check_value, collision, not_found
from credentials.secret import Credential

_ERROR_NOT_FOUND = 1168
_ERROR_ALREADY_EXISTS = 183
_UNAVAILABLE = {50: "not supported", 1312: "no logon session", 1058: "service disabled"}
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_OWNER_SECURITY_INFORMATION = 0x1
_DACL_SECURITY_INFORMATION = 0x4
_PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
_SDDL_REVISION_1 = 1
_GENERIC_WRITE = 0x40000000
_CREATE_NEW = 1
_FILE_ATTRIBUTE_NORMAL = 0x80
_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2
_CRED_PERSIST_ENTERPRISE = 3
_DENY_TYPES = {"D", "OD", "XD"}


class WindowsApiError(Exception):
    def __init__(self, stage: str, code: int) -> None:
        super().__init__(f"{stage} failed (Windows error {code})")
        self.stage = stage
        self.code = code


def private_problem(sddl: str, user_sid: str) -> str | None:
    """Why the descriptor ``sddl`` (owner and DACL) is not owner-only for ``user_sid``; None when it is."""
    owner = re.match(r"O:(.*?)(?=G:|D:|S:|$)", sddl)
    if owner is None or owner.group(1) != user_sid:
        return "it is not owned by the current user"
    dacl = re.search(r"D:([A-Z]*)((?:\([^)]*\))*)", sddl)
    if dacl is None:
        return "it has no access control list"
    if "P" not in dacl.group(1) or "NO_ACCESS_CONTROL" in sddl:
        return "its access control list inherits entries from its parent"
    for ace in re.findall(r"\(([^)]*)\)", dacl.group(2)):
        fields = ace.split(";")
        if len(fields) < 6:
            return "its access control list is malformed"
        if fields[0] not in _DENY_TYPES and fields[5] != user_sid:
            return "it grants access to another account"
    return None


if sys.platform == "win32":
    from ctypes import wintypes

    _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("nLength", wintypes.DWORD), ("lpSecurityDescriptor", ctypes.c_void_p), ("bInheritHandle", wintypes.BOOL)]

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    class _CREDENTIALW(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR),
            ("Comment", wintypes.LPWSTR),
            ("LastWritten", _FILETIME),
            ("CredentialBlobSize", wintypes.DWORD),
            ("CredentialBlob", ctypes.c_void_p),
            ("Persist", wintypes.DWORD),
            ("AttributeCount", wintypes.DWORD),
            ("Attributes", ctypes.c_void_p),
            ("TargetAlias", wintypes.LPWSTR),
            ("UserName", wintypes.LPWSTR),
        ]

    _PCREDENTIALW = ctypes.POINTER(_CREDENTIALW)

    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    _kernel32.LocalFree.restype = ctypes.c_void_p
    _kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_SECURITY_ATTRIBUTES),
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    _kernel32.CreateFileW.restype = wintypes.HANDLE
    _kernel32.CreateDirectoryW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(_SECURITY_ATTRIBUTES)]
    _advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    _advapi32.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    _advapi32.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
    _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.ULONG),
    ]
    _advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(wintypes.LPWSTR), ctypes.POINTER(wintypes.ULONG),
    ]
    _advapi32.GetFileSecurityW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    _advapi32.SetFileSecurityW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p]
    _advapi32.CredWriteW.argtypes = [_PCREDENTIALW, wintypes.DWORD]
    _advapi32.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_PCREDENTIALW)]
    _advapi32.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    _advapi32.CredEnumerateW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(ctypes.POINTER(_PCREDENTIALW))]
    _advapi32.CredFree.argtypes = [ctypes.c_void_p]

    _INVALID_HANDLE = wintypes.HANDLE(-1).value


def _require_windows() -> None:
    if sys.platform != "win32":
        raise CredentialStoreUnavailable("the Windows credential APIs are only available on Windows")


def _fail(stage: str) -> WindowsApiError:
    return WindowsApiError(stage, ctypes.get_last_error())  # type: ignore[attr-defined]


def current_user_sid() -> str:
    _require_windows()
    token = wintypes.HANDLE()
    if not _advapi32.OpenProcessToken(_kernel32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):
        raise _fail("OpenProcessToken")
    try:
        size = wintypes.DWORD()
        _advapi32.GetTokenInformation(token, 1, None, 0, ctypes.byref(size))
        buffer = ctypes.create_string_buffer(size.value)
        if not _advapi32.GetTokenInformation(token, 1, buffer, size, ctypes.byref(size)):
            raise _fail("GetTokenInformation")
        sid_pointer = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_void_p))[0]
        text = wintypes.LPWSTR()
        if not _advapi32.ConvertSidToStringSidW(sid_pointer, ctypes.byref(text)):
            raise _fail("ConvertSidToStringSidW")
        try:
            return str(text.value)
        finally:
            _kernel32.LocalFree(text)
    finally:
        _kernel32.CloseHandle(token)


class _Descriptor:
    """A self-relative security descriptor built from SDDL, freed on exit."""

    def __init__(self, sddl: str) -> None:
        self.pointer = ctypes.c_void_p()
        if not _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, _SDDL_REVISION_1, ctypes.byref(self.pointer), None):
            raise _fail("ConvertStringSecurityDescriptorToSecurityDescriptorW")

    def attributes(self) -> Any:
        attributes = _SECURITY_ATTRIBUTES()
        attributes.nLength = ctypes.sizeof(_SECURITY_ATTRIBUTES)
        attributes.lpSecurityDescriptor = self.pointer
        attributes.bInheritHandle = False
        return attributes

    def __enter__(self) -> "_Descriptor":
        return self

    def __exit__(self, *exc: Any) -> None:
        _kernel32.LocalFree(self.pointer)


def security_sddl(path: Path) -> str:
    """Owner and DACL of ``path`` as SDDL."""
    _require_windows()
    information = _OWNER_SECURITY_INFORMATION | _DACL_SECURITY_INFORMATION
    needed = wintypes.DWORD()
    _advapi32.GetFileSecurityW(str(path), information, None, 0, ctypes.byref(needed))
    if needed.value == 0:
        raise _fail("GetFileSecurityW")
    buffer = ctypes.create_string_buffer(needed.value)
    if not _advapi32.GetFileSecurityW(str(path), information, buffer, needed, ctypes.byref(needed)):
        raise _fail("GetFileSecurityW")
    text = wintypes.LPWSTR()
    if not _advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW(buffer, _SDDL_REVISION_1, information, ctypes.byref(text), None):
        raise _fail("ConvertSecurityDescriptorToStringSecurityDescriptorW")
    try:
        return str(text.value)
    finally:
        _kernel32.LocalFree(text)


class WindowsProtection:
    """Owner-only ACLs for the fallback file store. See the module notes."""

    def __init__(self) -> None:
        _require_windows()
        self._sid: str | None = None

    @property
    def sid(self) -> str:
        if self._sid is None:
            self._sid = self._guard("reading the current user", current_user_sid)
        return self._sid

    @staticmethod
    def _guard(stage: str, call: Any, *args: Any) -> Any:
        failure: str | None = None
        try:
            return call(*args)
        except WindowsApiError as exc:
            failure = f"{exc.stage}, Windows error {exc.code}"
        except OSError as exc:
            failure = type(exc).__name__
        raise CredentialStoreInsecure(f"owner-only access could not be established while {stage} ({failure})")

    def _check(self, path: Path, what: str) -> None:
        if self._is_link(path):
            raise CredentialStoreInsecure(f"the credential {what} is a link or junction")
        problem = private_problem(self._guard(f"checking the credential {what}", security_sddl, path), self.sid)
        if problem is not None:
            raise CredentialStoreInsecure(f"the credential {what} is not restricted to the current user: {problem}")

    @staticmethod
    def _is_link(path: Path) -> bool:
        info = os.lstat(path)
        return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)

    def prepare_directory(self, path: Path) -> None:
        self._guard("creating the parent directory", lambda: path.parent.mkdir(parents=True, exist_ok=True))
        sid = self.sid

        def create() -> bool:
            with _Descriptor(f"O:{sid}D:P(A;OICI;FA;;;{sid})") as descriptor:
                attributes = descriptor.attributes()
                if _kernel32.CreateDirectoryW(str(path), ctypes.byref(attributes)):
                    return True
                error = ctypes.get_last_error()  # type: ignore[attr-defined]
                if error != _ERROR_ALREADY_EXISTS:
                    raise WindowsApiError("CreateDirectoryW", error)
                return False

        if self._guard("creating the credential directory", create):
            self._check(path, "directory")
            return
        if not path.is_dir() or self._is_link(path):
            raise CredentialStoreInsecure("the credential directory is not a plain directory")
        problem = private_problem(self._guard("checking the credential directory", security_sddl, path), sid)
        if problem is not None:

            def restrict() -> None:
                with _Descriptor(f"D:P(A;OICI;FA;;;{sid})") as descriptor:
                    if not _advapi32.SetFileSecurityW(str(path), _DACL_SECURITY_INFORMATION | _PROTECTED_DACL_SECURITY_INFORMATION, descriptor.pointer):
                        raise _fail("SetFileSecurityW")

            self._guard("restricting the credential directory", restrict)
        self._check(path, "directory")

    def create_private_file(self, path: Path) -> int:
        import msvcrt

        sid = self.sid

        def create() -> int:
            with _Descriptor(f"O:{sid}D:P(A;;FA;;;{sid})") as descriptor:
                attributes = descriptor.attributes()
                handle = _kernel32.CreateFileW(str(path), _GENERIC_WRITE, 0, ctypes.byref(attributes), _CREATE_NEW, _FILE_ATTRIBUTE_NORMAL, None)
                if handle in (None, _INVALID_HANDLE):
                    raise _fail("CreateFileW")
            return msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY)

        return self._guard("creating a private file", create)

    def verify_file(self, path: Path) -> None:
        if not path.is_file():
            raise CredentialStoreInsecure("the credential file is not a regular file")
        self._check(path, "file")




class CredentialManagerApi:
    """Thin wrapper over CredWriteW, CredReadW, CredDeleteW and CredEnumerateW for generic credentials."""

    def __init__(self) -> None:
        _require_windows()

    def write(self, target: str, user_name: str, blob: bytes) -> None:
        buffer = ctypes.create_string_buffer(blob, len(blob))
        credential = _CREDENTIALW()
        credential.Type = _CRED_TYPE_GENERIC
        credential.TargetName = target
        credential.Comment = "ARC model provider credential"
        credential.CredentialBlobSize = len(blob)
        credential.CredentialBlob = ctypes.cast(buffer, ctypes.c_void_p)
                                                                               
                                                                                          
        credential.Persist = _CRED_PERSIST_LOCAL_MACHINE
        credential.UserName = user_name
        try:
            if not _advapi32.CredWriteW(ctypes.byref(credential), 0):
                raise _fail("CredWriteW")
        finally:
            ctypes.memset(buffer, 0, len(blob))

    def read(self, target: str) -> tuple[str | None, bytes] | None:
        pointer = _PCREDENTIALW()
        if not _advapi32.CredReadW(target, _CRED_TYPE_GENERIC, 0, ctypes.byref(pointer)):
            error = ctypes.get_last_error()  # type: ignore[attr-defined]
            if error == _ERROR_NOT_FOUND:
                return None
            raise WindowsApiError("CredReadW", error)
        try:
            entry = pointer.contents
            return entry.UserName, ctypes.string_at(entry.CredentialBlob, entry.CredentialBlobSize)
        finally:
            _advapi32.CredFree(pointer)

    def delete(self, target: str) -> bool:
        if _advapi32.CredDeleteW(target, _CRED_TYPE_GENERIC, 0):
            return True
        error = ctypes.get_last_error()  # type: ignore[attr-defined]
        if error == _ERROR_NOT_FOUND:
            return False
        raise WindowsApiError("CredDeleteW", error)

    def enumerate(self, pattern: str) -> list[tuple[str, str | None]]:
        count = wintypes.DWORD()
        entries = ctypes.POINTER(_PCREDENTIALW)()
        if not _advapi32.CredEnumerateW(pattern, 0, ctypes.byref(count), ctypes.byref(entries)):
            error = ctypes.get_last_error()  # type: ignore[attr-defined]
            if error == _ERROR_NOT_FOUND:
                return []
            raise WindowsApiError("CredEnumerateW", error)
        try:
            return [(entries[index].contents.TargetName, entries[index].contents.UserName) for index in range(count.value)]
        finally:
            _advapi32.CredFree(entries)


class WindowsCredentialStore:
    """Credentials in the Windows Credential Manager for the current user. ``api`` is injectable for tests."""

    backend = "windows_credential_manager"

    def __init__(self, *, api: Any = None, namespace: str = "ARC") -> None:
        if not is_reference(namespace):
            raise ValueError("namespace must be a reference-like name")
        self._api = api if api is not None else CredentialManagerApi()
        self.namespace = namespace

    def __repr__(self) -> str:
        return f"WindowsCredentialStore(namespace={self.namespace!r})"

    def _target(self, reference: str) -> str:
        return f"{self.namespace}:credential:{reference_key(reference)}"

    def _call(self, stage: str, name: str, *args: Any) -> Any:
        error: tuple[str, int] | None = None
        try:
            return getattr(self._api, name)(*args)
        except WindowsApiError as exc:
            error = (exc.stage, exc.code)
        if error[1] in _UNAVAILABLE:
            raise CredentialStoreUnavailable(f"the Windows Credential Manager is unavailable during {stage} ({_UNAVAILABLE[error[1]]})")
        raise CredentialStoreFailure(f"the Windows Credential Manager failed during {stage} ({error[0]}, Windows error {error[1]})")

    def _existing(self, reference: str) -> tuple[str | None, bytes] | None:
        entry = self._call("reading", "read", self._target(reference))
        if entry is not None and entry[0] != reference:
            raise collision(reference)
        return entry

    def put(self, reference: str, value: str) -> bool:
        check_reference(reference)
        check_value(value, reference)
        replaced = self._existing(reference) is not None
                                                                      
        if replaced:
            try:
                self._call("deleting", "delete", self._target(reference))
            except CredentialStoreFailure:
                pass
            replaced = True
        self._call("storing", "write", self._target(reference), reference, value.encode("utf-8"))
                                                                                    
        for attempt in range(6):
            if self._existing(reference) is not None:
                return replaced
            if attempt < 5:
                time.sleep(0.05 * (attempt + 1))
        raise CredentialStoreFailure(
            f"Windows Credential Manager accepted write for {reference!r} but the value is not readable"
        )

    def get(self, reference: str) -> Credential:
        check_reference(reference)
        entry = self._existing(reference)
        if entry is None:
            raise not_found(reference)
        value: str | None
        try:
            value = entry[1].decode("utf-8")
        except UnicodeDecodeError:
            value = None
        if value is None or value_problem(value) is not None:
            raise CredentialStoreCorrupt(f"the stored value for {reference!r} is malformed", reference=reference)
        return Credential(value)

    def contains(self, reference: str) -> bool:
        check_reference(reference)
        return self._existing(reference) is not None

    def delete(self, reference: str) -> bool:
        check_reference(reference)
        if self._existing(reference) is None:
            return False
        return bool(self._call("deleting", "delete", self._target(reference)))

    def references(self) -> tuple[str, ...]:
        prefix = f"{self.namespace}:credential:"
        found = []
        for target, user_name in self._call("listing", "enumerate", prefix + "*"):
            if not target.lower().startswith(prefix.lower()):
                continue
            if not is_reference(user_name) or target[len(prefix):] != reference_key(user_name):
                raise CredentialStoreCorrupt("an ARC entry in the Windows Credential Manager is malformed")
            found.append(user_name)
        return tuple(sorted(found))

"""Guarded adapters: each checks the policy first and touches the protected resource only when allowed.

ARC has no external literature connector or download path yet (``LT-02``,
``RT-02``). These adapters are the boundary those features must use: the
wrapped connector or fetch function is held privately and is never called after
a refusal.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from config.workspace import Workspace, dataset_identifier
from permissions.policy import PermissionAuthorizer

T = TypeVar("T")


class GuardedLiteratureSource:
    """An external literature connector behind ``literature_source`` grants.

    The connector needs ``search(query, **options)``, ``fetch_metadata(identifier)``
    and ``fetch_full_text(identifier)``; only the methods that are called must exist.
    """

    def __init__(self, name: str, connector: Any, authorizer: PermissionAuthorizer) -> None:
        if not isinstance(authorizer, PermissionAuthorizer):
            raise TypeError("authorizer must be a PermissionAuthorizer")
        self.name = name
        self._connector = connector
        self._authorizer = authorizer

    def _allowed(self, action: str) -> None:
        self._authorizer.require(self._authorizer.check_literature_source(self.name, action))

    def search(self, query: str, **options: Any) -> Any:
        self._allowed("search")
        return self._connector.search(query, **options)

    def fetch_metadata(self, identifier: str) -> Any:
        self._allowed("fetch_metadata")
        return self._connector.fetch_metadata(identifier)

    def fetch_full_text(self, identifier: str) -> Any:
        self._allowed("fetch_full_text")
        return self._connector.fetch_full_text(identifier)


class DatasetAccess:
    """Reads granted datasets inside one workspace. The file is not opened, or its path resolved, before the check."""

    def __init__(self, workspace: Workspace, authorizer: PermissionAuthorizer, *, max_bytes: int = 64 * 1024 * 1024) -> None:
        if not isinstance(authorizer, PermissionAuthorizer):
            raise TypeError("authorizer must be a PermissionAuthorizer")
        self.workspace = workspace
        self._authorizer = authorizer
        self.max_bytes = max_bytes

    def read_bytes(self, identifier: str) -> bytes:
        self._authorizer.require(self._authorizer.check_dataset(identifier))
        path = self.workspace.resolve(dataset_identifier(identifier))
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError("the granted dataset is not a regular file in the workspace")
        if path.stat().st_size > self.max_bytes:
            raise ValueError(f"the dataset is larger than {self.max_bytes} bytes")
        return path.read_bytes()

    def read_text(self, identifier: str, encoding: str = "utf-8") -> str:
        return self.read_bytes(identifier).decode(encoding)


class DownloadGate:
    """Runs a download only for a granted target. ``fetch`` is not called after a refusal."""

    def __init__(self, authorizer: PermissionAuthorizer) -> None:
        if not isinstance(authorizer, PermissionAuthorizer):
            raise TypeError("authorizer must be a PermissionAuthorizer")
        self._authorizer = authorizer

    def download(self, target: str, fetch: Callable[[], T]) -> T:
        self._authorizer.require(self._authorizer.check_download(target))
        return fetch()


class ExecutionGate:
    """Authorises a capability class and, when it runs code, its execution class."""

    def __init__(self, authorizer: PermissionAuthorizer) -> None:
        if not isinstance(authorizer, PermissionAuthorizer):
            raise TypeError("authorizer must be a PermissionAuthorizer")
        self._authorizer = authorizer

    def run(
        self,
        execution_class: str,
        start: Callable[[], T],
        *,
        capability_class: str | None = None,
        journal: Any = None,
        scope: Any = None,
        explicit: Any = None,
        requester: str = "execution_gate",
    ) -> T:
        if capability_class is not None:
            self._authorizer.require(self._authorizer.check_capability(capability_class))
        from permissions.authorization import (
            AuthorizationJournal,
            AuthorizationPersistenceError,
            AuthorizationRefused,
            ExplicitAuthorization,
            ExecutionScope,
            authorize_execution,
        )

        if (
            not isinstance(journal, AuthorizationJournal)
            or not isinstance(scope, ExecutionScope)
            or scope.execution_class != execution_class
            or (explicit is not None and not isinstance(explicit, ExplicitAuthorization))
        ):
            raise AuthorizationPersistenceError()
        record = authorize_execution(
            self._authorizer,
            journal=journal,
            requester=requester,
            scope=scope,
            explicit=explicit,
        )
        if record.decision != "approved":
            raise AuthorizationRefused(record)
        return start()

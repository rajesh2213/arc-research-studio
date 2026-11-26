# SPDX-License-Identifier: Apache-2.0
"""Start the local API.

The launch token is printed once on stdout for the process that started ARC.
It is not written to the projects directory. A non-loopback ``--bind`` prints
a warning on stderr. ``0.0.0.0`` and ``::`` are refused.

Usage: python -m api PROJECTS_DIRECTORY [PORT] [--bind ADDRESS]
"""

from __future__ import annotations

import sys
from pathlib import Path

from api.application import LocalApplication
from api.errors import ApiError
from api.http import LocalServer


def main(argv: list[str]) -> int:
    try:
        directory, port, host, allow_remote = _arguments(argv)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    application = LocalApplication(directory)
    try:
        server = LocalServer(application, port, host=host, allow_remote=allow_remote)
    except ApiError as exc:
        print(exc.message, file=sys.stderr, flush=True)
        return 2
    except OSError as exc:
        print(f"the bind address is not available: {exc.strerror or exc}", file=sys.stderr, flush=True)
        return 2
    if server.bind_warning:
        print(server.bind_warning, file=sys.stderr, flush=True)
    print(f"arc api listening on http://{server.bind_host}:{server.server_address[1]}", flush=True)
    print(f"ARC_LAUNCH_TOKEN={server.launch_token}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.stop()
    return 0


def _arguments(argv: list[str]) -> tuple[Path, int, str, bool]:
    args = list(argv[1:])
    host = "127.0.0.1"
    allow_remote = False
    if "--bind" in args:
        index = args.index("--bind")
        if index + 1 >= len(args):
            raise ValueError("usage: python -m api PROJECTS_DIRECTORY [PORT] [--bind ADDRESS]")
        host = args[index + 1]
        allow_remote = True
        del args[index : index + 2]
    if len(args) not in {1, 2}:
        raise ValueError("usage: python -m api PROJECTS_DIRECTORY [PORT] [--bind ADDRESS]")
    port = 8765 if len(args) == 1 else _port(args[1])
    return Path(args[0]), port, host, allow_remote


def _port(raw: str) -> int:
    if not raw.isdigit():
        raise ValueError("port is invalid")
    port = int(raw)
    if port < 0 or port > 65535:
        raise ValueError("port is invalid")
    return port


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

# ARC

ARC is a **local-first research workspace** for coordinating structured research with explicit human control. A Research Architect plans work across independent research agents; evidence, measurements, and claims stay tied to durable workspace records. Independent verification is separated from planning and synthesis: model agreement is not treated as proof.

ARC runs on a single operator machine by default. The API binds to loopback and uses a per-launch bearer token. It is not a multi-tenant or internet-exposed service.

## Architecture

- **Research Architect** — plans and coordinates research workstreams, hypotheses, and synthesis. It does not, by itself, certify claims as verified.
- **Independent agents and tools** — retrieve, draft, measure, and execute only under explicit grants and budgets you configure.
- **Attempts and execution grants** — protected work runs through attempt-bound, one-shot execution grants. Grants are not ambient authority.
- **Evidence and claims** — materials and claims are stored with provenance. Physical instruments require an external authoritative producer; ARC does not pretend to control a wet lab.
- **Verification** — verified status for claims is decided only through the verification decision path. Architect synthesis and verifier judgment remain separate. Discovery or breakthrough advertising stays denied unless recorded independence evidence allows it.

Autonomy defaults to asking before acting. Autonomous live execution remains restricted.

## Capabilities

- Conversation-first Research Studio with packaged UI
- Architect planning for portfolios, workstreams, and synthesis
- Governed Attempts with grant checks and recovery-aware settlement
- Measurement capture and evaluation records with provenance distinctions
- Local SQLite-backed projects under an operator-chosen directory
- Optional extras for embeddings, PostgreSQL, evaluation tooling, and training stacks

## Supported environment

| Item | Support |
| --- | --- |
| OS | Windows 10/11 verified for the documented install path |
| Python | 3.10.x only (`>=3.10,<3.11`) |
| Linux / macOS | Not claimed until clean-environment verification exists |
| Network | Loopback (`127.0.0.1`) by default |
| Deployment | Single-operator, self-hosted, local-first |

**Not claimed:** unsupervised open-ended discovery loops, multi-tenant SaaS hosting, hardened remote exposure, or a published package index release for this project.

## Installation

Node.js is not required for runtime use. The packaged UI ships inside the Python package (`src/api/ui_dist`).

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\arc.exe version
.\.venv\Scripts\arc.exe doctor --offline
.\.venv\Scripts\arc.exe ui arc-projects 8765
```

The PyPI distribution name is `arc-research` (the short name `arc` is already used by an unrelated package). The import layout and CLI command remain `arc`.

1. The process listens on `http://127.0.0.1:8765`.
2. It prints `ARC_LAUNCH_TOKEN=…` once — paste that into the UI pairing screen.
3. Projects live under the directory you pass to `arc ui`, not inside `site-packages`.

Optional extras are declared in `pyproject.toml` (`embeddings`, `postgres`, `ragas`, `training`, `chemistry`). None are required for the Research Studio shell.

Uninstall with `pip uninstall arc-research`. That does not delete project directories, SQLite stores, or credential stores.

## Configuration and providers

Configuration precedence is roughly: CLI / process environment → `<workspace>/arc-workspace.json` → built-in defaults.

- Credential **names** may appear in workspace settings; secret values stay in the OS credential store (or equivalent), not in workspace JSON.
- Providers are configured per workspace. Without a provider, planning features fail honestly rather than inventing results.
- Use scripted providers for tests and demos. They are not a basis for scientific claims.

See `.env.example` for common environment variable names. Do not commit a real `.env`.

## Security and local data

- Default bind is loopback; non-loopback bind is explicit opt-in and is **not** a hardened multi-user mode.
- Launch tokens are per process and printed once to stdout.
- Workspaces and corpora are local operator data. Keep them out of source control (`arc-projects/`, `ui/arc-projects/`).
- Offline backup is stop-then-copy (see `scripts/backup_workspace.py`). Hot transactional backup is not provided.

### Reporting vulnerabilities

Do not open a public issue with exploit detail, secrets, or private corpora. Prefer the repository’s private vulnerability reporting flow when enabled; otherwise contact a repository owner through a private channel. There is no dedicated security email published in this tree, and there is no committed response SLA.

## Development

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Useful checks:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\assert_packaging.py
```

Frontend changes (Node.js 18+ / npm 9+):

```powershell
cd ui
npm ci
npm test
npm run build
Remove-Item -Recurse -Force ..\src\api\ui_dist\*
Copy-Item -Recurse -Force dist\* ..\src\api\ui_dist\
cd ..
```

Packaged end-to-end checks live under `ui/e2e` and use ephemeral ports with scripted providers. Do not point them at personal workspaces.

`scripts/assert_packaging.py` checks legal files, UI asset parity between `ui/dist` and `src/api/ui_dist`, and rejects archives that embed workspace or secret path fragments.

## Contribution

- Prefer small, reviewable changes with tests for behavior you touch.
- Do not commit secrets, workspace data, virtualenvs, or unrelated generated trees.
- Keep Architect planning separate from verification authority in both code and docs.
- Do not weaken grant, settlement, autonomy, or verification tests to obtain green runs.

## License and notices

- Project license: Apache-2.0 (`LICENSE`)
- Attribution: `NOTICE`
- Third-party notices: `THIRD_PARTY_NOTICES.txt`

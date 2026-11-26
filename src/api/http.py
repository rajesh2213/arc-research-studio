"""Local HTTP server for the API.

The process binds to 127.0.0.1 unless the launcher passes an explicit
non-loopback address. Every route requires the per-launch token. A browser
request also needs a local Origin, and a state-changing browser request needs
the same token in ``X-ARC-CSRF``. There is no CORS header.

There is no route for ``develop_methods``, ``reproduce``, or a registered
computation. Those names are refused before dispatch.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from credentials.redaction import redact
from credentials.secret import Credential
from api.application import LocalApplication
from api.errors import ApiError
from api.product_boundary import FORBIDDEN_EXECUTION_SEGMENTS
from api.security import allowed_hosts, new_launch_token, resolve_bind, token_matches

MAX_BODY = 256 * 1024
MAX_MULTIPART_BODY = 33 * 1024 * 1024
_STATE_CHANGING = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_FORBIDDEN = FORBIDDEN_EXECUTION_SEGMENTS


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        application: LocalApplication,
        port: int = 0,
        *,
        host: str = "127.0.0.1",
        allow_remote: bool = False,
        ui_root: Path | None = None,
    ) -> None:
        decision = resolve_bind(host, allow_remote=allow_remote)
        self.application = application
        self.bind_host = decision.host
        self.bind_warning = decision.warning
        self.launch_token = new_launch_token()
        self._token_guard = Credential(self.launch_token)
        self._token_live = True
        self.ui_root = _ui_root(ui_root)
        super().__init__((decision.host, port), LocalHandler)

    def serve_in_thread(self) -> threading.Thread:
        thread = threading.Thread(target=self.serve_forever, name="arc-api", daemon=True)
        thread.start()
        return thread

    def expire_launch_token(self) -> None:
        self._token_live = False

    def stop(self) -> None:
        self.expire_launch_token()
        self.application.shutdown()
        self.shutdown()
        self.server_close()

    def accept_token(self, presented: str | None) -> None:
        if not self._token_live:
            raise ApiError(401, "token_expired", "the launch token is no longer valid")
        if presented is None:
            raise ApiError(401, "token_required", "the launch token is required")
        if not token_matches(self.launch_token, presented):
            raise ApiError(401, "token_invalid", "the launch token is invalid")


class LocalHandler(BaseHTTPRequestHandler):
    server: LocalServer
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def do_PATCH(self) -> None:  # noqa: N802
        self._dispatch("PATCH")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._dispatch("OPTIONS")

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _dispatch(self, method: str) -> None:
        if method == "GET" and self._serve_interface():
            return
        self._body_done = method not in _STATE_CHANGING or self.headers.get("Content-Length") in (None, "0")
        try:
            self._check_host()
            self._check_origin()
            self._check_token()
            self._check_csrf(method)
            body = None if self._body_done else self._read_body()
            if method == "OPTIONS":
                raise ApiError(405, "method_not_allowed", "this method is not available")
            parts = _parts(self.path)
            if any(part in _FORBIDDEN for part in parts):
                raise ApiError(404, "not_an_endpoint", "that operation is not an API endpoint")
            if method == "GET" and _is_event_stream(parts):
                self._stream(parts)
                return
            payload = self._handle(method, parts, body)
        except ApiError as exc:
            self._discard_unread_body()
            self._reject(exc)
            return
        except Exception:
            self._discard_unread_body()
            self._reject(ApiError(500, "internal_error", "the request could not be completed"))
            return
        self._send(200, payload)

    def _handle(self, method: str, parts: list[str], body: Any) -> Any:
        app = self.server.application
        if method == "GET" and parts == ["health"]:
            return app.health()
        if method == "GET" and parts == ["ready"]:
            return app.ready()
        if method == "GET" and parts == ["routes"]:
            return {"routes": list(ROUTE_CATALOG)}
        if method == "GET" and parts == ["projects"]:
            return {"projects": app.list_projects()}
        if method == "POST" and parts == ["projects"]:
            return app.create_project(body)
        if len(parts) >= 2 and parts[0] == "projects":
            return self._project(method, parts, body)
        if parts == ["credentials"] and method == "GET":
            return app.list_credentials()
        if parts == ["credentials"] and method == "POST":
            return app.store_credential(body)
        if len(parts) == 2 and parts[0] == "credentials" and method == "GET":
            return app.credential_status(parts[1])
        if len(parts) == 2 and parts[0] == "credentials" and method == "DELETE":
            return app.delete_credential(parts[1])
        raise ApiError(404, "unknown_route", "the route was not found")

    def _project(self, method: str, parts: list[str], body: Any) -> Any:
        app = self.server.application
        name = parts[1]
                                                                              
        if len(parts) >= 3 and parts[2] == "programs":
            if (
                len(parts) >= 7
                and parts[4] == "tasks"
                and parts[6] == "attempts"
            ):
                from api.attempts import dispatch_attempt_routes

                return dispatch_attempt_routes(
                    method,
                    parts,
                    body,
                    app,
                    cursor=_query(self, "cursor") or None,
                )
            include_archived = _query(self, "include_archived").lower() in {"1", "true", "yes"}
            purge_query = _query(self, "purge").lower() in {"1", "true", "yes"}
                                                                                     
            from api.shared_evidence import dispatch_shared_evidence_routes

            shared_evidence_result = dispatch_shared_evidence_routes(
                method,
                parts,
                body,
                app,
                idempotency_key=(self.headers.get("Idempotency-Key") or "").strip()
                or None,
                workstream_id=_query(self, "workstream_id") or None,
                hypothesis_version_id=_query(self, "hypothesis_version_id") or None,
                attempt_id=_query(self, "attempt_id") or None,
                evidence_id=_query(self, "evidence_id") or None,
                limit=_query(self, "limit") or None,
            )
            if shared_evidence_result is not None:
                return shared_evidence_result
                                                                             
                                                                                
            from api.claims import dispatch_claim_routes

            claim_result = dispatch_claim_routes(
                method,
                parts,
                body,
                app,
                status=_query(self, "status") or None,
                cursor=_query(self, "cursor") or None,
                limit=_query(self, "limit") or None,
                idempotency_key=(self.headers.get("Idempotency-Key") or "").strip() or None,
            )
            if claim_result is not None:
                return claim_result
                                                                    
            from api.hypotheses import dispatch_hypothesis_routes

            hypothesis_result = dispatch_hypothesis_routes(
                method,
                parts,
                body,
                app,
                include_versions=_query(self, "include_versions").lower()
                in {"1", "true", "yes"},
            )
            if hypothesis_result is not None:
                return hypothesis_result
                                                                                                 
            from api.workstreams import dispatch_workstream_routes

            workstream_result = dispatch_workstream_routes(
                method,
                parts,
                body,
                app,
                status=_query(self, "status") or None,
                plan_id=_query(self, "plan_id") or None,
                strategy_proposal_id=_query(self, "strategy_proposal_id") or None,
                hypothesis_id=_query(self, "hypothesis_id") or None,
                limit=_query(self, "limit") or None,
                refresh=_query(self, "refresh") or None,
            )
            if workstream_result is not None:
                return workstream_result
                                                                            
            from api.chat_architect import dispatch_chat_architect_routes

            chat_architect_result = dispatch_chat_architect_routes(
                method,
                parts,
                body,
                app,
                idempotency_key=(self.headers.get("Idempotency-Key") or "").strip()
                or None,
            )
            if chat_architect_result is not None:
                return chat_architect_result
                                                                                        
            from api.measurement_capture import dispatch_measurement_capture_routes

            capture_result = dispatch_measurement_capture_routes(
                method,
                parts,
                body,
                app,
                idempotency_key=(self.headers.get("Idempotency-Key") or "").strip()
                or None,
                limit=_query(self, "limit") or None,
            )
            if capture_result is not None:
                return capture_result
                                                                              
            from api.experiments import dispatch_research_cycle_routes

            cycle_result = dispatch_research_cycle_routes(
                method,
                parts,
                app,
                experiment_id=_query(self, "experiment_id") or None,
                limit=_query(self, "limit") or None,
            )
            if cycle_result is not None:
                return cycle_result
                                     
            from api.experiments import dispatch_experiment_routes

            experiment_result = dispatch_experiment_routes(
                method,
                parts,
                body,
                app,
                idempotency_key=(self.headers.get("Idempotency-Key") or "").strip()
                or None,
                status=_query(self, "status") or None,
                hypothesis_id=_query(self, "hypothesis_id") or None,
                workstream_id=_query(self, "workstream_id") or None,
                role=_query(self, "role") or None,
                execution_link_id=_query(self, "execution_link_id") or None,
                limit=_query(self, "limit") or None,
            )
            if experiment_result is not None:
                return experiment_result
                                            
            from api.synthesis import dispatch_synthesis_routes

            synthesis_result = dispatch_synthesis_routes(
                method,
                parts,
                body,
                app,
                idempotency_key=(self.headers.get("Idempotency-Key") or "").strip()
                or None,
                status=_query(self, "status") or None,
                limit=_query(self, "limit") or None,
                version_id=_query(self, "version_id") or None,
            )
            if synthesis_result is not None:
                return synthesis_result
                                     
            from api.evaluations import dispatch_evaluation_routes

            evaluation_result = dispatch_evaluation_routes(
                method,
                parts,
                body,
                app,
                idempotency_key=(self.headers.get("Idempotency-Key") or "").strip()
                or None,
                evaluation_type=_query(self, "evaluation_type") or None,
                limit=_query(self, "limit") or None,
            )
            if evaluation_result is not None:
                return evaluation_result
                                     
            from api.replanning import dispatch_replan_routes

            replan_result = dispatch_replan_routes(
                method,
                parts,
                body,
                app,
                idempotency_key=(self.headers.get("Idempotency-Key") or "").strip()
                or None,
                status=_query(self, "status") or None,
                limit=_query(self, "limit") or None,
            )
            if replan_result is not None:
                return replan_result
                                  
            from api.autonomy import dispatch_autonomy_routes

            autonomy_result = dispatch_autonomy_routes(
                method,
                parts,
                body,
                app,
                idempotency_key=(self.headers.get("Idempotency-Key") or "").strip()
                or None,
                limit=_query(self, "limit") or None,
            )
            if autonomy_result is not None:
                return autonomy_result
                                                                                
            from api.architect import dispatch_architect_routes

            architect_result = dispatch_architect_routes(
                method,
                parts,
                body,
                app,
                idempotency_key=(self.headers.get("Idempotency-Key") or "").strip()
                or None,
            )
            if architect_result is not None:
                return architect_result
            from api.seats import dispatch_seat_routes

            seat_result = dispatch_seat_routes(
                method,
                parts,
                body,
                app,
                include_archived=include_archived,
                purge_query=purge_query,
                cursor=_query(self, "cursor") or None,
                limit=_query(self, "limit") or None,
            )
            if seat_result is not None:
                return seat_result
            from api.programs import dispatch_program_routes

            result = dispatch_program_routes(
                method,
                parts,
                body,
                app,
                include_archived=include_archived,
                purge_query=purge_query,
            )
            if result is not None:
                                                                          
                if (
                    method == "PATCH"
                    and len(parts) == 4
                    and isinstance(result, dict)
                ):
                    program = result.get("program")
                    if isinstance(program, dict):
                        from api.architect import notify_program_status_change

                        notify_program_status_change(
                            app,
                            name,
                            parts[3],
                            new_status=str(program.get("status") or ""),
                        )
                return result
        if len(parts) == 2 and method == "GET":
            return app.open_project(name)
        if len(parts) == 3 and parts[2] == "capabilities" and method == "GET":
            return app.capabilities(name)
        if len(parts) == 3 and parts[2] == "providers" and method == "GET":
            return app.providers(name)
        if len(parts) == 3 and parts[2] == "settings" and method == "GET":
            return app.workspace_settings(name)
        if len(parts) == 4 and parts[2] == "settings" and parts[3] == "budgets" and method == "GET":
            return app.budget_settings(name)
        if len(parts) == 4 and parts[2] == "settings" and parts[3] == "budgets" and method == "PUT":
            return app.save_budgets(name, body)
        if len(parts) == 3 and parts[2] == "routing" and method == "PUT":
            return app.save_route(name, body)
        if len(parts) == 3 and parts[2] == "capabilities" and method == "PUT":
            return app.save_capabilities(name, body)
        if len(parts) == 3 and parts[2] == "literature-grants" and method == "PUT":
            return app.save_literature_grants(name, body)
        if len(parts) == 3 and parts[2] == "scholarly" and method == "POST":
            return app.scholarly_search(name, body if body is not None else {})
        if len(parts) == 4 and parts[2] == "providers" and method == "PUT":
            return app.save_provider(name, parts[3], body)
        if len(parts) == 5 and parts[2] == "providers" and parts[4] == "test" and method == "POST":
            return app.test_provider(name, parts[3])
        if len(parts) == 3 and parts[2] == "corpus" and method == "GET":
            query = _query(self, "q")
            if query:
                return app.corpus_search(name, query)
            return app.corpus_documents(name)
        if len(parts) == 3 and parts[2] == "corpus" and method == "POST":
            return app.corpus_register(name, body)
        if len(parts) == 4 and parts[2] == "corpus" and parts[3] == "upload" and method == "POST":
            if not isinstance(body, dict) or body.get("__multipart__") is not True:
                raise ApiError(
                    415,
                    "unsupported_media_type",
                    "corpus upload requires multipart/form-data",
                )
            return app.corpus_upload(
                name,
                body.get("raw") or b"",
                body.get("content_type"),
            )
        if len(parts) == 4 and parts[2] == "corpus" and method == "GET":
            return app.corpus_document(name, parts[3])
        if len(parts) == 4 and parts[2] == "corpus" and method == "DELETE":
            return app.corpus_remove(name, parts[3])
        if len(parts) == 3 and parts[2] == "conversations" and method == "GET":
            return app.list_conversations(name)
        if len(parts) == 3 and parts[2] == "conversations" and method == "POST":
            return app.create_conversation(name, body if body is not None else {})
        if len(parts) == 4 and parts[2] == "conversations" and method == "GET":
            return app.get_conversation(name, parts[3])
        if len(parts) == 4 and parts[2] == "conversations" and method == "PATCH":
            return app.bind_conversation_program(name, parts[3], body)
        if len(parts) == 4 and parts[2] == "conversations" and method == "DELETE":
            return app.delete_conversation(name, parts[3])
        if len(parts) == 5 and parts[2] == "conversations" and parts[4] == "messages" and method == "POST":
            return app.post_conversation_message(name, parts[3], body)
        if len(parts) == 3 and parts[2] == "lineage" and method == "GET":
            return app.get_lineage(name)
        if len(parts) == 3 and parts[2] == "lab" and method == "GET":
            return app.lab_shell(name)
        if len(parts) == 4 and parts[2] == "lab" and parts[3] == "demo" and method == "GET":
            return app.lab_demo(name)
        if len(parts) == 4 and parts[2] == "lab" and parts[3] == "viewport" and method == "POST":
            return app.lab_viewport_resolve(name, body if body is not None else {})
        if len(parts) == 5 and parts[2] == "lab" and parts[3] == "viewport" and parts[4] == "resolve" and method == "POST":
            return app.lab_viewport_resolve(name, body if body is not None else {})
        if len(parts) == 4 and parts[2] == "lab" and parts[3] == "resim" and method == "POST":
            return app.lab_resim(name, body if body is not None else {})
        if len(parts) == 3 and parts[2] == "branches" and method == "GET":
            return app.list_branches(name)
        if len(parts) == 3 and parts[2] == "interventions" and method == "POST":
            return app.apply_intervention(name, body if body is not None else {})
        if len(parts) == 3 and parts[2] == "runs" and method == "GET":
            return app.list_runs(name, scope=_run_scope(self))
        if len(parts) == 3 and parts[2] == "runs" and method == "POST":
            return app.start_run(name, body)
        if len(parts) == 4 and parts[2] == "runs" and method == "GET":
            return app.run_status(name, parts[3])
        if len(parts) == 5 and parts[2] == "runs" and parts[4] == "cancel" and method == "POST":
            return app.cancel_run(name, parts[3])
        if len(parts) == 5 and parts[2] == "runs" and parts[4] == "pause" and method == "POST":
            return app.pause_run(name, parts[3])
        if len(parts) == 5 and parts[2] == "runs" and parts[4] == "resume" and method == "POST":
            return app.resume_run(name, parts[3], body if body is not None else {})
        if len(parts) == 5 and parts[2] == "runs" and parts[4] == "approvals" and method == "POST":
            return app.approve_run(name, parts[3], body)
        if len(parts) == 5 and parts[2] == "runs" and parts[4] == "approve-execution" and method == "POST":
            return app.approve_execution(name, parts[3], body if body is not None else {})
        if len(parts) == 6 and parts[2] == "runs" and parts[4] == "lab-plan" and parts[5] == "propose" and method == "POST":
            return app.propose_lab_plan(name, parts[3], body if body is not None else {})
        if (
            len(parts) == 7
            and parts[2] == "runs"
            and parts[4] == "lab-plan"
            and parts[5] == "proposals"
            and method == "GET"
        ):
            return app.get_lab_plan_proposal(name, parts[3], parts[6])
        if len(parts) == 5 and parts[2] == "runs" and parts[4] == "session" and method == "GET":
            return app.get_lab_session(name, parts[3])
        if len(parts) == 6 and parts[2] == "runs" and parts[4] == "session" and parts[5] == "live" and method == "GET":
            return app.get_lab_session_live(name, parts[3])
        if len(parts) == 6 and parts[2] == "runs" and parts[4] == "session" and parts[5] == "report" and method == "GET":
            return app.get_lab_session_report(name, parts[3])
        if len(parts) == 6 and parts[2] == "runs" and parts[4] == "session" and parts[5] == "advance" and method == "POST":
            return app.advance_lab_session(name, parts[3], body if body is not None else {})
        if len(parts) == 6 and parts[2] == "runs" and parts[4] == "session" and parts[5] == "jobs" and method == "GET":
            return app.list_lab_session_jobs(name, parts[3])
        if (
            len(parts) == 8
            and parts[2] == "runs"
            and parts[4] == "session"
            and parts[5] == "jobs"
            and parts[7] == "kill"
            and method == "POST"
        ):
            return app.kill_lab_session_job(name, parts[3], parts[6], body if body is not None else {})
        if len(parts) == 4 and parts[2] == "lab" and parts[3] == "coverage" and method == "GET":
            return app.lab_coverage(name)
        if len(parts) == 5 and parts[2] == "runs" and parts[4] == "artifacts" and method == "GET":
            return app.artifacts(name, parts[3])
        if len(parts) == 7 and parts[2] == "runs" and parts[4] == "artifacts" and method == "GET":
            return app.artifact(name, parts[3], parts[5], parts[6])
        if len(parts) == 5 and parts[2] == "runs" and parts[4] == "stored" and method == "GET":
            return app.stored_artifacts(name, parts[3])
        if len(parts) == 6 and parts[2] == "runs" and parts[4] == "stored" and method == "GET":
            return app.stored_artifact(name, parts[3], parts[5])
        if len(parts) == 5 and parts[2] == "runs" and parts[4] == "events" and method == "GET":
            return app.events(name, parts[3])
        if len(parts) == 5 and parts[2] == "runs" and parts[4] == "report" and method == "GET":
            return app.report(name, parts[3])
        raise ApiError(404, "unknown_route", "the route was not found")

    def _stream(self, parts: list[str]) -> None:
        app = self.server.application
        name, run_id = parts[1], parts[3]
        cursor = _cursor(self)
        app.prepare_event_stream(name, run_id, cursor)
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            for frame in app.iter_event_stream(name, run_id, cursor):
                self.wfile.write(frame)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            return

    def _serve_interface(self) -> bool:
        path = urlsplit(self.path).path
        if path == "/favicon.ico":
            try:
                self._check_host()
            except ApiError as exc:
                self._reject(exc)
                return True
            self._write_bytes(204, b"", "image/x-icon")
            return True
        rel = _interface_path(self.path)
        if rel is None:
            return False
        try:
            self._check_host()
        except ApiError as exc:
            self._reject(exc)
            return True
        root = self.server.ui_root
        if root is None:
            self._write_bytes(404, b"the interface bundle is not installed\n", "text/plain; charset=utf-8")
            return True
        target = (root / rel).resolve()
        try:
            target.relative_to(root.resolve())
        except ValueError:
            self._write_bytes(404, b"not found\n", "text/plain; charset=utf-8")
            return True
        if not target.is_file():
            self._write_bytes(404, b"not found\n", "text/plain; charset=utf-8")
            return True
        kind = _STATIC_TYPES.get(target.suffix.lower(), "application/octet-stream")
        cache = "no-store" if rel == "index.html" else "public, max-age=3600"
        self._write_bytes(200, target.read_bytes(), kind, cache=cache)
        return True

    def _check_host(self) -> None:
        host = (self.headers.get("Host") or "").split(":", 1)[0].strip().lower()
        if host not in allowed_hosts(self.server.bind_host):
            raise ApiError(403, "host_not_local", "the Host header is not this local server")

    def _check_origin(self) -> None:
        origin = self.headers.get("Origin")
        if origin is None:
            return
        parsed = urlsplit(origin)
        hostname = (parsed.hostname or "").lower()
        if parsed.scheme not in {"http", "https"} or hostname not in allowed_hosts(self.server.bind_host):
            raise ApiError(403, "origin_not_local", "the Origin header is not the local application")

    def _check_token(self) -> None:
        header = self.headers.get("Authorization")
        if header is None:
            self.server.accept_token(None)
            return
        scheme, _, rest = header.partition(" ")
        if scheme.lower() != "bearer" or not rest.strip() or rest != rest.strip():
            raise ApiError(401, "token_invalid", "the launch token is invalid")
        self.server.accept_token(rest.strip())

    def _check_csrf(self, method: str) -> None:
        if method not in _STATE_CHANGING or self.headers.get("Origin") is None:
            return
        presented = self.headers.get("X-ARC-CSRF")
        if presented is None:
            raise ApiError(403, "csrf_required", "a browser request that changes state needs the launch token in X-ARC-CSRF")
        if not token_matches(self.server.launch_token, presented):
            raise ApiError(403, "csrf_invalid", "the CSRF token is invalid")

    def _discard_unread_body(self) -> None:
        if self._body_done:
            return
        raw_length = self.headers.get("Content-Length")
        if raw_length is None or not raw_length.isdigit():
            self.close_connection = True
            self._body_done = True
            return
        length = int(raw_length)
        if 0 < length <= MAX_BODY * 4:
            self.rfile.read(length)
        else:
            self.close_connection = True
        self._body_done = True

    def _read_body(self) -> Any:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None or not raw_length.isdigit():
            self._body_done = True
            raise ApiError(400, "invalid_request", "the request is invalid", fields=["content_length"])
        length = int(raw_length)
        content_type = self.headers.get("Content-Type") or ""
        media = content_type.split(";", 1)[0].strip().lower()
        if media.startswith("multipart/form-data"):
            if length > MAX_MULTIPART_BODY:
                if length <= MAX_MULTIPART_BODY * 2:
                    self.rfile.read(length)
                else:
                    self.close_connection = True
                self._body_done = True
                raise ApiError(
                    413,
                    "payload_too_large",
                    "the upload is larger than the local API accepts",
                )
            self._body_done = True
            return {
                "__multipart__": True,
                "raw": self.rfile.read(length),
                "content_type": content_type,
            }
        if length > MAX_BODY:
            if length <= MAX_BODY * 4:
                self.rfile.read(length)
            else:
                self.close_connection = True
            self._body_done = True
            raise ApiError(413, "payload_too_large", "the request is larger than the local API accepts")
        self._body_done = True
        if media != "application/json":
            self.rfile.read(length)
            raise ApiError(415, "unsupported_media_type", "the request must be JSON")
        try:
            parsed = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ApiError(400, "invalid_request", "the request is invalid", fields=["body"]) from exc
        if not isinstance(parsed, dict):
            raise ApiError(400, "invalid_request", "the request is invalid", fields=["body"])
        return parsed

    def _send(self, status: int, payload: Any) -> None:
        encoded = json.dumps(redact(_public(payload)), sort_keys=True).encode("utf-8")
        self._write(status, encoded)

    def _reject(self, error: ApiError) -> None:
        self._write(error.status, json.dumps(redact(error.body()), sort_keys=True).encode("utf-8"))

    def _write_bytes(self, status: int, encoded: bytes, content_type: str, *, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if encoded:
            self.wfile.write(encoded)

    def _write(self, status: int, encoded: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)


_STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".map": "application/json",
}


def _ui_root(explicit: Path | None) -> Path | None:
    """Resolve the production interface bundle.

    Preference order:
    1. Explicit constructor override.
    2. ``ARC_UI_ROOT`` (directory containing ``index.html``).
    3. Packaged ``api/ui_dist`` shipped inside the wheel (RL-01).
    4. Repository checkout ``ui/dist`` for editable developers.
    """
    if explicit is not None:
        return explicit if (explicit / "index.html").is_file() else None
    import os

    env = os.environ.get("ARC_UI_ROOT", "").strip()
    if env:
        candidate = Path(env)
        if (candidate / "index.html").is_file():
            return candidate
    packaged = Path(__file__).resolve().parent / "ui_dist"
    if (packaged / "index.html").is_file():
        return packaged
    checkout = Path(__file__).resolve().parents[2] / "ui" / "dist"
    if (checkout / "index.html").is_file():
        return checkout
    return None


def _interface_path(path: str) -> str | None:
    raw = unquote(urlsplit(path).path)
    if raw in {"/", "/index.html"}:
        return "index.html"
    if not raw.startswith("/assets/") or raw.endswith("/"):
        return None
    parts = [part for part in raw.split("/") if part]
    if parts[0] != "assets" or any(part in {".", ".."} for part in parts):
        return None
    return "/".join(parts)


def _is_event_stream(parts: list[str]) -> bool:
    return len(parts) == 6 and parts[0] == "projects" and parts[2] == "runs" and parts[4] == "events" and parts[5] == "stream"


def _query(handler: LocalHandler, key: str) -> str:
    values = parse_qs(urlsplit(handler.path).query, keep_blank_values=False).get(key) or []
    return values[0] if values else ""


def _run_scope(handler: LocalHandler) -> str:
    values = parse_qs(urlsplit(handler.path).query, keep_blank_values=False).get("scope") or []
    if not values:
        return "active"
    if len(values) != 1 or values[0] not in {"active", "history"}:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["scope"])
    return values[0]


def _cursor(handler: LocalHandler) -> str | None:
    header = handler.headers.get("Last-Event-ID")
    query = parse_qs(urlsplit(handler.path).query, keep_blank_values=False)
    after_values = query.get("after") or []
    after = after_values[0] if len(after_values) == 1 else None
    if len(after_values) > 1:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["after"])
    if header is not None and after is not None and header != after:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["after"])
    return header if header is not None else after


def _parts(path: str) -> list[str]:
    raw = unquote(urlsplit(path).path)
    if raw != "/" and raw.endswith("/"):
        raise ApiError(404, "unknown_route", "the route was not found")
    parts = [part for part in raw.split("/") if part]
    if any(part in {"", ".", ".."} for part in parts):
        raise ApiError(404, "unknown_route", "the route was not found")
    return parts


def _public(payload: Any) -> Any:
    if hasattr(payload, "model_dump"):
        return payload.model_dump(mode="json")
    return payload


ROUTE_CATALOG = (
    "GET /health",
    "GET /ready",
    "GET /routes",
    "GET /projects",
    "POST /projects",
    "GET /projects/{name}",
    "GET /projects/{name}/capabilities",
    "GET /projects/{name}/providers",
    "PUT /projects/{name}/providers/{provider}",
    "POST /projects/{name}/providers/{provider}/test",
    "GET /projects/{name}/settings",
    "GET /projects/{name}/settings/budgets",
    "PUT /projects/{name}/settings/budgets",
    "PUT /projects/{name}/routing",
    "PUT /projects/{name}/capabilities",
    "PUT /projects/{name}/literature-grants",
    "POST /projects/{name}/scholarly",
    "GET /projects/{name}/corpus",
    "POST /projects/{name}/corpus",
    "POST /projects/{name}/corpus/upload",
    "GET /projects/{name}/corpus/{document_id}",
    "DELETE /projects/{name}/corpus/{document_id}",
    "POST /projects/{name}/runs",
    "GET /projects/{name}/runs",
    "GET /projects/{name}/runs/{run_id}",
    "POST /projects/{name}/runs/{run_id}/cancel",
    "POST /projects/{name}/runs/{run_id}/pause",
    "POST /projects/{name}/runs/{run_id}/resume",
    "POST /projects/{name}/runs/{run_id}/approvals",
    "POST /projects/{name}/runs/{run_id}/approve-execution",
    "POST /projects/{name}/runs/{run_id}/lab-plan/propose",
    "GET /projects/{name}/runs/{run_id}/lab-plan/proposals/{proposal_id}",
    "GET /projects/{name}/runs/{run_id}/session",
    "GET /projects/{name}/runs/{run_id}/session/live",
    "GET /projects/{name}/runs/{run_id}/session/report",
    "POST /projects/{name}/runs/{run_id}/session/advance",
    "GET /projects/{name}/runs/{run_id}/session/jobs",
    "POST /projects/{name}/runs/{run_id}/session/jobs/{job_id}/kill",
    "GET /projects/{name}/lab/coverage",
    "GET /projects/{name}/runs/{run_id}/artifacts",
    "GET /projects/{name}/runs/{run_id}/artifacts/{type}/{id}",
    "GET /projects/{name}/runs/{run_id}/stored",
    "GET /projects/{name}/runs/{run_id}/stored/{artifact_id}",
    "GET /projects/{name}/runs/{run_id}/events",
    "GET /projects/{name}/runs/{run_id}/events/stream",
    "GET /projects/{name}/runs/{run_id}/report",
    "GET /projects/{name}/conversations",
    "POST /projects/{name}/conversations",
    "GET /projects/{name}/conversations/{conversation_id}",
    "PATCH /projects/{name}/conversations/{conversation_id}",
    "DELETE /projects/{name}/conversations/{conversation_id}",
    "POST /projects/{name}/conversations/{conversation_id}/messages",
    "GET /projects/{name}/programs",
    "POST /projects/{name}/programs",
    "GET /projects/{name}/programs/{program_id}",
    "PATCH /projects/{name}/programs/{program_id}",
    "DELETE /projects/{name}/programs/{program_id}",
    "GET /projects/{name}/programs/{program_id}/tasks",
    "POST /projects/{name}/programs/{program_id}/tasks",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}",
    "PATCH /projects/{name}/programs/{program_id}/tasks/{task_id}",
    "DELETE /projects/{name}/programs/{program_id}/tasks/{task_id}",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/grants",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/grants",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/grants/{grant_id}",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/grants/{grant_id}/revoke",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/execution-operations/{operation_id}",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/execution-operations/{operation_id}/reconcile",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/settlements/{settlement_id}",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/settlements/{settlement_id}/reissue",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/start",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/cancel",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/retry",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/events",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/outputs",
    "POST /projects/{name}/programs/{program_id}/seats",
    "GET /projects/{name}/programs/{program_id}/seats",
    "GET /projects/{name}/programs/{program_id}/seats/{seat_id}",
    "PATCH /projects/{name}/programs/{program_id}/seats/{seat_id}",
    "POST /projects/{name}/programs/{program_id}/seats/{seat_id}/deactivate",
    "DELETE /projects/{name}/programs/{program_id}/seats/{seat_id}",
    "POST /projects/{name}/programs/{program_id}/seats/{seat_id}/tasks",
    "GET /projects/{name}/programs/{program_id}/seats/{seat_id}/tasks",
    "POST /projects/{name}/programs/{program_id}/seats/{seat_id}/start",
    "GET /projects/{name}/programs/{program_id}/seats/{seat_id}/attempts",
    "POST /projects/{name}/programs/{program_id}/seats/{seat_id}/attempts/{attempt_id}/cancel",
    "POST /projects/{name}/programs/{program_id}/seats/{seat_id}/attempts/{attempt_id}/retry",
    "GET /projects/{name}/programs/{program_id}/seats/{seat_id}/events",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/assign",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/unassign",
    "GET /projects/{name}/programs/{program_id}/events",
    "POST /projects/{name}/programs/{program_id}/architect/enable",
    "GET /projects/{name}/programs/{program_id}/architect",
    "POST /projects/{name}/programs/{program_id}/architect/plans",
    "POST /projects/{name}/programs/{program_id}/architect/plans/propose-from-objective",
    "GET /projects/{name}/programs/{program_id}/architect/plans",
    "GET /projects/{name}/programs/{program_id}/architect/plans/{plan_id}",
    "PATCH /projects/{name}/programs/{program_id}/architect/plans/{plan_id}",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/approve",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/reject",
    "POST /projects/{name}/programs/{program_id}/architect/arm",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/prepare-attempt",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/prepare-fleet",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/authorize-fleet-run",
    "GET /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/fleet-graph",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/execution-results",
    "GET /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/attempts",
    "POST /projects/{name}/programs/{program_id}/architect/disarm",
    "POST /projects/{name}/programs/{program_id}/architect/terminate",
    "GET /projects/{name}/programs/{program_id}/architect/synthesis",
    "POST /projects/{name}/programs/{program_id}/architect/portfolio/generate",
    "POST /projects/{name}/programs/{program_id}/architect/portfolio/reconcile",
    "POST /projects/{name}/programs/{program_id}/architect/portfolio/plan",
    "GET /projects/{name}/programs/{program_id}/strategies",
    "GET /projects/{name}/programs/{program_id}/strategies/{strategy_proposal_id}",
    "GET /projects/{name}/programs/{program_id}/reconciliation",
    "GET /projects/{name}/programs/{program_id}/reconciliation/{decision_id}",
    "POST /projects/{name}/programs/{program_id}/reconciliation/{decision_id}/accept",
    "POST /projects/{name}/programs/{program_id}/reconciliation/{decision_id}/reject",
    "GET /projects/{name}/programs/{program_id}/workstreams",
    "GET /projects/{name}/programs/{program_id}/workstreams/{workstream_id}",
    "POST /projects/{name}/programs/{program_id}/workstreams/{workstream_id}/close",
    "POST /projects/{name}/programs/{program_id}/workstreams/{workstream_id}/abandon",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/workstreams/recover",
    "GET /projects/{name}/programs/{program_id}/research-cycle",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/cycle",
    "POST /projects/{name}/programs/{program_id}/experiments",
    "GET /projects/{name}/programs/{program_id}/experiments",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/designs",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/designs",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/designs/{design_version_id}",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/readiness",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/hypotheses",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/workstreams",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/executions",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/executions",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/executions/{execution_link_id}/outcome",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/evidence",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/evidence",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/close",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/abandon",
    "POST /projects/{name}/programs/{program_id}/experiments/from-reconciliation/{decision_id}",
    "POST /projects/{name}/programs/{program_id}/syntheses",
    "GET /projects/{name}/programs/{program_id}/syntheses",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}",
    "POST /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/generate",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/versions",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/versions/{version_id}",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/manifest",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/assessments",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/comparison",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/actions",
    "POST /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/archive",
    "GET /projects/{name}/programs/{program_id}/replan/policy",
    "PUT /projects/{name}/programs/{program_id}/replan/policy",
    "POST /projects/{name}/programs/{program_id}/replan/chains",
    "GET /projects/{name}/programs/{program_id}/replan/chains",
    "GET /projects/{name}/programs/{program_id}/replan/chains/{chain_id}",
    "POST /projects/{name}/programs/{program_id}/replan/chains/{chain_id}/close",
    "POST /projects/{name}/programs/{program_id}/replan/chains/{chain_id}/rounds",
    "GET /projects/{name}/programs/{program_id}/replan/chains/{chain_id}/rounds",
    "GET /projects/{name}/programs/{program_id}/replan/rounds/{round_id}",
    "POST /projects/{name}/programs/{program_id}/replan/rounds/{round_id}/accept",
    "POST /projects/{name}/programs/{program_id}/replan/rounds/{round_id}/reject",
    "POST /projects/{name}/programs/{program_id}/replan/rounds/{round_id}/materialize",
    "GET /projects/{name}/programs/{program_id}/autonomy/policy",
    "POST /projects/{name}/programs/{program_id}/autonomy/policy",
    "PUT /projects/{name}/programs/{program_id}/autonomy/policy",
    "POST /projects/{name}/programs/{program_id}/autonomy/pause",
    "POST /projects/{name}/programs/{program_id}/autonomy/resume",
    "POST /projects/{name}/programs/{program_id}/autonomy/disable",
    "POST /projects/{name}/programs/{program_id}/autonomy/emergency-stop",
    "POST /projects/{name}/programs/{program_id}/autonomy/clear-emergency-stop",
    "GET /projects/{name}/programs/{program_id}/autonomy/history",
    "GET /projects/{name}/programs/{program_id}/autonomy/decisions",
    "GET /projects/{name}/programs/{program_id}/autonomy/decisions/{decision_id}",
    "GET /projects/{name}/programs/{program_id}/autonomy/usage",
    "POST /projects/{name}/programs/{program_id}/autonomy/authorize",
    "POST /projects/{name}/programs/{program_id}/autonomy/m9/{round_id}/accept",
    "POST /projects/{name}/programs/{program_id}/autonomy/plans/{plan_id}/approve",
    "POST /projects/{name}/programs/{program_id}/autonomy/plans/{plan_id}/arm",
    "POST /projects/{name}/programs/{program_id}/claims",
    "GET /projects/{name}/programs/{program_id}/claims",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}",
    "POST /projects/{name}/programs/{program_id}/claims/{claim_id}/versions",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}/versions",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}/versions/{claim_version_id}",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}/relationships",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}/history",
    "POST /projects/{name}/programs/{program_id}/claims/{claim_id}/evidence",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}/evidence",
    "POST /projects/{name}/programs/{program_id}/claims/{claim_id}/verify",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}/verification",
    "POST /projects/{name}/programs/{program_id}/claims/{claim_id}/attest",
    "POST /projects/{name}/programs/{program_id}/evidence",
    "GET /projects/{name}/programs/{program_id}/evidence",
    "GET /projects/{name}/programs/{program_id}/evidence/{evidence_id}",
    "GET /projects/{name}/programs/{program_id}/evidence/{evidence_id}/bundle",
    "GET /projects/{name}/programs/{program_id}/evidence/attachments",
    "GET /projects/{name}/programs/{program_id}/evidence/occurrences",
    "POST /projects/{name}/programs/{program_id}/evidence/harvest",
    "POST /projects/{name}/programs/{program_id}/evidence/{evidence_id}/attach/workstream",
    "POST /projects/{name}/programs/{program_id}/evidence/{evidence_id}/attach/hypothesis-version",
    "GET /projects/{name}/programs/{program_id}/architect/claims",
    "POST /projects/{name}/programs/{program_id}/architect/claims/{claim_id}/request-verification",
    "POST /projects/{name}/programs/{program_id}/hypotheses",
    "GET /projects/{name}/programs/{program_id}/hypotheses",
    "GET /projects/{name}/programs/{program_id}/hypotheses/{hypothesis_id}",
    "POST /projects/{name}/programs/{program_id}/hypotheses/{hypothesis_id}/revisions",
    "POST /projects/{name}/programs/{program_id}/hypotheses/{hypothesis_id}/transition",
    "POST /projects/{name}/programs/{program_id}/hypotheses/relationships",
    "GET /projects/{name}/programs/{program_id}/hypotheses/relationships",
    "GET /projects/{name}/programs/{program_id}/portfolio",
    "POST /projects/{name}/programs/{program_id}/portfolio",
    "GET /projects/{name}/lineage",
    "GET /projects/{name}/lab",
    "GET /projects/{name}/lab/demo",
    "POST /projects/{name}/lab/viewport/resolve",
    "POST /projects/{name}/lab/resim",
    "GET /projects/{name}/branches",
    "POST /projects/{name}/interventions",
    "GET /credentials",
    "POST /credentials",
    "GET /credentials/{reference}",
    "DELETE /credentials/{reference}",
)

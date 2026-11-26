"""API-03: server-sent run events, reconnect, and the same token checks as the other routes."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest

from api.application import LocalApplication
from api.errors import ApiError
from api.http import LocalServer
from api.stream import events_after
from providers.base import Usage
from providers.scripted import ScriptedResponse
from tests.agents.test_research_graph import _PLAN, _QUESTION
from tests.api.test_local_api import _client, _literature_config, _project, _server
from tests.runtime.test_runtime_composition import _answers
from tools.executor import ToolDependencies
from tests.runtime.test_runtime_composition import _Literature


def test_a_stored_sequence_hole_or_unknown_cursor_is_not_filled() -> None:
    first = "event-" + "a" * 32
    second = "event-" + "b" * 32
    third = "event-" + "c" * 32
    events = [
        {"event_id": first, "sequence": 0},
        {"event_id": second, "sequence": 1},
        {"event_id": third, "sequence": 2},
    ]
    assert [item["event_id"] for item in events_after(events, None)] == [first, second, third]
    assert [item["event_id"] for item in events_after(events, first)] == [second, third]
    assert events_after(events, third) == []
    with pytest.raises(ApiError) as unknown:
        events_after(events, "event-" + "d" * 32)
    assert unknown.value.code == "replay_unavailable"
    with pytest.raises(ApiError) as hole:
        events_after([{"event_id": first, "sequence": 0}, {"event_id": third, "sequence": 2}], None)
    assert hole.value.code == "replay_unavailable"


def test_a_scripted_run_streams_its_stored_events_and_replays_without_gaps(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        started = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        run_id = started.json()["run_id"]
        server.application.wait("lab-project", run_id, timeout=60)
        path = f"/projects/lab-project/runs/{run_id}/events/stream"
        status, frames = _collect(client, path)
        assert status == 200
        data = [frame["data"] for frame in frames if "data" in frame]
        sequences = [item["sequence"] for item in data]
        assert sequences == list(range(len(sequences)))
        assert len({item["event_id"] for item in data}) == len(data)
        assert any(item["event_type"] == "stage" for item in data)
        assert data[-1]["event_type"] == "terminal" and data[-1]["status"] == "completed"
        assert server.launch_token not in _text(frames)
        assert "Traceback" not in _text(frames)
        snapshot = client.get(f"/projects/lab-project/runs/{run_id}/events")
        assert [item["event_id"] for item in snapshot.json()["events"]] == [item["event_id"] for item in data]

        again_status, again = _collect(client, path, headers={"Last-Event-ID": data[-1]["event_id"]})
        assert again_status == 200
        assert [frame for frame in again if "data" in frame] == []

        mid = data[0]["event_id"]
        rest_status, rest = _collect(client, path + f"?after={mid}")
        assert rest_status == 200
        rest_ids = [frame["data"]["event_id"] for frame in rest if "data" in frame]
        assert rest_ids == [item["event_id"] for item in data[1:]]
        assert mid not in rest_ids

        expired = client.get(path, headers={"Last-Event-ID": "event-" + "d" * 32})
        assert expired.status_code == 409 and expired.json()["error"]["code"] == "replay_unavailable"
        assert data[0]["event_id"] not in expired.text
        mismatch = client.get(path + "?after=" + data[0]["event_id"], headers={"Last-Event-ID": data[1]["event_id"]})
        assert mismatch.status_code == 400
    finally:
        server.stop()
        client.close()


def test_failed_limited_cancelled_and_interrupted_runs_stay_distinguishable(tmp_path: Path) -> None:
    failed = _finish(tmp_path / "failed", scripts={("lab", "local-7b"): []}, config=_literature_config())
    assert failed["lifecycle"] == "failed"
    assert any(item["event_type"] == "terminal" and item["status"] == "failed" for item in failed["frames"])

    limited_config = _literature_config()
    limited_config["budgets"]["max_model_calls"] = 1
    limited = _finish(tmp_path / "limited", scripts={("lab", "local-7b"): _answers()}, config=limited_config)
    assert limited["lifecycle"] == "limited"
    assert limited["stop_reason"] == "budget_exhausted"
    assert any(item["event_type"] == "budget" for item in limited["frames"])

    cancelled = _cancelled(tmp_path / "cancelled")
    assert cancelled["state"] == "cancelled" and cancelled["lifecycle"] == "limited"
    assert cancelled["stop_reason"] == "cancelled"
    assert any(item["event_type"] == "cancellation" for item in cancelled["frames"])
    assert any(item["event_type"] == "terminal" and item["status"] == "limited" for item in cancelled["frames"])

    interrupted = _interrupted(tmp_path / "interrupted")
    assert interrupted["lifecycle"] == "interrupted"
    assert interrupted["stop_reason"] == "process_exit"
    assert any(item["stop_code"] == "process_exit" for item in interrupted["frames"])


def test_two_subscribers_can_reconnect_and_a_disconnect_does_not_cancel_the_run(tmp_path: Path) -> None:
    started_flag = threading.Event()
    release = threading.Event()

    def hold(_schema: Any, _value: Any) -> ScriptedResponse:
        started_flag.set()
        release.wait(20)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    server, client = _held_server(tmp_path, hold)
    try:
        _project(client, config=_literature_config())
        started = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        run_id = started.json()["run_id"]
        assert started_flag.wait(20)
        path = f"/projects/lab-project/runs/{run_id}/events/stream"
        first = _partial(server, path)
        assert first["frames"]
        assert client.get(f"/projects/lab-project/runs/{run_id}").json()["state"] == "running"

        caught: dict[str, list[dict[str, Any]]] = {}

        def follow(name: str) -> None:
            status, frames = _collect(_client(server), path)
            assert status == 200
            caught[name] = [frame["data"] for frame in frames if "data" in frame]

        left = threading.Thread(target=follow, args=("left",))
        right = threading.Thread(target=follow, args=("right",))
        left.start()
        right.start()
        release.set()
        left.join(60)
        right.join(60)
        assert left.is_alive() is False and right.is_alive() is False
        finished = server.application.wait("lab-project", run_id, timeout=60)
        assert finished["state"] == "completed"
        assert [item["event_id"] for item in caught["left"]] == [item["event_id"] for item in caught["right"]]
        seen = {item["data"]["event_id"] for item in first["frames"] if "data" in item}
        replay_status, replay = _collect(client, path, headers={"Last-Event-ID": first["last_id"]})
        assert replay_status == 200
        replay_ids = [frame["data"]["event_id"] for frame in replay if "data" in frame]
        assert seen.isdisjoint(replay_ids)
        combined = [item["data"]["event_id"] for item in first["frames"] if "data" in item] + replay_ids
        assert combined == [item["event_id"] for item in caught["left"]]
        assert [item["sequence"] for item in caught["left"]] == list(range(len(caught["left"])))
    finally:
        release.set()
        server.stop()
        client.close()


def test_a_stream_requires_the_token_and_stays_inside_its_project(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        _project(client, name="other-project", config=_literature_config())
        started = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        run_id = started.json()["run_id"]
        server.application.wait("lab-project", run_id, timeout=60)
        bare = httpx.get(f"http://127.0.0.1:{server.server_address[1]}/projects/lab-project/runs/{run_id}/events/stream", timeout=5)
        assert bare.status_code == 401 and bare.json()["error"]["code"] == "token_required"
        missing = client.get("/projects/lab-project/runs/run-missing01/events/stream")
        assert missing.status_code == 404 and missing.json()["error"]["code"] == "unknown_run"
        foreign = client.get(f"/projects/other-project/runs/{run_id}/events/stream")
        assert foreign.status_code == 404 and foreign.json()["error"]["code"] == "unknown_run"
        assert _QUESTION not in foreign.text
        crossed = client.get(
            f"/projects/lab-project/runs/{run_id}/events/stream",
            headers={"Origin": "http://evil.example"},
        )
        assert crossed.status_code == 403 and crossed.json()["error"]["code"] == "origin_not_local"
    finally:
        server.stop()
        client.close()


def _finish(root: Path, *, scripts: dict[tuple[str, str], list[Any]], config: dict[str, Any]) -> dict[str, Any]:
    application = LocalApplication(
        root / "projects",
        tool_registry=_Literature().registry(),
        tool_dependencies=ToolDependencies(retrieval_facade=object(), graph_repository=object()),
        scripts=scripts,
    )
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        _project(client, config=config)
        started = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        assert started.status_code == 200, started.text
        run_id = started.json()["run_id"]
        finished = server.application.wait("lab-project", run_id, timeout=60)
        status, frames = _collect(client, f"/projects/lab-project/runs/{run_id}/events/stream")
        assert status == 200
        text = _text(frames)
        assert server.launch_token not in text and "Traceback" not in text
        return {
            "lifecycle": finished["lifecycle"],
            "stop_reason": finished["stop_reason"],
            "state": finished["state"],
            "frames": [frame["data"] for frame in frames if "data" in frame],
        }
    finally:
        server.stop()
        client.close()


def _cancelled(root: Path) -> dict[str, Any]:
    started_flag = threading.Event()
    release = threading.Event()

    def hold(_schema: Any, _value: Any) -> ScriptedResponse:
        started_flag.set()
        release.wait(20)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    server, client = _held_server(root, hold)
    try:
        _project(client, config=_literature_config())
        started = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        run_id = started.json()["run_id"]
        assert started_flag.wait(20)
        cancelled = client.post(f"/projects/lab-project/runs/{run_id}/cancel")
        assert cancelled.status_code == 200
        release.set()
        finished = server.application.wait("lab-project", run_id, timeout=60)
        status, frames = _collect(client, f"/projects/lab-project/runs/{run_id}/events/stream")
        assert status == 200
        return {
            "lifecycle": finished["lifecycle"],
            "stop_reason": finished["stop_reason"],
            "state": finished["state"],
            "frames": [frame["data"] for frame in frames if "data" in frame],
        }
    finally:
        release.set()
        server.stop()
        client.close()


def _interrupted(root: Path) -> dict[str, Any]:
    started_flag = threading.Event()
    release = threading.Event()

    def hold(_schema: Any, _value: Any) -> ScriptedResponse:
        started_flag.set()
        release.wait(20)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    server, client = _held_server(root, hold)
    try:
        _project(client, config=_literature_config())
        started = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        run_id = started.json()["run_id"]
        assert started_flag.wait(20)
        deadline = threading.Event()
        for _ in range(100):
            current = client.get(f"/projects/lab-project/runs/{run_id}").json()
            if current["lifecycle"] == "running":
                break
            deadline.wait(0.05)
        else:
            raise AssertionError(current)
        recovered = LocalApplication(
            root / "projects",
            tool_registry=_Literature().registry(),
            tool_dependencies=ToolDependencies(retrieval_facade=object(), graph_repository=object()),
            scripts={("lab", "local-7b"): [hold, *_answers()[1:]]},
        )
        found = recovered.list_runs("lab-project")
        match = [item for item in found["runs"] if item["run_id"] == run_id]
        assert match and match[0]["lifecycle"] == "interrupted"
        snapshot = client.get(f"/projects/lab-project/runs/{run_id}/events")
        frames = snapshot.json()["events"]
        assert server.launch_token not in snapshot.text
        return {
            "lifecycle": match[0]["lifecycle"],
            "stop_reason": match[0]["stop_reason"],
            "frames": frames,
        }
    finally:
        release.set()
        server.application.wait("lab-project", run_id, timeout=60)
        server.stop()
        client.close()


def _held_server(root: Path, hold: Any) -> tuple[LocalServer, httpx.Client]:
    application = LocalApplication(
        root / "projects",
        tool_registry=_Literature().registry(),
        tool_dependencies=ToolDependencies(retrieval_facade=object(), graph_repository=object()),
        scripts={("lab", "local-7b"): [hold, *_answers()[1:]]},
    )
    server = LocalServer(application)
    server.serve_in_thread()
    return server, _client(server)


def _collect(client: httpx.Client, path: str, headers: dict[str, str] | None = None) -> tuple[int, list[dict[str, Any]]]:
    response = client.get(path, headers=headers, timeout=60)
    return response.status_code, _parse(response.text)


def _partial(server: LocalServer, path: str) -> dict[str, Any]:
    client = _client(server)
    try:
        with client.stream("GET", path, timeout=30) as response:
            assert response.status_code == 200
            chunks: list[bytes] = []
            for chunk in response.iter_bytes():
                chunks.append(chunk)
                if b"\n\n" in b"".join(chunks):
                    break
        text = b"".join(chunks).decode("utf-8")
        frames = _parse(text)
        data = [frame for frame in frames if "data" in frame]
        assert data
        return {"frames": frames, "last_id": data[-1]["data"]["event_id"]}
    finally:
        client.close()


def _parse(text: str) -> list[dict[str, Any]]:
    frames = []
    for block in text.split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        frame: dict[str, Any] = {}
        data: list[str] = []
        for line in block.split("\n"):
            if line.startswith(":"):
                continue
            if line.startswith("id: "):
                frame["id"] = line[4:]
            elif line.startswith("event: "):
                frame["event"] = line[7:]
            elif line.startswith("data: "):
                data.append(line[6:])
        if data:
            frame["data"] = json.loads("\n".join(data))
        if frame:
            frames.append(frame)
    return frames


def _text(frames: list[dict[str, Any]]) -> str:
    return json.dumps(frames)

"""M1 — HypothesisStore unit tests."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable

import pytest

from programs import json_io
from programs.events import ProgramEventStore
from programs.hypotheses import HypothesisStore, hypothesis_content_hash
from programs.store import ProgramError, ProgramStore


def _program(tmp_path: Path) -> tuple[ProgramStore, HypothesisStore, str]:
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(
        title="Research",
        objective="Improve retrieval under noise",
    )
    store = HypothesisStore(programs)
    return programs, store, prog["program_id"]


def _minimal_fields() -> dict[str, object]:
    return {
        "statement": "Noise-aware reranking helps recall.",
        "rationale": "Prior work suggests calibration gaps under noise.",
        "assumptions": ["Evaluator labels are stable"],
        "success_criteria": ["Recall@10 improves"],
        "failure_criteria": ["No measurable change"],
    }


def _hyp_dir(tmp_path: Path, program_id: str) -> Path:
    return tmp_path / "programs" / "hypotheses" / program_id


def _portfolio_head_path(tmp_path: Path, program_id: str) -> Path:
    return _hyp_dir(tmp_path, program_id) / "portfolio.json"


def _portfolio_snap_path(tmp_path: Path, program_id: str, version: int) -> Path:
    return _hyp_dir(tmp_path, program_id) / "portfolio_versions" / f"{version}.json"


class _AtomicWriteFailHook:
    """Disarmable atomic_write_json failure injector for isolated workspaces."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        predicate: Callable[[Path], bool],
        *,
        exc: Exception | None = None,
    ) -> None:
        self.predicate = predicate
        self.exc = exc or OSError("injected atomic write failure")
        self.armed = True
        self.seen: list[Path] = []
        self._real = json_io.atomic_write_json
        monkeypatch.setattr(json_io, "atomic_write_json", self)
        monkeypatch.setattr("programs.hypotheses.atomic_write_json", self)

    def __call__(self, path: Path, body: dict) -> None:
        target = Path(path)
        if self.armed and self.predicate(target):
            self.seen.append(target)
            raise self.exc
        return self._real(target, body)

    def disarm(self) -> None:
        self.armed = False


def test_create_list_get_and_versions(tmp_path: Path) -> None:
    _, store, program_id = _program(tmp_path)
    hyp = store.create_hypothesis(program_id, **_minimal_fields())
    assert hyp["hypothesis_id"].startswith("hyp-")
    assert hyp["status"] == "proposed"
    assert hyp["head_version"]["revision"] == 1
    assert hyp["head_version"]["content_hash"].startswith("sha256:")

    listed = store.list_hypotheses(program_id)
    assert len(listed["hypotheses"]) == 1

    fetched = store.get_hypothesis(hyp["hypothesis_id"], include_versions=True)
    assert len(fetched["versions"]) == 1
    assert fetched["versions"][0]["version_id"] == hyp["head_version_id"]


def test_revision_bumps_portfolio(tmp_path: Path) -> None:
    _, store, program_id = _program(tmp_path)
    hyp = store.create_hypothesis(program_id, **_minimal_fields())
    portfolio = store.get_portfolio(program_id)
    ver_before = portfolio["portfolio_version"]

    store.add_revision(
        hyp["hypothesis_id"],
        statement="Noise-aware reranking helps recall (revised).",
        rationale="Updated after pilot.",
    )
    portfolio_after = store.get_portfolio(program_id)
    assert portfolio_after["portfolio_version"] == ver_before + 1
    snap = (
        tmp_path
        / "programs"
        / "hypotheses"
        / program_id
        / "portfolio_versions"
        / f"{portfolio_after['portfolio_version']}.json"
    )
    assert snap.is_file()


def test_status_transitions_and_noop(tmp_path: Path) -> None:
    _, store, program_id = _program(tmp_path)
    hyp = store.create_hypothesis(program_id, **_minimal_fields())
    accepted = store.transition_status(hyp["hypothesis_id"], status="accepted")
    assert accepted["status"] == "accepted"

    portfolio_mid = store.get_portfolio(program_id)
    again = store.transition_status(hyp["hypothesis_id"], status="accepted")
    assert again["status"] == "accepted"
    portfolio_after = store.get_portfolio(program_id)
    assert portfolio_after["portfolio_version"] == portfolio_mid["portfolio_version"]

    with pytest.raises(ProgramError) as exc:
        store.transition_status(hyp["hypothesis_id"], status="proposed")
    assert exc.value.code == "invalid_hypothesis_status"

    with pytest.raises(ProgramError) as exc2:
        store.transition_status(hyp["hypothesis_id"], status="superseded")
    assert exc2.value.code == "successor_required"


def test_relationship_symmetric_idempotent_and_conflict(tmp_path: Path) -> None:
    _, store, program_id = _program(tmp_path)
    a = store.create_hypothesis(program_id, statement="A", rationale="ra")
    b = store.create_hypothesis(program_id, statement="B", rationale="rb")

    r1 = store.record_relationship(
        program_id,
        relation_kind="equivalent_to",
        source_hypothesis_id=a["hypothesis_id"],
        target_hypothesis_id=b["hypothesis_id"],
        rationale="Same intent",
    )
    r2 = store.record_relationship(
        program_id,
        relation_kind="equivalent_to",
        source_hypothesis_id=b["hypothesis_id"],
        target_hypothesis_id=a["hypothesis_id"],
        rationale="Same intent",
    )
    assert r1["relationship_id"] == r2["relationship_id"]

    with pytest.raises(ProgramError) as exc:
        store.record_relationship(
            program_id,
            relation_kind="equivalent_to",
            source_hypothesis_id=a["hypothesis_id"],
            target_hypothesis_id=b["hypothesis_id"],
            rationale="Different rationale",
        )
    assert exc.value.code == "relationship_exists"


def test_ensure_portfolio_idempotent_and_objective_stable(tmp_path: Path) -> None:
    programs, store, program_id = _program(tmp_path)
    first = store.ensure_portfolio(program_id)
    programs.update_program(program_id, {"objective": "Changed objective later"})
    second = store.ensure_portfolio(program_id)
    assert first["portfolio_id"] == second["portfolio_id"]
    assert second["objective_snapshot"] == first["objective_snapshot"]
    assert second["portfolio_version"] == 1


def test_events_emitted(tmp_path: Path) -> None:
    _, store, program_id = _program(tmp_path)
    hyp = store.create_hypothesis(program_id, **_minimal_fields())
    store.transition_status(hyp["hypothesis_id"], status="accepted")
    events = ProgramEventStore(store.programs).list_events(program_id, limit=50)
    types = {e["event_type"] for e in events["events"]}
    assert "hypothesis_proposed" in types
    assert "portfolio_created" in types
    assert "portfolio_updated" in types
    assert "hypothesis_accepted" in types


def test_secrets_forbidden_in_metadata(tmp_path: Path) -> None:
    _, store, program_id = _program(tmp_path)
    with pytest.raises(ProgramError) as exc:
        store.create_hypothesis(
            program_id,
            **_minimal_fields(),
            metadata={"api_key": "hidden"},
        )
    assert exc.value.code == "secrets_forbidden"


def test_concurrent_create_under_lock(tmp_path: Path) -> None:
    _, store, program_id = _program(tmp_path)
    errors: list[Exception] = []

    def worker(i: int) -> None:
        try:
            store.create_hypothesis(
                program_id,
                statement=f"H{i}",
                rationale="r",
            )
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    listed = store.list_hypotheses(program_id)
    assert len(listed["hypotheses"]) == 8


def test_content_hash_normalises_whitespace() -> None:
    fields = {
        "statement": "  Hello   world ",
        "rationale": "Because",
        "assumptions": [],
        "success_criteria": [],
        "failure_criteria": [],
    }
    h1 = hypothesis_content_hash(fields)
    fields2 = dict(fields)
    fields2["statement"] = "Hello world"
    assert h1 == hypothesis_content_hash(fields2)


def test_restart_durability(tmp_path: Path) -> None:
    programs, store, program_id = _program(tmp_path)
    hyp = store.create_hypothesis(program_id, **_minimal_fields())
    hid = hyp["hypothesis_id"]
    store2 = HypothesisStore(programs)
    reloaded = store2.get_hypothesis(hid)
    assert reloaded["hypothesis_id"] == hid
    raw = json.loads(
        (tmp_path / "programs" / "hypotheses" / program_id / f"{hid}.json").read_text(
            encoding="utf-8"
        )
    )
    assert raw["kind"] == "research_hypothesis"


                                                                                     


def test_initial_snapshot_write_fails_no_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, store, program_id = _program(tmp_path)
    hook = _AtomicWriteFailHook(
        monkeypatch,
        lambda p: p.name == "1.json" and "portfolio_versions" in p.parts,
    )
    with pytest.raises(OSError):
        store.ensure_portfolio(program_id)
    assert not _portfolio_head_path(tmp_path, program_id).is_file()
    assert not _portfolio_snap_path(tmp_path, program_id, 1).is_file()
    hook.disarm()
    created = store.ensure_portfolio(program_id)
    assert created["portfolio_version"] == 1
    assert _portfolio_snap_path(tmp_path, program_id, 1).is_file()
    assert store.get_portfolio(program_id)["portfolio_id"] == created["portfolio_id"]


def test_initial_head_publication_fails_leaves_unreferenced_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, store, program_id = _program(tmp_path)
    hook = _AtomicWriteFailHook(
        monkeypatch,
        lambda p: p.name == "portfolio.json",
    )
    with pytest.raises(OSError):
        store.ensure_portfolio(program_id)
    assert not _portfolio_head_path(tmp_path, program_id).is_file()
    snap = _portfolio_snap_path(tmp_path, program_id, 1)
    assert snap.is_file()
    orphan = json.loads(snap.read_text(encoding="utf-8"))

    hook.disarm()

                                                                
    store._publish_portfolio_version_unlocked(program_id, dict(orphan))
    head = store.get_portfolio(program_id)
    assert head["portfolio_version"] == 1
    assert head["portfolio_id"] == orphan["portfolio_id"]

                                                                             
    conflict_body = dict(orphan)
    conflict_body["objective_snapshot"] = "Different objective"
    conflict_body["objective_fingerprint"] = "sha256:deadbeef"
    with pytest.raises(ProgramError) as exc:
        store._write_portfolio_snapshot_unlocked(program_id, 1, conflict_body)
    assert exc.value.code == "portfolio_snapshot_conflict"
    assert json.loads(snap.read_text(encoding="utf-8")) == orphan


def test_bump_snapshot_write_fails_preserves_previous_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, store, program_id = _program(tmp_path)
    hyp = store.create_hypothesis(program_id, **_minimal_fields())
    before = store.get_portfolio(program_id)
    assert before["portfolio_version"] >= 1
    snap_n = _portfolio_snap_path(tmp_path, program_id, before["portfolio_version"])
    assert snap_n.is_file()
    next_name = f"{before['portfolio_version'] + 1}.json"

    _AtomicWriteFailHook(
        monkeypatch,
        lambda p: p.name == next_name and "portfolio_versions" in p.parts,
    )
    with pytest.raises(OSError):
        store.add_revision(
            hyp["hypothesis_id"],
            statement="Revised statement for bump fail",
            rationale="r",
        )
    after = store.get_portfolio(program_id)
    assert after["portfolio_version"] == before["portfolio_version"]
    assert after["portfolio_id"] == before["portfolio_id"]
    assert snap_n.is_file()
    assert not _portfolio_snap_path(
        tmp_path, program_id, before["portfolio_version"] + 1
    ).is_file()


def test_bump_head_publication_fails_after_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, store, program_id = _program(tmp_path)
    hyp = store.create_hypothesis(program_id, **_minimal_fields())
    before = store.get_portfolio(program_id)
    n = before["portfolio_version"]
    next_ver = n + 1
    head_path = _portfolio_head_path(tmp_path, program_id)
    original_head = json.loads(head_path.read_text(encoding="utf-8"))

                                                                          
    real = json_io.atomic_write_json
    armed = {"fail_head": False}

    def wrapper(path: Path, body: dict) -> None:
        target = Path(path)
        if target.name == f"{next_ver}.json" and "portfolio_versions" in target.parts:
            real(target, body)
            armed["fail_head"] = True
            return
        if armed["fail_head"] and target.name == "portfolio.json":
            raise OSError("injected head publication failure")
        return real(target, body)

    monkeypatch.setattr(json_io, "atomic_write_json", wrapper)
    monkeypatch.setattr("programs.hypotheses.atomic_write_json", wrapper)

    with pytest.raises(OSError):
        store.add_revision(
            hyp["hypothesis_id"],
            statement="Revised after snapshot ok",
            rationale="r",
        )

    assert json.loads(head_path.read_text(encoding="utf-8"))["portfolio_version"] == n
    assert _portfolio_snap_path(tmp_path, program_id, n).is_file()
    assert _portfolio_snap_path(tmp_path, program_id, next_ver).is_file()
    reloaded = store.get_portfolio(program_id)
    assert reloaded["portfolio_version"] == n
    assert reloaded["portfolio_id"] == original_head["portfolio_id"]


def test_revision_path_preserves_portfolio_invariant_on_snapshot_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, store, program_id = _program(tmp_path)
    hyp = store.create_hypothesis(program_id, **_minimal_fields())
    prev_head = hyp["head_version_id"]
    before = store.get_portfolio(program_id)
    next_name = f"{before['portfolio_version'] + 1}.json"
    hook = _AtomicWriteFailHook(
        monkeypatch,
        lambda p: p.name == next_name and "portfolio_versions" in p.parts,
    )
    with pytest.raises(OSError):
        store.add_revision(
            hyp["hypothesis_id"],
            statement="New revision body",
            rationale="r",
        )
                                                                                     
    assert store.get_portfolio(program_id)["portfolio_version"] == before["portfolio_version"]
    current = store.get_hypothesis(hyp["hypothesis_id"], include_versions=True)
                                                                             
    assert current["head_version_id"] != prev_head
    assert len(current["versions"]) >= 2
    assert _portfolio_snap_path(tmp_path, program_id, before["portfolio_version"]).is_file()

    hook.disarm()
                                                                                
    retried = store.add_revision(
        hyp["hypothesis_id"],
        statement="Retry revision body",
        rationale="r",
    )
    assert retried["version"]["revision"] >= 3
    assert store.get_portfolio(program_id)["portfolio_version"] == before["portfolio_version"] + 1


def test_status_transition_snapshot_fail_preserves_portfolio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, store, program_id = _program(tmp_path)
    hyp = store.create_hypothesis(program_id, **_minimal_fields())
    before = store.get_portfolio(program_id)
    next_name = f"{before['portfolio_version'] + 1}.json"
    hook = _AtomicWriteFailHook(
        monkeypatch,
        lambda p: p.name == next_name and "portfolio_versions" in p.parts,
    )
    with pytest.raises(OSError):
        store.transition_status(hyp["hypothesis_id"], status="accepted")
    assert store.get_portfolio(program_id)["portfolio_version"] == before["portfolio_version"]
                                                                                       
    assert store.get_hypothesis(hyp["hypothesis_id"])["status"] == "accepted"

    hook.disarm()
                                                                                     
    mid = store.get_portfolio(program_id)["portfolio_version"]
    store.transition_status(hyp["hypothesis_id"], status="accepted")
    assert store.get_portfolio(program_id)["portfolio_version"] == mid
    store.add_revision(
        hyp["hypothesis_id"],
        statement="After status partial fail",
        rationale="r",
    )
    assert store.get_portfolio(program_id)["portfolio_version"] == mid + 1


def test_relationship_path_snapshot_fail_preserves_portfolio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, store, program_id = _program(tmp_path)
    a = store.create_hypothesis(program_id, statement="A", rationale="ra")
    b = store.create_hypothesis(program_id, statement="B", rationale="rb")
    before = store.get_portfolio(program_id)
    next_name = f"{before['portfolio_version'] + 1}.json"
    hook = _AtomicWriteFailHook(
        monkeypatch,
        lambda p: p.name == next_name and "portfolio_versions" in p.parts,
    )
    with pytest.raises(OSError):
        store.record_relationship(
            program_id,
            relation_kind="equivalent_to",
            source_hypothesis_id=a["hypothesis_id"],
            target_hypothesis_id=b["hypothesis_id"],
            rationale="Same intent",
        )
    assert store.get_portfolio(program_id)["portfolio_version"] == before["portfolio_version"]
    hook.disarm()

                                                                               
                                                                                       
    rel = store.record_relationship(
        program_id,
        relation_kind="equivalent_to",
        source_hypothesis_id=a["hypothesis_id"],
        target_hypothesis_id=b["hypothesis_id"],
        rationale="Same intent",
    )
    assert rel["relationship_id"].startswith("hrel-")
    portfolio = store.get_portfolio(program_id)
    # Membership may still omit the relationship after the partial failure + idempotent return.
    snap_ver = portfolio["portfolio_version"]
    snap_before = _portfolio_snap_path(tmp_path, program_id, snap_ver).read_text(
        encoding="utf-8"
    )
    again = store.record_relationship(
        program_id,
        relation_kind="equivalent_to",
        source_hypothesis_id=a["hypothesis_id"],
        target_hypothesis_id=b["hypothesis_id"],
        rationale="Same intent",
    )
    assert again["relationship_id"] == rel["relationship_id"]
    assert store.get_portfolio(program_id)["portfolio_version"] == snap_ver
    assert (
        _portfolio_snap_path(tmp_path, program_id, snap_ver).read_text(encoding="utf-8")
        == snap_before
    )
                                                                                   
    store.create_hypothesis(program_id, statement="C", rationale="rc")
    after = store.get_portfolio(program_id)
    assert after["portfolio_version"] == snap_ver + 1
    assert _portfolio_snap_path(tmp_path, program_id, after["portfolio_version"]).is_file()


def test_missing_snapshot_on_read_fails_closed(tmp_path: Path) -> None:
    _, store, program_id = _program(tmp_path)
    store.ensure_portfolio(program_id)
    portfolio = store.get_portfolio(program_id)
    snap = _portfolio_snap_path(tmp_path, program_id, portfolio["portfolio_version"])
    assert snap.is_file()
    snap.unlink()
    with pytest.raises(ProgramError) as exc:
        store.get_portfolio(program_id)
    assert exc.value.code == "corrupt_portfolio"
                                                                             
    assert _portfolio_head_path(tmp_path, program_id).is_file()


def test_mismatched_snapshot_on_read_fails_closed(tmp_path: Path) -> None:
    _, store, program_id = _program(tmp_path)
    store.ensure_portfolio(program_id)
    portfolio = store.get_portfolio(program_id)
    snap = _portfolio_snap_path(tmp_path, program_id, portfolio["portfolio_version"])

                  
    snap.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ProgramError) as exc:
        store.get_portfolio(program_id)
    assert exc.value.code == "corrupt_portfolio"

                                                                 
    head = json.loads(_portfolio_head_path(tmp_path, program_id).read_text(encoding="utf-8"))
    for field, value in (
        ("portfolio_id", "hport-" + ("a" * 16)),
        ("program_id", "prog-" + ("b" * 16)),
        ("portfolio_version", 99),
        ("hypothesis_ids", ["hyp-" + ("c" * 16)]),
    ):
        body = dict(head)
        body[field] = value
        snap.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(ProgramError) as exc2:
            store.get_portfolio(program_id)
        assert exc2.value.code == "corrupt_portfolio"


def test_historical_snapshots_remain_readable_after_bumps(tmp_path: Path) -> None:
    _, store, program_id = _program(tmp_path)
    hyp = store.create_hypothesis(program_id, **_minimal_fields())
    v1 = json.loads(_portfolio_snap_path(tmp_path, program_id, 1).read_text(encoding="utf-8"))
    store.transition_status(hyp["hypothesis_id"], status="accepted")
    store.add_revision(
        hyp["hypothesis_id"],
        statement="Still historical compatible",
        rationale="r",
    )
                                                               
    v1_after = json.loads(
        _portfolio_snap_path(tmp_path, program_id, 1).read_text(encoding="utf-8")
    )
    assert v1_after == v1
    current = store.get_portfolio(program_id)
    assert current["portfolio_version"] >= 3
    assert _portfolio_snap_path(tmp_path, program_id, current["portfolio_version"]).is_file()
                                      
    mid = current["portfolio_version"]
    store.transition_status(hyp["hypothesis_id"], status="accepted")
    assert store.get_portfolio(program_id)["portfolio_version"] == mid
    assert current["hypothesis_ids"] == sorted(current["hypothesis_ids"])
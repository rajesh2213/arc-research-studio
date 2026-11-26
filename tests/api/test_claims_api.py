"""verification — claim ledger HTTP and Architect claim facade."""

from __future__ import annotations

from pathlib import Path

from programs.store import ProgramError
from api.claims import CLAIM_ROUTE_CATALOG, select_verification_task
from api.http import ROUTE_CATALOG
from tests.api.test_local_api import _literature_config, _project, _server


def test_claim_routes_are_catalogued_without_rejected_aliases() -> None:
    for route in CLAIM_ROUTE_CATALOG:
        assert route in ROUTE_CATALOG
    joined = "\n".join(ROUTE_CATALOG)
    assert "/claims/{claim_id}/verifications" not in joined
    assert "/claims/{claim_id}/status" not in joined
    assert "architect/claims/discover" not in joined


def test_select_verification_prefers_active_then_latest_creation_order() -> None:
    claim = {
        "claim_id": "claim-abc",
        "active_verification_task_id": "task-older",
    }
    tasks = [
        {
            "task_id": "task-newer",
            "created_at": "2020-01-02T00:00:00Z",
            "metadata": {"purpose": "verification", "claim_id": "claim-abc"},
        },
        {
            "task_id": "task-older",
            "created_at": "2020-01-01T00:00:00Z",
            "metadata": {"purpose": "verification", "claim_id": "claim-abc"},
        },
        {
            "task_id": "task-other",
            "created_at": "2021-01-01T00:00:00Z",
            "metadata": {"purpose": "research", "claim_id": "claim-abc"},
        },
    ]
    chosen, active = select_verification_task(tasks, claim)
    assert active is True
    assert chosen is not None and chosen["task_id"] == "task-older"
    claim["active_verification_task_id"] = None
    chosen, active = select_verification_task(tasks, claim)
    assert active is False
    assert chosen is not None and chosen["task_id"] == "task-newer"


def test_claim_evidence_verify_and_history(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id = _make_program(client)
        base = f"/projects/lab-project/programs/{program_id}"

        created = client.post(
            f"{base}/claims",
            json={"statement": "Hybrid recall improved.", "idempotency_key": "claim-1"},
        )
        assert created.status_code == 200, created.text
        body = created.json()
        assert body["replayed"] is False
        claim = body["claim"]
        claim_id = claim["claim_id"]
        version_id = claim["head_version_id"]
        assert claim["status"] == "Proposed"
        assert claim["created_by"]["actor_kind"] == "operator"
        assert body["claim_version"]["claim_version_id"] == version_id

        replay = client.post(
            f"{base}/claims",
            json={"statement": "Hybrid recall improved.", "idempotency_key": "claim-1"},
            headers={"Idempotency-Key": "claim-1"},
        )
        assert replay.status_code == 200, replay.text
        assert replay.json()["replayed"] is True
        assert replay.json()["claim"]["claim_id"] == claim_id

        conflict = client.post(
            f"{base}/claims",
            json={"statement": "A different statement.", "idempotency_key": "claim-1"},
        )
        assert conflict.status_code == 409
        assert conflict.json()["error"]["code"] == "idempotency_conflict"

        spoof = client.post(
            f"{base}/claims",
            json={
                "statement": "Spoofed actor",
                "idempotency_key": "claim-spoof",
                "actor": {"actor_kind": "decision_service"},
            },
        )
        assert spoof.status_code == 400
        assert spoof.json()["error"]["code"] == "invalid_request"

        listed = client.get(f"{base}/claims")
        assert listed.status_code == 200
        assert listed.json()["claims"][0]["claim_id"] == claim_id

        fetched = client.get(f"{base}/claims/{claim_id}")
        assert fetched.status_code == 200
        assert fetched.json()["claim"]["head_version_id"] == version_id

        missing = client.get(f"{base}/claims/claim-doesnotexist0001")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "unknown_claim"
        bad_id = client.get(f"{base}/claims/not-a-claim")
        assert bad_id.status_code == 400
        assert bad_id.json()["error"]["code"] == "invalid_claim_id"

        patched = client.patch(f"{base}/claims/{claim_id}", json={"status": "Verified"})
        assert patched.status_code == 405

        versioned = client.post(
            f"{base}/claims/{claim_id}/versions",
            json={"statement": "Hybrid recall improved on the holdout.", "idempotency_key": "ver-1"},
        )
        assert versioned.status_code == 200, versioned.text
        assert versioned.json()["replayed"] is False
        new_version = versioned.json()["claim_version"]["claim_version_id"]
        assert new_version != version_id
        version_replay = client.post(
            f"{base}/claims/{claim_id}/versions",
            json={"statement": "Hybrid recall improved on the holdout.", "idempotency_key": "ver-1"},
        )
        assert version_replay.status_code == 200, version_replay.text
        assert version_replay.json()["replayed"] is True
        assert version_replay.json()["claim_version"]["claim_version_id"] == new_version

        versions = client.get(f"{base}/claims/{claim_id}/versions")
        assert versions.status_code == 200
        assert len(versions.json()["versions"]) == 2
        one = client.get(f"{base}/claims/{claim_id}/versions/{new_version}")
        assert one.status_code == 200
        relations = client.get(f"{base}/claims/{claim_id}/relationships")
        assert relations.status_code == 200
        assert relations.json()["relationships"] == []
        rel_post = client.post(f"{base}/claims/{claim_id}/relationships", json={})
        assert rel_post.status_code == 405

        evidence = client.post(
            f"{base}/evidence",
            json={
                "kind": "operator_upload",
                "role_class": "original",
                "idempotency_key": "ev-1",
                "statement": "Holdout table shows a gain.",
            },
        )
        assert evidence.status_code == 200, evidence.text
        assert evidence.json()["replayed"] is False
        evidence_id = evidence.json()["evidence"]["evidence_id"]
        unlinked = client.get(f"{base}/claims/{claim_id}/evidence")
        assert unlinked.status_code == 200
        assert unlinked.json()["evidence"] == []
        got_ev = client.get(f"{base}/evidence/{evidence_id}")
        assert got_ev.status_code == 200
        assert got_ev.json()["evidence"]["evidence_id"] == evidence_id

        linked = client.post(
            f"{base}/claims/{claim_id}/evidence",
            json={
                "evidence_id": evidence_id,
                "polarity": "supports",
                "idempotency_key": "link-1",
            },
        )
        assert linked.status_code == 200, linked.text
        assert linked.json()["replayed"] is False
        assert linked.json()["claim"]["status"] != "Verified"
        link_replay = client.post(
            f"{base}/claims/{claim_id}/evidence",
            json={
                "evidence_id": evidence_id,
                "polarity": "supports",
                "idempotency_key": "link-1",
            },
        )
        assert link_replay.status_code == 200
        assert link_replay.json()["replayed"] is True
        link_conflict = client.post(
            f"{base}/claims/{claim_id}/evidence",
            json={
                "evidence_id": evidence_id,
                "polarity": "contradicts",
                "idempotency_key": "link-1",
            },
        )
        assert link_conflict.status_code == 409
        assert link_conflict.json()["error"]["code"] == "idempotency_conflict"

        for suffix in ("verifications", "status"):
            denied = client.get(f"{base}/claims/{claim_id}/{suffix}")
            assert denied.status_code == 404
            assert denied.json()["error"]["code"] == "unknown_route"

        verified = _install_decision_block(server)
        verify = client.post(
            f"{base}/claims/{claim_id}/verify",
            json={"idempotency_key": "verify-1", "start": False},
        )
        assert verify.status_code == 200, verify.text
        verify_body = verify.json()
        assert verify_body["replayed"] is False
        assert verify_body["claim"]["status"] == "Verification pending"
        assert verify_body["claim"]["status"] != "Verified"
        task = verify_body["verification_task"]
        assert task["metadata"]["purpose"] == "verification"
        assert task["metadata"]["claim_version_id"] == new_version
        assert "kind" not in task["metadata"]
        attempt = verify_body["attempt"]
        assert attempt["status"] == "queued"
        assert attempt["run_id"] is None
        assert verified["items"] == []

        verify_replay = client.post(
            f"{base}/claims/{claim_id}/verify",
            json={"idempotency_key": "verify-1", "start": False},
        )
        assert verify_replay.status_code == 200, verify_replay.text
        assert verify_replay.json()["replayed"] is True
        assert verify_replay.json()["verification_task"]["task_id"] == task["task_id"]

        verify_conflict = client.post(
            f"{base}/claims/{claim_id}/verify",
            json={
                "idempotency_key": "verify-1",
                "mode": "refute_check",
                "claim_version_id": version_id,
            },
        )
        assert verify_conflict.status_code == 409
        assert verify_conflict.json()["error"]["code"] == "idempotency_conflict"

        pending = client.post(
            f"{base}/claims/{claim_id}/verify",
            json={"idempotency_key": "verify-2"},
        )
        assert pending.status_code == 409
        assert pending.json()["error"]["code"] == "verification_already_pending"

        view = client.get(f"{base}/claims/{claim_id}/verification")
        assert view.status_code == 200, view.text
        assert view.json()["verification"]["active"] is True
        assert view.json()["verification"]["task"]["task_id"] == task["task_id"]

        history = client.get(f"{base}/claims/{claim_id}/history")
        assert history.status_code == 200, history.text
        types = {row["event_type"] for row in history.json()["events"]}
        assert "claim_proposed" in types
        assert "claim_verification_requested" in types
        assert history.json()["decisions"] == []

        discover = client.post(f"{base}/architect/claims/discover", json={})
        assert discover.status_code == 404
        assert discover.json()["error"]["code"] == "unknown_route"
    finally:
        server.stop()
        client.close()


def test_attest_fails_closed_and_architect_cannot_verify(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id = _make_program(client)
        base = f"/projects/lab-project/programs/{program_id}"
        created = client.post(
            f"{base}/claims",
            json={"statement": "Needs an operator.", "idempotency_key": "att-claim"},
        )
        assert created.status_code == 200, created.text
        claim_id = created.json()["claim"]["claim_id"]
        calls = _spy_decision_apply(server)

        blocked = claims_client_post(
            client,
            f"{base}/claims/{claim_id}/attest",
            {
                "statement": "I attest this.",
                "result_ids": ["vres-abcdef0123456789"],
            },
        )
        assert blocked.status_code == 409
        assert blocked.json()["error"]["code"] == "attest_operator_identity_unavailable"
        assert calls["items"] == []

        server.application.server_operator_identity = {
            "actor_kind": "architect",
            "id": "architect",
        }
        architect_attest = claims_client_post(
            client,
            f"{base}/claims/{claim_id}/attest",
            {
                "statement": "Architect must not attest.",
                "result_ids": ["vres-abcdef0123456789"],
            },
        )
        assert architect_attest.status_code == 409
        assert architect_attest.json()["error"]["code"] == "architect_verified_forbidden"
        assert calls["items"] == []

        client_actor = claims_client_post(
            client,
            f"{base}/claims/{claim_id}/attest",
            {
                "statement": "Client actor ignored.",
                "result_ids": ["vres-abcdef0123456789"],
                "actor": {"actor_kind": "operator", "id": "forged"},
            },
        )
        assert client_actor.status_code == 400
        assert calls["items"] == []

        server.application.server_operator_identity = {
            "actor_kind": "operator",
            "id": "op-server-1",
        }
        flowed = claims_client_post(
            client,
            f"{base}/claims/{claim_id}/attest",
            {
                "statement": "Operator attestation.",
                "result_ids": ["vres-abcdef0123456789"],
            },
        )
        assert flowed.status_code == 409, flowed.text
        assert flowed.json()["error"]["code"] == "verification_incomplete"
        assert len(calls["items"]) == 1
        attestation = calls["items"][0]["attestation"]
        assert attestation["operator_id"] == "op-server-1"
        assert attestation["actor_kind"] == "operator"
        assert attestation["mechanism_id"] == "human_attestation"
        still = client.get(f"{base}/claims/{claim_id}")
        assert still.json()["claim"]["status"] == "Proposed"

        disabled = client.get(f"{base}/architect/claims")
        assert disabled.status_code == 409
        assert disabled.json()["error"]["code"] == "architect_not_enabled"
        enabled = client.post(
            f"{base}/architect/enable",
            json={"mandate": "Read claims and request verification only."},
        )
        assert enabled.status_code == 200, enabled.text
        listed = client.get(f"{base}/architect/claims")
        assert listed.status_code == 200, listed.text
        assert listed.json()["read_only"] is True
        assert listed.json()["claims"][0]["claim_id"] == claim_id

        calls["items"].clear()
        requested = client.post(
            f"{base}/architect/claims/{claim_id}/request-verification",
            json={"idempotency_key": "arch-verify-1", "start": False},
        )
        assert requested.status_code == 200, requested.text
        assert requested.json()["claim"]["status"] == "Verification pending"
        assert requested.json()["claim"]["status"] != "Verified"
        assert calls["items"] == []
        complete = client.post(
            f"{base}/architect/claims/{claim_id}/verify-complete",
            json={"status": "Verified"},
        )
        assert complete.status_code == 404
    finally:
        server.stop()
        client.close()


def test_http_never_calls_apply_verification_decision(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id = _make_program(client)
        base = f"/projects/lab-project/programs/{program_id}"
        claims = server.application.claim_store("lab-project")

        def boom(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("HTTP called apply_verification_decision")

        claims.apply_verification_decision = boom
        claims.apply_verification_decision_unlocked = boom
        created = client.post(
            f"{base}/claims",
            json={"statement": "No direct trust write.", "idempotency_key": "direct-1"},
        )
        assert created.status_code == 200, created.text
        claim_id = created.json()["claim"]["claim_id"]
        evidence = client.post(
            f"{base}/evidence",
            json={
                "kind": "operator_upload",
                "idempotency_key": "direct-ev",
                "statement": "A note.",
            },
        )
        assert evidence.status_code == 200, evidence.text
        linked = client.post(
            f"{base}/claims/{claim_id}/evidence",
            json={
                "evidence_id": evidence.json()["evidence"]["evidence_id"],
                "role": "supports",
                "idempotency_key": "direct-link",
            },
        )
        assert linked.status_code == 200, linked.text
        assert linked.json()["claim"]["status"] != "Verified"
        verified = client.post(
            f"{base}/claims/{claim_id}/verify",
            json={"idempotency_key": "direct-verify"},
        )
        assert verified.status_code == 200, verified.text
        assert verified.json()["claim"]["status"] != "Verified"
    finally:
        server.stop()
        client.close()


def test_http_expect_entity_version_conflict_on_version_and_attest(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id = _make_program(client)
        base = f"/projects/lab-project/programs/{program_id}"
        created = client.post(
            f"{base}/claims",
            json={"statement": "Version pin.", "idempotency_key": "ev-claim"},
        )
        assert created.status_code == 200, created.text
        claim = created.json()["claim"]
        claim_id = claim["claim_id"]
        ev = claim["entity_version"]

        stale = client.post(
            f"{base}/claims/{claim_id}/versions",
            json={
                "statement": "Stale pin should fail.",
                "idempotency_key": "ev-ver-stale",
                "expect_entity_version": ev + 99,
            },
        )
        assert stale.status_code == 409
        assert stale.json()["error"]["code"] == "concurrent_modification"

        ok = client.post(
            f"{base}/claims/{claim_id}/versions",
            json={
                "statement": "Fresh version.",
                "idempotency_key": "ev-ver-ok",
                "expect_entity_version": ev,
            },
        )
        assert ok.status_code == 200, ok.text
        new_ev = ok.json()["claim"]["entity_version"]
        assert new_ev > ev

        calls = _spy_decision_apply(server)
        server.application.server_operator_identity = {
            "actor_kind": "operator",
            "id": "op-server-1",
        }
        bad_attest = claims_client_post(
            client,
            f"{base}/claims/{claim_id}/attest",
            {
                "statement": "Stale attest.",
                "result_ids": ["vres-abcdef0123456789"],
                "expect_entity_version": ev,
            },
        )
        assert bad_attest.status_code == 409
        assert bad_attest.json()["error"]["code"] == "concurrent_modification"
        assert calls["items"] == []
    finally:
        server.stop()
        client.close()


def _make_program(client) -> str:
    created = client.post(
        "/projects/lab-project/programs",
        json={
            "title": "Claim ledger",
            "objective": "Record claims without marking them Verified over HTTP",
            "status": "active",
        },
    )
    assert created.status_code == 200, created.text
    return created.json()["program"]["program_id"]


def _spy_decision_apply(server) -> dict[str, list]:
    calls: dict[str, list] = {"items": []}
    service = server.application.verification_decision_service("lab-project")

    def spy(**kwargs: object) -> dict:
        calls["items"].append(kwargs)
        raise ProgramError(
            "verification_incomplete",
            "attestation stopped before a trust terminal",
            fields=["result_ids"],
        )

    service.apply = spy
    return calls


def _install_decision_block(server) -> dict[str, list]:
    return _spy_decision_apply(server)


def claims_client_post(client, url: str, payload: dict):
    return client.post(url, json=payload)

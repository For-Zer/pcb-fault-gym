"""Shared fixtures: the real 555 netlist, a paper's answer key, and offline graph builders.

The unit suite runs entirely offline.  It is built on two kinds of truth:

* a **captured real netlist** of the ``呼吸灯板-555`` board (exported through the live CLI by
  ``eda-core``'s own verification script and committed under ``tests/data``), which is what every
  fault's plan and impact model is checked against;
* a **synthetic answer key** produced by replaying the faults in memory, so the grader's rules can
  be exercised exhaustively without an editor.

The end-to-end suite is marked ``integration`` and drives the real editor; it is the one that
proves the exam files are genuine.

Imports of the builder and grader are deliberately lazy: the fault library is a standalone layer,
and keeping its tests runnable without the editor-facing modules makes that boundary real rather
than aspirational.

Scratch-paper cleanup
---------------------
The builder writes every paper as a **real project folder** under the editor's project root (that is
the only place the editor persists projects), so the integration suite must remove what it creates.
Until this guard existed the suite left ``pfg-e2e*`` folders behind on every run.  Cleanup follows the
same two-guard shape as the sibling repositories: the folder name must carry a scratch prefix **and**
be a direct child of the configured work directory, and a protected-name list keeps the shipped demo
and any user paper out of reach.  Teardown failures are swallowed: cleanup must never mask a test
failure.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
sys.path.insert(0, str(ROOT / "src"))

#: Paper-name prefixes the tests may create and therefore may delete.
SCRATCH_PAPER_PREFIXES: tuple[str, ...] = ("pfg-e2e", "pfg-test-", "pfg-cal-", "pfg-obf-")

#: Papers that must never be removed, even if a test name collided with them.
PROTECTED_PAPER_NAMES: frozenset[str] = frozenset({"pfg-demo", "pfg-verify"})


def _work_dir(project_root: str | Path | None = None) -> Path:
    """The work directory the builder writes papers into."""
    from pcb_fault_gym import exam_builder as eb

    root = Path(project_root or eb.DEFAULT_PROJECT_ROOT)
    return root / eb.DEFAULT_WORK_SUBDIR


def remove_scratch_paper(
    name: str, *, work_dir: str | Path | None = None, project_root: str | Path | None = None
) -> None:
    """Delete one throwaway paper folder — and nothing else.

    ``name`` is either a paper name or an answer-key mapping/path (the caller usually has one of
    those).  A miss is a no-op rather than an error.
    """
    resolved_name = _paper_name_of(name)
    if not resolved_name:
        return
    base = Path(work_dir) if work_dir is not None else _work_dir(project_root)
    try:
        base = base.resolve()
    except OSError:  # pragma: no cover - a vanished base is already clean
        return
    target = (base / resolved_name).resolve()
    if target.parent != base:
        return
    if target.name in PROTECTED_PAPER_NAMES:
        return
    if not any(target.name.startswith(prefix) for prefix in SCRATCH_PAPER_PREFIXES):
        return
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)


def _paper_name_of(source: Any) -> str:
    """The paper name behind a name, a path, an in-memory answer key, or a built package."""
    if isinstance(source, str):
        candidate = Path(source)
        if candidate.suffix == ".json" or candidate.name == "answer_key.json":
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return candidate.parent.name if candidate.name == "answer_key.json" else candidate.name
            return str(payload.get("paper_name") or "")
        return source
    if isinstance(source, Path):
        return _paper_name_of(str(source))
    if isinstance(source, dict):
        return str(source.get("paper_name") or "")
    # An ExamPackage (or anything shaped like one) carries the paper name directly.
    name = getattr(source, "paper_name", None)
    if isinstance(name, str) and name:
        return name
    return ""


def remove_scratch_papers(
    sources: Iterable[Any], *, work_dir: str | Path | None = None, project_root: str | Path | None = None
) -> None:
    """Delete several throwaway papers (a paper and its reference-answer variants)."""
    for source in sources:
        remove_scratch_paper(source, work_dir=work_dir, project_root=project_root)


def sweep_scratch_papers(*, project_root: str | Path | None = None) -> list[str]:
    """Delete every scratch paper left in the work directory; returns the names removed.

    Used as a session-level safety net: a test that fails before its own teardown still must not leave
    a folder in the user's project root.
    """
    base = _work_dir(project_root)
    if not base.exists():
        return []
    removed: list[str] = []
    for child in sorted(base.iterdir()):
        if not child.is_dir():
            continue
        name = child.name
        if name in PROTECTED_PAPER_NAMES:
            continue
        if not any(name.startswith(prefix) for prefix in SCRATCH_PAPER_PREFIXES):
            continue
        shutil.rmtree(child, ignore_errors=True)
        removed.append(name)
    return removed


@pytest.fixture(scope="session", autouse=True)
def _sweep_scratch_papers_after_the_suite() -> Iterable[None]:
    """Remove scratch papers once the whole session is done, whatever happened inside it."""
    yield
    try:
        sweep_scratch_papers()
    except Exception:  # noqa: BLE001 - teardown must never mask a test failure
        pass

from eda_core.netlist import NetlistGraph, parse_jlceda_netlist  # noqa: E402

from pcb_fault_gym.faults import PLAYBOOK  # noqa: E402


@pytest.fixture(scope="session")
def real_netlist_payload() -> dict[str, Any]:
    """The raw JLCEDA netlist JSON captured from the real 555 project."""
    path = DATA / "netlist_555_page0.json"
    if not path.exists():  # pragma: no cover - fixture data is committed
        pytest.skip(f"missing fixture {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def board(real_netlist_payload: dict[str, Any]) -> NetlistGraph:
    """The healthy 555 board as a canonical netlist graph.

    The captured real netlist has 26 components / 22 nets / 72 connected pins and 15 isolated
    pins; those counts are asserted by ``eda-core``'s own verification script, so pinning them
    here catches a corrupted fixture rather than a code change.
    """
    graph = parse_jlceda_netlist(real_netlist_payload)
    assert len(graph.components) == 26
    assert len(graph.nets) == 22
    assert len(graph.pins()) == 72
    return graph


@pytest.fixture(scope="session")
def answer_key_payload(board: NetlistGraph) -> dict[str, Any]:
    """A synthetic answer key for the shipped three-fault paper.

    Built the same way the real builder does it — plan each fault, replay it in memory, assemble
    the per-fault evidence and standard answers — but without touching the editor.  That keeps
    grader tests fast and deterministic while still exercising the real planning/evidence code.
    """
    from pcb_fault_gym import exam_builder as eb

    spec = eb.ExamSpec(paper_name="synthetic-paper", fault_ids=PLAYBOOK)
    plans = eb.plan_faults(spec, board)
    assert not [plan for plan in plans if plan.error], [plan.error for plan in plans]

    faults: list[dict[str, Any]] = []
    standards: list[dict[str, Any]] = []
    for plan in plans:
        evidence = eb._evidence_for(
            plan,
            board,
            eb.replay_ops(board, [op for p in plans for op in p.ops]),
            erc_healthy=[],
            erc_faulty=[],
        )
        faults.append(evidence.to_dict())
        standards.append(eb._stand_answer(plan, board).to_dict())

    return {
        "schema": eb.ANSWER_KEY_SCHEMA,
        "gym_version": "test",
        "paper_name": "synthetic-paper",
        "total_weight": sum(item["weight"] for item in faults),
        "healthy_netlist": board.to_dict(),
        "faults": faults,
        "standard_answers": standards,
        "perturbation": None,
        "stealth": {"faults_total": len(faults)},
    }


@pytest.fixture(scope="session")
def paper_graph(answer_key_payload: dict[str, Any]) -> NetlistGraph:
    """The paper's healthy baseline, reconstructed from the answer key."""
    from pcb_fault_gym.grader import graph_from_canonical

    return graph_from_canonical(answer_key_payload["healthy_netlist"])


@pytest.fixture()
def faulted(paper_graph: NetlistGraph, answer_key_payload: dict[str, Any]) -> NetlistGraph:
    """A real faulted paper: all recorded fault ops replayed onto the healthy baseline."""
    from pcb_fault_gym import exam_builder as eb
    from pcb_fault_gym.faults import op_from_dict

    ops = [
        op_from_dict(op) for fault in answer_key_payload["faults"] for op in fault["ops"]
    ]
    return eb.replay_ops(paper_graph, ops)


@pytest.fixture(scope="session")
def standard_repair_ops(answer_key_payload: dict[str, Any]) -> dict[str, list[Any]]:
    """The literal repair recipe per fault id, as declarative ops."""
    from pcb_fault_gym.faults import ReplaceComponent, SetComponentRotation, SetPinNet
    from pcb_fault_gym.grader import graph_from_canonical

    healthy = graph_from_canonical(answer_key_payload["healthy_netlist"])
    ops: dict[str, list[Any]] = {}
    for standard in answer_key_payload["standard_answers"]:
        fault_id = standard["fault_id"]
        if standard.get("value_tolerance"):
            designator = next(iter(standard["value_tolerance"]))
            nominal = standard["expected_values"][designator]
            ops[fault_id] = [
                ReplaceComponent(
                    designator=designator,
                    device_name=healthy.components[designator.upper()].name,
                    expected_value=nominal,
                )
            ]
        elif standard.get("expected_rotations"):
            designator = next(iter(standard["expected_rotations"]))
            ops[fault_id] = [
                SetComponentRotation(
                    designator=designator,
                    rotation=standard["expected_rotations"][designator],
                )
            ]
        else:
            ops[fault_id] = [
                SetPinNet(
                    designator=pin.split(".")[0],
                    pin=pin.split(".")[1],
                    net=net,
                )
                for pin, net in standard["expected_pin_nets"].items()
            ]
    return ops


@pytest.fixture()
def fixed_key(answer_key_payload: dict[str, Any]) -> dict[str, Any]:
    """A copy of the answer key that tests may mutate freely."""
    return json.loads(json.dumps(answer_key_payload))
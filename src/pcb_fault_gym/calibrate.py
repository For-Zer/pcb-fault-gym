"""Multi-model difficulty calibration via virtual examinees.

A human-authored difficulty label is a guess.  This module measures difficulty instead: it hands the
exam paper — the *netlist plus BOM*, with no answer key — to several language models and asks each one
to locate the injected faults.  A fault that most models find is easy; one that almost none find is
hard.  That gives an objective per-question difficulty:

    difficulty_index = 1 - solve_rate

The measurement is built on :class:`eda_core.eval.BenchmarkRunner`, so the cross-model bookkeeping
(case x model matrix, per-model report, token and latency accounting) comes from the shared
foundation rather than a bespoke loop here.  No API key is written anywhere: models are described by
:class:`eda_core.eval.ModelConfig`, whose ``api_key_env`` names the environment variable to read, and
the offline tests inject a mock adapter factory so the entire report chain runs with no network.

What the examinee sees
----------------------
Only what a student would see: the faulted paper's netlist, its BOM, and the instruction to name the
faults.  It is *not* given the healthy baseline, the standard answers, or the obfuscation map — giving
it any of those would measure reading comprehension instead of debugging.

Scoring is deliberately strict and answer-key-shaped: a model "solves" a fault only when its answer
names a designator that the answer key attributes to that fault.  Naming a plausible-sounding part
that has nothing to do with the defect scores zero, which is what makes the solve rate meaningful.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from eda_core.eval import BenchmarkCase, BenchmarkRunner, ModelConfig

__all__ = [
    "CalibrationCase",
    "ExamineeAnswer",
    "FaultDifficulty",
    "CalibrationReport",
    "build_calibration_cases",
    "answer_schema",
    "score_examinee_answer",
    "calibrate",
    "write_calibration_report",
    "render_markdown_table",
    "DESIGNATOR_RE",
]

#: Designator-shaped token, used to read the examinee's answer.
DESIGNATOR_RE = re.compile(r"\b([A-Z]{1,4}\d{1,3})\b")

#: The JSON schema the examinee must answer with, so its reply is machine-checkable.
ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "suspects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "designator": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["designator"],
                "additionalProperties": False,
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["suspects"],
    "additionalProperties": False,
}

_SYSTEM_PROMPT = (
    "You are a hardware debugger. You are given a circuit netlist (components with their pins and "
    "which net each pin is on) and a BOM. Faults have been injected: wrong component values, "
    "reversed or cross-wired pins, silently broken or shorted nets. "
    "Identify the components you believe are faulty. "
    "Reply only with the schema-constrained JSON: a 'suspects' list naming each suspect designator "
    "and a one-sentence reason."
)


@dataclass
class CalibrationCase:
    """One exam paper handed to the virtual examinees."""

    case_id: str
    paper_name: str
    fault_ids: tuple[str, ...]
    netlist: dict[str, Any]
    bom: list[dict[str, Any]]
    #: Designators the answer key attributes to each fault — the only correct answers.
    fault_designators: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def to_benchmark_case(self) -> BenchmarkCase:
        """Render as an :class:`eda_core.eval.BenchmarkCase` (one per paper, scored per model)."""
        payload = {
            "components": self.netlist.get("components", {}),
            "nets": {
                net: sorted(str(pin) for pin in pins)
                for net, pins in (self.netlist.get("nets") or {}).items()
            },
            "bom": self.bom,
        }
        return BenchmarkCase(
            id=self.case_id,
            system=_SYSTEM_PROMPT,
            user="Exam paper (netlist + BOM):\n" + json.dumps(payload, ensure_ascii=False),
            response_schema=ANSWER_SCHEMA,
            expected={
                "fault_ids": list(self.fault_ids),
                "designators": {k: list(v) for k, v in self.fault_designators.items()},
            },
            metadata={
                "paper_name": self.paper_name,
                "faults": len(self.fault_ids),
            },
            weight=float(len(self.fault_ids)),
        )


@dataclass
class ExamineeAnswer:
    """What one model answered for one paper."""

    case_id: str
    provider: str
    model: str
    suspects: list[str] = field(default_factory=list)
    passed: bool = False
    score: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "provider": self.provider,
            "model": self.model,
            "suspects": list(self.suspects),
            "passed": self.passed,
            "score": round(self.score, 6),
            "error": self.error,
        }


@dataclass
class FaultDifficulty:
    """The measured difficulty of one fault, across every examinee model."""

    fault_id: str
    papers: int = 0
    solved: int = 0
    solve_rate: float = 0.0
    difficulty_index: float = 1.0
    solved_by: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_id": self.fault_id,
            "papers": self.papers,
            "solved": self.solved,
            "solve_rate": round(self.solve_rate, 6),
            "difficulty_index": round(self.difficulty_index, 6),
            "solved_by": list(self.solved_by),
        }


@dataclass
class CalibrationReport:
    """The whole calibration run: per-model solves, per-fault difficulty, and the assumption log."""

    models: list[dict[str, Any]] = field(default_factory=list)
    answers: list[ExamineeAnswer] = field(default_factory=list)
    faults: list[FaultDifficulty] = field(default_factory=list)
    cases: int = 0
    #: Which diagnostics were derived and what had to be assumed to derive them.
    method: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "models": list(self.models),
            "answers": [item.to_dict() for item in self.answers],
            "faults": [item.to_dict() for item in self.faults],
            "cases": self.cases,
            "method": dict(self.method),
            "warnings": list(self.warnings),
        }


def answer_schema() -> dict[str, Any]:
    """The response schema handed to every examinee (exposed for tests and documentation)."""
    return json.loads(json.dumps(ANSWER_SCHEMA))


def _suspects_of(payload: Any) -> list[str]:
    """Read candidate designators out of a model answer, tolerating shape drift."""
    if isinstance(payload, str):
        return sorted(set(DESIGNATOR_RE.findall(payload)))
    if not isinstance(payload, Mapping):
        return []
    raw = payload.get("suspects")
    found: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping):
                value = item.get("designator")
                if isinstance(value, str) and value.strip():
                    found.append(value.strip().upper())
            elif isinstance(item, str):
                found.append(item.strip().upper())
    return sorted(set(found))


def score_examinee_answer(
    case: CalibrationCase, payload: Any
) -> tuple[dict[str, Any], list[str]]:
    """Score one answer: which faults did it locate, and which designators did it miss?

    A fault counts as found only when the answer names a designator the answer key attributes to
    *that* fault.  A suspect naming an unrelated part is not partial credit — it is a wrong
    diagnosis, which is exactly the behaviour the calibration is trying to measure.
    """
    suspects = _suspects_of(payload)
    found: dict[str, bool] = {}
    missed: list[str] = []
    for fault_id, designators in case.fault_designators.items():
        hit = any(designator.upper() in suspects for designator in designators)
        found[fault_id] = hit
        if not hit:
            missed.append(fault_id)
    score = (sum(1 for value in found.values() if value) / len(found)) if found else 0.0
    return {"found": found, "score": score}, missed


def build_calibration_cases(
    papers: Sequence[Mapping[str, Any]],
    *,
    bom: Sequence[Mapping[str, Any]] = (),
) -> list[CalibrationCase]:
    """Build one :class:`CalibrationCase` per answer key.

    ``papers`` are answer-key mappings (as written by the exam builder).  The paper's *faulted* view is
    used: the healthy baseline with the recorded fault ops replayed, so the examinee sees the circuit a
    student would receive, not the answer.
    """
    from .exam_builder import replay_ops
    from .faults import op_from_dict
    from .grader import graph_from_canonical

    cases: list[CalibrationCase] = []
    for index, key in enumerate(papers):
        healthy = graph_from_canonical(key["healthy_netlist"])
        ops = [op_from_dict(op) for fault in key.get("faults") or [] for op in fault.get("ops") or []]
        paper = replay_ops(healthy, ops) if ops else healthy
        fault_designators: dict[str, tuple[str, ...]] = {}
        for fault in key.get("faults") or []:
            designators: list[str] = []
            for op in fault.get("ops") or []:
                name = op.get("designator") or op.get("source")
                if isinstance(name, str) and name:
                    designators.append(name.upper())
            fault_designators[str(fault.get("fault_id"))] = tuple(sorted(set(designators)))
        cases.append(
            CalibrationCase(
                case_id=str(key.get("paper_name") or f"paper-{index}"),
                paper_name=str(key.get("paper_name") or f"paper-{index}"),
                fault_ids=tuple(fault_designators),
                netlist=paper.to_dict(),
                bom=[dict(item) for item in bom],
                fault_designators=fault_designators,
            )
        )
    return cases


def _adapter_from_response_payload(payload: Any) -> Any:
    """An adapter factory returning the same canned payload for every call (tests, dry runs)."""
    import json as _json
    from types import SimpleNamespace

    def factory(config: ModelConfig) -> Any:  # noqa: ANN401 - shaped like an LlmAdapter
        del config
        body = payload if isinstance(payload, Mapping) else {"suspects": []}
        return SimpleNamespace(
            complete=lambda system, user, response_schema=None: SimpleNamespace(
                parsed=dict(body), text=_json.dumps(body), provider="mock", model="mock"
            )
        )

    return factory


def calibrate(
    cases: Sequence[CalibrationCase],
    configs: Sequence[ModelConfig],
    *,
    adapter_factory: Callable[[ModelConfig], Any] | None = None,
    suite: str = "pcb-fault-gym-calibration",
) -> CalibrationReport:
    """Ask every model to solve every paper, then derive each fault's difficulty.

    ``adapter_factory`` is the seam for offline runs and for a caller that wants a different client;
    when it is ``None`` the shared foundation's default adapter is used, which reads the API key from
    the environment variable named by each :class:`ModelConfig`.
    """
    if not cases:
        raise ValueError("calibration needs at least one paper")
    if not configs:
        raise ValueError("calibration needs at least one model configuration")

    runner = BenchmarkRunner(
        suite=suite,
        adapter_factory=adapter_factory,
        default_scorer=_score_case,
        metadata={"purpose": "measure per-fault difficulty from model solve rates"},
    )
    bench_cases = [case.to_benchmark_case() for case in cases]
    report = runner.run(bench_cases, configs)

    by_case = {case.case_id: case for case in cases}
    answers: list[ExamineeAnswer] = []
    for model_report in report.models:
        for result in model_report.results:
            case = by_case.get(result.case_id)
            if case is None:  # pragma: no cover - the runner only sees our cases
                continue
            payload = result.text
            if isinstance(result.detail, Mapping) and "found" in result.detail:
                suspects = _suspects_of(payload)
            else:
                suspects = _suspects_of(payload)
            answers.append(
                ExamineeAnswer(
                    case_id=result.case_id,
                    provider=result.provider,
                    model=result.model,
                    suspects=suspects,
                    passed=bool(result.passed),
                    score=float(result.score or 0.0),
                    error=result.error,
                )
            )

    calib = CalibrationReport(cases=len(cases))
    calib.answers = answers
    for model_report in report.models:
        config = model_report.config
        solved = sum(1 for result in model_report.results if result.passed)
        calib.models.append(
            {
                "provider": config.provider,
                "model": config.model,
                "cases": len(model_report.results),
                "solved": solved,
                "solve_rate": round(solved / max(len(model_report.results), 1), 6),
                "elapsed_s": round(model_report.elapsed_s, 3),
                "errors": sum(1 for result in model_report.results if result.error),
            }
        )

    # Per-fault difficulty: how often was this fault located, over all paper x model observations.
    per_fault: dict[str, FaultDifficulty] = {}
    for case in cases:
        for fault_id in case.fault_ids:
            per_fault.setdefault(fault_id, FaultDifficulty(fault_id=fault_id))
    for answer in answers:
        case = by_case[answer.case_id]
        for fault_id, designators in case.fault_designators.items():
            record = per_fault[fault_id]
            record.papers += 1
            if any(designator.upper() in answer.suspects for designator in designators):
                record.solved += 1
                label = f"{answer.provider}/{answer.model}"
                if label not in record.solved_by:
                    record.solved_by.append(label)
    for record in per_fault.values():
        record.solve_rate = record.solved / max(record.papers, 1)
        record.difficulty_index = 1.0 - record.solve_rate
    calib.faults = sorted(per_fault.values(), key=lambda item: item.fault_id)

    calib.method = {
        "definition": "difficulty_index = 1 - solve_rate",
        "solve_rule": (
            "a fault is solved only when the answer names a designator the answer key attributes to "
            "that fault; naming an unrelated part scores zero"
        ),
        "examinee_view": "faulted netlist + BOM; the healthy baseline and answer key are withheld",
        "scoring": "eda_core.eval.BenchmarkRunner with a per-case scorer",
    }
    if any(answer.error for answer in answers):
        calib.warnings.append(
            f"{sum(1 for a in answers if a.error)} model call(s) failed; their faults count as unsolved"
        )
    return calib


def _score_case(case: BenchmarkCase, response: Any) -> Any:
    """Adapt the gym's scoring rule to the benchmark runner's scorer signature."""
    from eda_core.eval import ScoreResult

    payload = getattr(response, "parsed", None)
    if payload is None:
        payload = getattr(response, "text", "")
    designators = (case.expected or {}).get("designators") or {}
    suspects = _suspects_of(payload)
    found = {
        fault_id: any(name.upper() in suspects for name in names)
        for fault_id, names in designators.items()
    }
    score = (sum(1 for value in found.values() if value) / len(found)) if found else 0.0
    passed = bool(found) and all(found.values())
    return ScoreResult(
        passed=passed,
        score=score,
        metrics={"faults": len(found), "located": sum(1 for v in found.values() if v)},
        detail={"found": found},
    )


def render_markdown_table(report: CalibrationReport) -> str:
    """A human-readable comparison table for the report."""
    lines = [
        "# Fault difficulty calibration",
        "",
        "`difficulty_index = 1 - solve_rate`, measured by asking each examinee model to locate the",
        "injected faults from the paper's netlist and BOM only.",
        "",
        "## Models",
        "",
        "| provider | model | papers | solved | solve rate | errors | elapsed (s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in report.models:
        lines.append(
            f"| {model['provider']} | {model['model']} | {model['cases']} | {model['solved']} | "
            f"{model['solve_rate']:.1%} | {model['errors']} | {model['elapsed_s']:.1f} |"
        )
    lines += [
        "",
        "## Per-fault difficulty",
        "",
        "| fault | observations | solved | solve rate | difficulty index | solved by |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for fault in report.faults:
        solved_by = ", ".join(fault.solved_by) if fault.solved_by else "—"
        lines.append(
            f"| {fault.fault_id} | {fault.papers} | {fault.solved} | {fault.solve_rate:.1%} | "
            f"**{fault.difficulty_index:.2f}** | {solved_by} |"
        )
    if report.warnings:
        lines += ["", "## Warnings", ""]
        lines += [f"- {warning}" for warning in report.warnings]
    return "\n".join(lines) + "\n"


def write_calibration_report(
    report: CalibrationReport, out_dir: str | Path
) -> tuple[Path, Path]:
    """Write ``calibration.json`` and ``calibration.md``; returns both paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "calibration.json"
    md_path = out / "calibration.md"
    json_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path.write_text(render_markdown_table(report), encoding="utf-8")
    return json_path, md_path
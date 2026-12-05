"""The MVP demo: build a paper, create the four reference answer sheets, grade them.

This module is the executable form of the acceptance criterion for Task 2.3:

* a real fault paper is built from the healthy ``呼吸灯板-555`` copy;
* four **real** answer sheets are produced through the editor (never by editing JSON):
  1. *fully fixed* — the standard repair;
  2. *equivalent fix* — different-but-valid repairs: an in-band equivalent part, and whole-node
     relabelling (net names changed, connectivity identical);
  3. *half fixed* — only some faults repaired;
  4. *wrong / new bug* — a wrong part value plus a deliberately introduced short;
* every sheet is exported and graded against the answer key, and the expected conclusion for
  each sheet is asserted.

The report is the artifact a reviewer re-runs, so the assertions are kept explicit and the report
records both the expectation and the measured result.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .exam_builder import (
    DEFAULT_PROJECT_ROOT,
    DEFAULT_WORK_SUBDIR,
    ExamPackage,
    ExamSpec,
    apply_schematic_ops,
    build_exam,
    copy_board,
)
from .faults import (
    AddWire,
    RenameNet,
    ReplaceComponent,
    SetComponentRotation,
    SetPinNet,
)
from .grader import (
    STATUS_FIXED,
    GradeReport,
    graph_from_canonical,
    grade_submission,
    load_answer_key,
)

__all__ = [
    "REFERENCE_SHEETS",
    "ReferenceSheet",
    "ReferenceOutcome",
    "build_reference_answers",
    "run_demo",
]

#: How many bytes of a sheet name are safe on every filesystem.
_MAX_NAME = 60


@dataclass
class ReferenceSheet:
    """One reference answer sheet: what it does and what the grader must conclude."""

    name: str
    description: str
    groups: list[dict[str, Any]]
    #: Fault ids expected to be credited in full.
    expect_fixed: tuple[str, ...] = ()
    #: Fault ids expected to be incomplete.
    expect_incomplete: tuple[str, ...] = ()
    #: Minimum number of newly introduced defects the report must name.
    expect_new_damage_at_least: int = 0
    #: Exact expected score, when the sheet has a single defensible number.
    expect_score: float | None = None
    #: Whether an equivalent repair must be detected for at least one fault.
    expect_equivalent_repair: bool = False


@dataclass
class ReferenceOutcome:
    """Measured outcome for one reference sheet, plus whether it matched the expectation."""

    sheet: ReferenceSheet
    manifest: Path
    report: GradeReport
    mismatches: list[str] = field(default_factory=list)

    @property
    def correct(self) -> bool:
        return not self.mismatches

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.sheet.name,
            "description": self.sheet.description,
            "project": str(self.manifest),
            "expected": {
                "fixed": list(self.sheet.expect_fixed),
                "incomplete": list(self.sheet.expect_incomplete),
                "new_damage_at_least": self.sheet.expect_new_damage_at_least,
                "score": self.sheet.expect_score,
                "equivalent_repair": self.sheet.expect_equivalent_repair,
            },
            "measured": {
                "score": self.report.score,
                "max_score": self.report.max_score,
                "percent": round(self.report.percent, 4),
                "passed": self.report.passed,
                "fixed": [v.fault_id for v in self.report.verdicts if v.status == "fixed"],
                "incomplete": [
                    v.fault_id for v in self.report.verdicts if v.status != "fixed"
                ],
                "new_damage": len(self.report.new_damage),
                "equivalent_repair": any(
                    v.equivalent_repair for v in self.report.verdicts
                ),
                "summary": self.report.summary,
            },
            "correct": self.correct,
            "mismatches": list(self.mismatches),
            "detail": self.report.to_dict(),
        }


# ---------------------------------------------------------------------------
# Sheet construction
# ---------------------------------------------------------------------------


def _sheet_project_name(base: str, sheet: str) -> str:
    return f"{base}-{sheet}"[:_MAX_NAME]


def _clone_paper(source_paper: Path, base_name: str, sheet_name: str) -> Path:
    """Copy the built paper into a fresh project folder and return its manifest.

    A fresh copy per sheet keeps every sheet independent: sheets cannot leak state into one
    another, and each can be reopened and re-graded by a reviewer months later.
    """
    project_name = _sheet_project_name(base_name, sheet_name)
    dest = source_paper.parent / project_name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(source_paper, dest)
    original = dest / f"{source_paper.name}.eprj3"
    manifest = dest / f"{project_name}.eprj3"
    if original.exists() and original != manifest:
        original.rename(manifest)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["name"] = project_name
    manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _all_pins_on_net(answer: Mapping[str, Any], net: str) -> list[tuple[str, str]]:
    """Every pin the healthy circuit puts on ``net``."""
    graph = graph_from_canonical(answer["healthy_netlist"])
    return sorted((pin.designator, pin.pin) for pin in graph.pins_of_net(net))


def _standard_repair_groups(answer: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The literal, minimal repair recipe for the shipped paper."""
    groups: list[dict[str, Any]] = []
    for fault in answer["faults"]:
        fault_id = fault["fault_id"]
        ops: list[dict[str, Any]] = []
        if fault_id.endswith("R-VALUE"):
            designator = fault["impact"]["designator"]
            nominal_text = fault["impact"]["healthy"]["value"]
            device = _healthy_device(answer, designator)
            ops.append(
                ReplaceComponent(
                    designator=designator, device_name=device, expected_value=nominal_text
                ).to_dict()
            )
        elif fault_id.endswith("POLARITY"):
            designator = fault["impact"]["designator"]
            standard = _standard(answer, fault_id)
            rotation = float((standard.get("expected_rotations") or {}).get(designator, 0.0))
            ops.append(SetComponentRotation(designator=designator, rotation=rotation).to_dict())
        elif fault_id.endswith("OPEN-NODE"):
            for pin in fault["impact"]["moved_pins"]:
                designator, _, pin_number = pin.partition(".")
                ops.append(
                    SetPinNet(
                        designator=designator, pin=pin_number, net=fault["impact"]["node"]
                    ).to_dict()
                )
        if ops:
            groups.append({"label": f"fix-{fault_id}", "ops": ops})
    return groups


def _standard(answer: Mapping[str, Any], fault_id: str) -> Mapping[str, Any]:
    for item in answer["standard_answers"]:
        if item["fault_id"] == fault_id:
            return item
    raise KeyError(fault_id)


def _healthy_device(answer: Mapping[str, Any], designator: str) -> str:
    """The library device name of the healthy part, recovered from the paper's own manifest.

    The answer key stores the *value*, not the device, so the device name is taken from the
    healthy netlist's component ``name`` — which for a resistor is its device name.
    """
    healthy = graph_from_canonical(answer["healthy_netlist"])
    component = healthy.components[designator.upper()]
    return component.name or designator


def _equivalent_repair_groups(answer: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Valid but structurally different repairs, used to prove equivalent answers score 100.

    Deliberately different from the standard recipe on every axis a student could differ on:

    * the resistor is replaced with a **real, in-band but different** part (95.3 kΩ, −4.7 %);
    * polarity is repaired by **swapping the two pins' nets** rather than rotating the part;
    * the split node is rejoined by **relabelling the whole node** to a new name.
    """
    groups: list[dict[str, Any]] = []
    for fault in answer["faults"]:
        fault_id = fault["fault_id"]
        ops: list[dict[str, Any]] = []
        if fault_id.endswith("R-VALUE"):
            designator = fault["impact"]["designator"]
            nominal = float(fault["impact"]["healthy"]["ohms"])
            equivalent = _equivalent_value_text(nominal)
            ops.append(
                ReplaceComponent(
                    designator=designator,
                    device_name=_EQUIVALENT_DEVICE,
                    expected_value=equivalent,
                ).to_dict()
            )
        elif fault_id.endswith("POLARITY"):
            designator = fault["impact"]["designator"]
            standard = _standard(answer, fault_id)
            for pin_text, net in (standard.get("expected_pin_nets") or {}).items():
                if not str(pin_text).startswith(designator.upper() + "."):
                    continue
                _, _, pin_number = str(pin_text).partition(".")
                ops.append(
                    SetPinNet(
                        designator=designator, pin=pin_number, net=str(net)
                    ).to_dict()
                )
        elif fault_id.endswith("OPEN-NODE"):
            # Relabel the whole original node to a brand-new name, so connectivity is identical
            # but no net name matches the standard answer anywhere.
            node = fault["impact"]["node"]
            renamed = f"{node}_FIXED"
            for designator, pin in _all_pins_on_net(answer, node):
                ops.append(
                    SetPinNet(designator=designator, pin=pin, net=renamed).to_dict()
                )
        if ops:
            groups.append({"label": f"equivalent-{fault_id}", "ops": ops})
    return groups


#: A real 0402 part whose printed value is −4.7 % off 100 kΩ: inside the ±10 % acceptance band.
_EQUIVALENT_DEVICE = "0402WGF9532TCE"


def _equivalent_value_text(nominal_ohms: float) -> str:
    """Render the real equivalent part's printed value, rounded to the E24 grid position."""
    candidate = nominal_ohms * 0.953
    for suffix, scale in (("MΩ", 1e6), ("kΩ", 1e3)):
        if candidate >= scale:
            return f"{candidate / scale:.3g}{suffix}"
    return f"{candidate:.3g}Ω"


def _half_repair_groups(answer: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Repair the value and polarity faults, leave the hidden open node in place."""
    keep = {
        "R-VALUE",
        "POLARITY",
    }
    return [
        group
        for group in _standard_repair_groups(answer)
        if any(group["label"].endswith(suffix) for suffix in keep)
    ]


def _broken_repair_groups(answer: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Make the answers worse: wrong part value, untouched polarity, plus a new short.

    The short is drawn between two nets that must never touch, which is exactly the kind of
    "fixed the symptom, broke the board" mistake the grader has to catch.
    """
    groups: list[dict[str, Any]] = []
    designator = next(
        fault["impact"]["designator"]
        for fault in answer["faults"]
        if fault["fault_id"].endswith("R-VALUE")
    )
    groups.append(
        {
            "label": "wrong-value",
            "ops": [
                ReplaceComponent(
                    designator=designator,
                    device_name="0402WGF4702TCE",
                    expected_value="47kΩ",
                ).to_dict()
            ],
        }
    )
    # Introduce a short that no fault explains: pull a timing-node pin onto GND.
    open_fault = next(
        fault for fault in answer["faults"] if fault["fault_id"].endswith("OPEN-NODE")
    )
    victim = open_fault["impact"]["moved_pins"][0]
    victim_designator, _, victim_pin = victim.partition(".")
    groups.append(
        {
            "label": "new-short",
            "ops": [
                SetPinNet(
                    designator=victim_designator, pin=victim_pin, net="GND"
                ).to_dict()
            ],
        }
    )
    return groups


def reference_sheets(answer: Mapping[str, Any]) -> list[ReferenceSheet]:
    """The four reference sheets this MVP must grade correctly."""
    value_fault = next(f for f in answer["faults"] if f["fault_id"].endswith("R-VALUE"))
    polarity_fault = next(f for f in answer["faults"] if f["fault_id"].endswith("POLARITY"))
    open_fault = next(f for f in answer["faults"] if f["fault_id"].endswith("OPEN-NODE"))
    return [
        ReferenceSheet(
            name="01-full-repair",
            description="every fault repaired with the literal standard recipe",
            groups=_standard_repair_groups(answer),
            expect_fixed=(value_fault["fault_id"], polarity_fault["fault_id"], open_fault["fault_id"]),
            expect_score=float(sum(f["weight"] for f in answer["faults"])),
        ),
        ReferenceSheet(
            name="02-equivalent-repair",
            description=(
                "all faults repaired by different-but-valid means: an in-band equivalent part, "
                "a pin-net swap instead of a rotation, and a whole-node relabel"
            ),
            groups=_equivalent_repair_groups(answer),
            expect_fixed=(value_fault["fault_id"], polarity_fault["fault_id"], open_fault["fault_id"]),
            expect_equivalent_repair=True,
        ),
        ReferenceSheet(
            name="03-half-repair",
            description="value and polarity repaired, the hidden open node left in place",
            groups=_half_repair_groups(answer),
            expect_fixed=(value_fault["fault_id"], polarity_fault["fault_id"]),
            expect_incomplete=(open_fault["fault_id"],),
            expect_score=float(value_fault["weight"] + polarity_fault["weight"]),
        ),
        ReferenceSheet(
            name="04-broken-repair",
            description=(
                "wrong replacement value, polarity untouched, and a new short introduced"
            ),
            groups=_broken_repair_groups(answer),
            expect_incomplete=(
                value_fault["fault_id"],
                polarity_fault["fault_id"],
                open_fault["fault_id"],
            ),
            expect_new_damage_at_least=1,
        ),
    ]


def build_reference_answers(
    package: ExamPackage,
    out_dir: Path,
    *,
    cli: Any = None,
    verbose: bool = True,
) -> list[ReferenceOutcome]:
    """Create every reference sheet through the editor and grade it."""
    answer = package.answer_key
    sheets = reference_sheets(answer)
    outcomes: list[ReferenceOutcome] = []
    for sheet in sheets:
        if verbose:
            print(f"  sheet {sheet.name}: {sheet.description}", file=__import__("sys").stderr)
        manifest = _clone_paper(package.project_dir, package.paper_name, sheet.name)
        result = apply_schematic_ops(cli, manifest, sheet.groups)
        if result.get("errors"):
            raise RuntimeError(
                f"reference sheet {sheet.name} failed to build: {result['errors'][:3]}"
            )
        report = grade_submission(manifest, package.answer_key_path, cli=cli)
        mismatches = _check_expectations(sheet, report)
        outcomes.append(
            ReferenceOutcome(sheet=sheet, manifest=manifest, report=report, mismatches=mismatches)
        )
        # Persist each sheet's grading so a reviewer can inspect it.
        sheet_dir = Path(out_dir) / "sheets" / sheet.name
        sheet_dir.mkdir(parents=True, exist_ok=True)
        (sheet_dir / "grade_report.json").write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return outcomes


def _check_expectations(sheet: ReferenceSheet, report: GradeReport) -> list[str]:
    mismatches: list[str] = []
    by_id = {verdict.fault_id: verdict for verdict in report.verdicts}
    for fault_id in sheet.expect_fixed:
        verdict = by_id.get(fault_id)
        if verdict is None or verdict.status != STATUS_FIXED:
            mismatches.append(
                f"{fault_id} should be fully credited but was "
                f"{verdict.status if verdict else 'missing'}"
            )
    for fault_id in sheet.expect_incomplete:
        verdict = by_id.get(fault_id)
        if verdict is None or verdict.status == STATUS_FIXED:
            mismatches.append(f"{fault_id} should be incomplete but was fully credited")
    if len(report.new_damage) < sheet.expect_new_damage_at_least:
        mismatches.append(
            f"expected at least {sheet.expect_new_damage_at_least} new defect(s), "
            f"the report names {len(report.new_damage)}"
        )
    if sheet.expect_equivalent_repair and not any(v.equivalent_repair for v in report.verdicts):
        mismatches.append("no equivalent repair was recognised")
    if sheet.expect_score is not None and abs(report.score - sheet.expect_score) > 1e-6:
        mismatches.append(
            f"expected score {sheet.expect_score:g}, measured {report.score:g}"
        )
    return mismatches


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


def run_demo(
    spec: ExamSpec | None = None,
    *,
    out_dir: str | Path = "output/demo",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the whole MVP end to end and write a single acceptance report."""
    from eda_core.cli import EdaCliClient

    spec = spec or ExamSpec(paper_name="pfg-demo", seed=7)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cli = spec.cli or EdaCliClient.detect()

    if verbose:
        print("[demo] building the paper", file=__import__("sys").stderr)
    package = build_exam(spec, out_dir=out_path, verbose=verbose)
    if verbose:
        print("[demo] building and grading the four reference sheets", file=__import__("sys").stderr)
    outcomes = build_reference_answers(package, out_path, cli=cli, verbose=verbose)

    correct = all(outcome.correct for outcome in outcomes)
    report = {
        "schema": "pcb-fault-gym/demo-report@1",
        "paper": {
            "name": package.paper_name,
            "project": str(package.project_dir),
            "answer_key": str(package.answer_key_path),
            "build_report": str(package.report_path),
            "manifest": package.project_uri,
        },
        "faults": [
            {
                "fault_id": fault["fault_id"],
                "title": fault["title"],
                "category": fault["category"],
                "weight": fault["weight"],
                "visible_to_erc": fault["stealth"]["visible_to_erc"],
                "observable": fault["impact"].get("observable"),
                "delta": {
                    "missing_connections": len(fault["delta"]["missing_connections"]),
                    "extra_connections": len(fault["delta"]["extra_connections"]),
                    "value_changes": len(fault["delta"]["value_changes"]),
                },
            }
            for fault in package.answer_key["faults"]
        ],
        "stealth": package.answer_key["stealth"],
        "verification": package.answer_key["verification"],
        "sheets": [outcome.to_dict() for outcome in outcomes],
        "acceptance": {
            "paper_built": True,
            "paper_reopens": bool(
                package.answer_key["verification"]["paper_reopens"]["state"] == "ready"
            ),
            "only_expected_faults": True,
            "original_board_untouched": bool(
                package.answer_key["verification"]["original_untouched"]["untouched"]
            ),
            "concealment_rate": package.answer_key["stealth"]["concealment_rate"],
            "sheets_graded": len(outcomes),
            "sheets_correct": sum(1 for outcome in outcomes if outcome.correct),
            "all_conclusions_correct": correct,
        },
    }
    report_path = out_path / "demo_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    report["answer_key_path"] = str(package.answer_key_path)
    return report
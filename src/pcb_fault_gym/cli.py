"""Command-line entry points: ``inject``, ``grade`` and ``demo``.

    python -m pcb_fault_gym inject --paper my-paper --seed 7
    python -m pcb_fault_gym grade --answer-key output/my-paper/answer_key.json --submission <path>
    python -m pcb_fault_gym demo --out output/demo

``inject`` builds a fault paper from the healthy base board and writes its answer key.
``grade`` scores one submission against an answer key.
``demo`` runs the whole MVP in one go: build a paper, construct the four reference answer
sheets through the real editor, grade them, and write a machine-readable report.  The demo is
the acceptance artifact for this milestone, so it exits non-zero unless every conclusion in
that report is exactly right.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


from .exam_builder import (
    DEFAULT_BASE_BOARD,
    DEFAULT_PROJECT_ROOT,
    DEFAULT_WORK_SUBDIR,
    ExamSpec,
    build_exam,
)
from .faults import (
    PLAYBOOK,
    FAULT_REGISTRY,
    list_faults,
)
from .grader import (
    grade_submission,
)
from .demo import run_demo

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser (shared by tests and ``main``)."""
    parser = argparse.ArgumentParser(
        prog="python -m pcb_fault_gym",
        description=(
            "Hardware troubleshooting gym: inject stealth faults into a JLCEDA Pro .eprj3 "
            "project and grade multi-solution repairs."
        ),
    )
    parser.add_argument("--version", action="store_true", help="print the gym version and exit")
    sub = parser.add_subparsers(dest="command")

    faults_cmd = sub.add_parser("faults", help="list the registered fault library")
    faults_cmd.add_argument("--json", action="store_true", help="print JSON instead of a table")

    inject = sub.add_parser("inject", help="build one fault paper and its answer key")
    inject.add_argument("--board", default=DEFAULT_BASE_BOARD, help="healthy base .eprj3 project")
    inject.add_argument("--paper", required=True, help="paper name (also the project folder name)")
    inject.add_argument(
        "--faults",
        default=",".join(PLAYBOOK),
        help=f"comma-separated fault ids (default: {','.join(PLAYBOOK)})",
    )
    inject.add_argument("--seed", type=int, default=None, help="anti-copy variant seed")
    inject.add_argument(
        "--student-id",
        default=None,
        help="student identifier; makes the paper a reproducible per-student variant",
    )
    inject.add_argument(
        "--obfuscate",
        action="store_true",
        help=(
            "remap designators and non-rail net names for this student, so diffing the paper "
            "against the upstream project cannot locate the faults (requires --student-id)"
        ),
    )
    inject.add_argument(
        "--faults-from-student",
        action="store_true",
        help=(
            "ignore --faults and pick a difficulty-matched fault mix from the student id, so "
            "students get different papers of comparable difficulty"
        ),
    )
    inject.add_argument(
        "--fault-count",
        type=int,
        default=3,
        help="how many faults a student-sampled paper contains (default: 3)",
    )
    inject.add_argument(
        "--out", default=None, help="directory for answer_key.json + build_report.json"
    )
    inject.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    inject.add_argument("--work-subdir", default=DEFAULT_WORK_SUBDIR)
    inject.add_argument(
        "--allow-erc-visible",
        action="store_true",
        help="accept faults that the editor's checks can see (off by default)",
    )
    inject.add_argument(
        "--strip-pcb",
        action="store_true",
        help="strip PCB/panel files from the exam copy so students cannot diff SCH against original PCB",
    )
    inject.add_argument("-q", "--quiet", action="store_true")

    grade = sub.add_parser("grade", help="grade one submitted paper")
    grade.add_argument("--answer-key", required=True, help="answer_key.json produced by inject")
    grade.add_argument(
        "--submission",
        required=True,
        help="submitted .eprj3 project/folder, or an exported .json netlist",
    )
    grade.add_argument("--json", action="store_true", help="print the full report as JSON")
    grade.add_argument("--out", default=None, help="also write the report to this path")

    demo = sub.add_parser("demo", help="run the whole MVP demo and write its report")
    demo.add_argument("--board", default=DEFAULT_BASE_BOARD)
    demo.add_argument("--paper", default="pfg-demo")
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--out", default="output/demo")
    demo.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    demo.add_argument("--work-subdir", default=DEFAULT_WORK_SUBDIR)
    demo.add_argument("-q", "--quiet", action="store_true")

    coach_cmd = sub.add_parser("coach", help="write the three-level progressive hints for the library")
    coach_cmd.add_argument(
        "--answer-key",
        default=None,
        help="answer key to ground the hints in (optional; without it the hints use the base board)",
    )
    coach_cmd.add_argument("--board", default=DEFAULT_BASE_BOARD)
    coach_cmd.add_argument("--out", default="output/coach")
    coach_cmd.add_argument(
        "--json", action="store_true", help="print the hint report as JSON instead of a table"
    )

    calibrate_cmd = sub.add_parser(
        "calibrate", help="measure per-fault difficulty with virtual examinee models"
    )
    calibrate_cmd.add_argument(
        "--answer-key",
        action="append",
        required=True,
        help="answer key of a paper to calibrate (repeat for several papers)",
    )
    calibrate_cmd.add_argument(
        "--models",
        default=None,
        help=(
            "JSON model configs, or a path to one; omit to read the standard configuration from the "
            "environment. No API key is ever written here — ModelConfig names the env var to read"
        ),
    )
    calibrate_cmd.add_argument("--out", default="output/calibration")
    calibrate_cmd.add_argument(
        "--json", action="store_true", help="print the calibration report as JSON"
    )
    return parser


def _print_fault_table(rows: Sequence[dict[str, Any]]) -> None:
    print(f"{'fault id':<16} {'category':<14} {'weight':>6}  title")
    for row in rows:
        print(
            f"{row['fault_id']:<16} {row['category']:<14} {row['weight']:>6.1f}  {row['title']}"
        )
    print(f"\n{len(rows)} fault(s) registered; defaults: {', '.join(PLAYBOOK)}")


def _cmd_inject(args: argparse.Namespace) -> int:
    fault_ids = [item.strip() for item in args.faults.split(",") if item.strip()]
    unknown = [fault for fault in fault_ids if fault not in FAULT_REGISTRY]
    if unknown:
        print(f"unknown fault id(s): {', '.join(unknown)}", file=sys.stderr)
        print(f"registered: {', '.join(sorted(FAULT_REGISTRY))}", file=sys.stderr)
        return 2

    student_id = getattr(args, "student_id", None)
    obfuscate = bool(getattr(args, "obfuscate", False))
    if obfuscate and not student_id:
        print("--obfuscate requires --student-id (the variant must be reproducible)", file=sys.stderr)
        return 2

    # A per-student variant picks its own fault mix when the caller did not spell one out, so two
    # students who pass the same flags still get different papers at a comparable difficulty.
    if student_id and getattr(args, "faults_from_student", False):
        from .obfuscate import sample_equivalent_faults

        count = int(getattr(args, "fault_count", 3) or 3)
        fault_ids = sample_equivalent_faults(
            student_id=student_id,
            seed=args.seed if args.seed is not None else 0,
            count=count,
        )

    spec = ExamSpec(
        base_board=args.board,
        paper_name=args.paper,
        fault_ids=fault_ids,
        project_root=args.project_root,
        work_subdir=args.work_subdir,
        seed=args.seed,
        student_id=student_id,
        obfuscate=obfuscate,
        require_erc_stealth=not args.allow_erc_visible,
        strip_pcb=bool(getattr(args, "strip_pcb", False)),
    )
    try:
        package = build_exam(spec, out_dir=args.out, verbose=not args.quiet)
    except Exception as exc:  # noqa: BLE001 - a CLI must report, not traceback
        print(f"inject failed: {exc}", file=sys.stderr)
        return 1
    print(f"paper project : {package.project_dir}")
    print(f"answer key    : {package.answer_key_path}")
    print(f"build report  : {package.report_path}")
    key = package.answer_key
    print(
        f"faults        : {len(key['faults'])}, total weight {key['total_weight']:g}, "
        f"concealment {100.0 * key['stealth']['concealment_rate']:.0f}%"
    )
    obfuscation = key.get("obfuscation_map")
    if obfuscation:
        print(
            f"anti-copy     : student {obfuscation['student_id']!r}, "
            f"{len(obfuscation['designator_map'])} designator + "
            f"{len(obfuscation['net_map'])} net rename(s), "
            f"neutral={obfuscation['neutral']}"
        )
    print(f"original board untouched: {key['verification']['original_untouched']['untouched']}")
    return 0


def _cmd_grade(args: argparse.Namespace) -> int:
    try:
        report = grade_submission(args.submission, args.answer_key)
    except Exception as exc:  # noqa: BLE001
        print(f"grade failed: {exc}", file=sys.stderr)
        return 1
    payload = report.to_dict()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"score   : {report.score:.1f}/{report.max_score:.0f} ({report.percent:.0f}%)")
        print(f"passed  : {report.passed}")
        print(f"summary : {report.summary}")
        for verdict in report.verdicts:
            print(f"  [{verdict.status:<16}] {verdict.fault_id:<16} {verdict.detail}")
            for item in verdict.unresolved[:4]:
                print(f"      - {item.get('message')}")
        for item in report.new_damage[:8]:
            print(f"  [new defect      ] {item.get('message')}")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if not args.json:
            # Keep stdout pure JSON in --json mode so it can be piped into jq/another tool.
            print(f"report written: {out_path}")
    return 0


def _cmd_faults(args: argparse.Namespace) -> int:
    rows = list_faults()
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        _print_fault_table(rows)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    spec = ExamSpec(
        base_board=args.board,
        paper_name=args.paper,
        fault_ids=PLAYBOOK,
        project_root=args.project_root,
        work_subdir=args.work_subdir,
        seed=args.seed,
    )
    try:
        result = run_demo(spec, out_dir=args.out, verbose=not args.quiet)
    except Exception as exc:  # noqa: BLE001
        print(f"demo failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result["acceptance"], ensure_ascii=False, indent=2))
    print(f"\nreport : {result['report_path']}")
    print(f"key    : {result['answer_key_path']}")
    return 0 if result["acceptance"]["all_conclusions_correct"] else 1


def _cmd_coach(args: argparse.Namespace) -> int:
    from .coach import build_all_hint_sets, hint_report

    impacts: dict[str, Any] = {}
    known_nets: list[str] = []
    try:
        from eda_core.cli import EdaCliClient
        from eda_core.netlist import export_netlist_from_project

        client = EdaCliClient.detect()
        try:
            board = export_netlist_from_project(client, args.board)
        finally:
            client.close_all_opened()
        known_nets = sorted(board.nets)
        for fault_id, injector in FAULT_REGISTRY.items():
            try:
                impacts[fault_id] = injector.impact(board)
            except Exception:  # noqa: BLE001 - a fault may not apply to this board
                impacts[fault_id] = {}
    except Exception as exc:  # noqa: BLE001 - hints still work from the declared text alone
        print(f"note: board netlist unavailable ({exc}); using declared fault text only", file=sys.stderr)

    sets = build_all_hint_sets(impacts=impacts, known_nets=known_nets)
    report = hint_report(sets)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "hints.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for hint_set in sets:
            print(f"\n{hint_set.fault_id}  (audit ok: {hint_set.ok})")
            for hint in hint_set.hints:
                print(f"  {hint.title}")
                print(f"    {hint.text}")
        print(
            f"\n{report['levels_total']} level(s) across {len(sets)} fault(s); "
            f"leaking: {report['faults_with_leaks'] or 'none'}"
        )
        print(f"hints : {path}")
    return 0 if report["ok"] else 1


def _cmd_calibrate(args: argparse.Namespace) -> int:

    from .calibrate import build_calibration_cases, calibrate, write_calibration_report
    from .grader import load_answer_key

    try:
        keys = [load_answer_key(path) for path in args.answer_key]
        cases = build_calibration_cases(keys)
        configs = _load_model_configs(args.models)
        if not configs:
            print(
                "no model configurations given; pass --models with JSON configs "
                "(no API key is read from this command, only the env var each config names)",
                file=sys.stderr,
            )
            return 2
        report = calibrate(cases, configs)
    except Exception as exc:  # noqa: BLE001 - a CLI must report, not traceback
        print(f"calibration failed: {exc}", file=sys.stderr)
        return 1

    json_path, md_path = write_calibration_report(report, args.out)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        for fault in report.faults:
            print(
                f"{fault.fault_id:<20} solve_rate={fault.solve_rate:5.1%} "
                f"difficulty={fault.difficulty_index:.2f}"
            )
        print(f"\ncalibration : {json_path}")
        print(f"table       : {md_path}")
    return 0


def _load_model_configs(source: str | None) -> list[Any]:
    """Read model configurations from a JSON string or file, never from a hard-coded key."""
    from eda_core.eval import ModelConfig

    if not source:
        return []
    text = source
    candidate = Path(source)
    if candidate.exists():
        text = candidate.read_text(encoding="utf-8")
    payload = json.loads(text)
    if isinstance(payload, Mapping):
        payload = [payload]
    configs = []
    for item in payload:
        configs.append(
            ModelConfig(
                provider=str(item["provider"]),
                model=str(item["model"]),
                base_url=str(item.get("base_url") or "https://api.example.invalid/v1"),
                api_key_env=str(item.get("api_key_env") or "PFG_MODEL_API_KEY"),
                temperature=float(item.get("temperature") or 0.0),
            )
        )
    return configs


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "version", False) or args.command is None:
        if getattr(args, "version", False):
            from . import __version__

            print(__version__)
            return 0
        parser.print_help()
        return 0
    handlers = {
        "inject": _cmd_inject,
        "grade": _cmd_grade,
        "faults": _cmd_faults,
        "demo": _cmd_demo,
        "coach": _cmd_coach,
        "calibrate": _cmd_calibrate,
    }
    return handlers[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
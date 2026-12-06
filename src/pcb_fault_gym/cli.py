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
from typing import Any, Sequence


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
    }
    return handlers[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
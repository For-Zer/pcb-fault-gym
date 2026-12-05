"""Reproduce the MVP acceptance evidence for Task 2.3 (real board, real editor).

    python scripts/verify_mvp_555.py --out output/verify

Runs the whole pipeline and prints the specific facts the acceptance review asks for:

1. the healthy base board is copied, never modified (SHA-256 of every file before/after);
2. the three stealth faults are injected through the live ``lceda-pro`` CLI;
3. the paper is closed and reopened from disk, still opens, and its netlist differs from the
   paper's own healthy baseline only in the planned faults;
4. every fault is invisible to the editor's own ERC (per-fault before/after violation multiset);
5. the four reference answer sheets are built through the editor and graded, and each gets the
   expected conclusion (full / equivalent / half / broken).

Exit code is 0 only when every one of those claims holds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pcb_fault_gym.demo import run_demo  # noqa: E402
from pcb_fault_gym.exam_builder import (  # noqa: E402
    DEFAULT_BASE_BOARD,
    DEFAULT_PROJECT_ROOT,
    DEFAULT_WORK_SUBDIR,
    ExamSpec,
)
from pcb_fault_gym.faults import PLAYBOOK  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", default=DEFAULT_BASE_BOARD, help="healthy base .eprj3 project")
    parser.add_argument("--paper", default="pfg-verify", help="paper project name")
    parser.add_argument("--seed", type=int, default=7, help="anti-copy variant seed")
    parser.add_argument("--out", default="output/verify", help="report directory")
    parser.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--work-subdir", default=DEFAULT_WORK_SUBDIR)
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args()

    spec = ExamSpec(
        base_board=args.board,
        paper_name=args.paper,
        fault_ids=PLAYBOOK,
        project_root=args.project_root,
        work_subdir=args.work_subdir,
        seed=args.seed,
    )
    result = run_demo(spec, out_dir=args.out, verbose=not args.quiet)
    acceptance = result["acceptance"]

    print("\n=== Task 2.3 MVP acceptance (real board, real editor) ===")
    print(f"paper project        : {result['paper']['project']}")
    print(f"answer key           : {result['paper']['answer_key']}")
    print(f"demo report          : {result['report_path']}")
    print(f"concealment rate     : {100.0 * acceptance['concealment_rate']:.0f}% "
          f"({result['stealth']['faults_invisible_to_erc']}/{result['stealth']['faults_total']} "
          f"faults add no ERC entry)")

    print("\n-- injected faults --")
    for fault in result["faults"]:
        print(f"  {fault['fault_id']:<16} erc_visible={fault['visible_to_erc']!s:<5} "
              f"delta(missing={fault['delta']['missing_connections']}, "
              f"extra={fault['delta']['extra_connections']}, "
              f"value={fault['delta']['value_changes']})")
        print(f"      {fault['observable']}")

    print("\n-- reopen / integrity gates --")
    verification = result["verification"]
    print(f"  reopens after injection : {verification['paper_reopens']['state']}")
    print(f"  only expected faults    : {verification['paper_reopens']['only_expected_faults']}")
    print(f"  netlist reproduces      : "
          f"F1={verification['paper_reopens']['session_vs_reopen']['f1']}")
    print(f"  original board untouched: "
          f"{verification['original_untouched']['untouched']}")

    print("\n-- graded reference answer sheets --")
    for sheet in result["sheets"]:
        measured = sheet["measured"]
        status = "CORRECT" if sheet["correct"] else "MISMATCH"
        print(f"  {sheet['name']:<24} score={measured['score']:5.1f}/"
              f"{measured['max_score']:g} fixed={len(measured['fixed'])} "
              f"new_defects={measured['new_damage']} "
              f"equivalent={measured['equivalent_repair']}  {status}")
        if sheet["mismatches"]:
            for mismatch in sheet["mismatches"]:
                print(f"      ! {mismatch}")

    ok = bool(acceptance["all_conclusions_correct"])
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
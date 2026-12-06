"""CLI tests: argument surface, offline commands, and failure reporting.

The offline commands (``faults``, ``--version``, argument validation, ``grade`` on a netlist JSON)
are tested here.  The editor-driving commands are covered by the integration suite, which runs the
same code paths through ``run_demo``/``build_exam``.
"""

from __future__ import annotations

import json

import pytest

from pcb_fault_gym.cli import build_parser, main
from pcb_fault_gym.faults import PLAYBOOK


def test_version_flag_prints_the_version(capsys):
    assert main(["--version"]) == 0
    printed = capsys.readouterr().out.strip()
    assert printed
    assert "." in printed


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "pcb_fault_gym" in capsys.readouterr().out.lower()


def test_faults_command_lists_every_registered_fault(capsys):
    assert main(["faults"]) == 0
    out = capsys.readouterr().out
    for fault_id in PLAYBOOK:
        assert fault_id in out


def test_faults_command_json_mode(capsys):
    assert main(["faults", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert isinstance(rows, list)
    assert {row["fault_id"] for row in rows} >= set(PLAYBOOK)
    for row in rows:
        assert {"fault_id", "category", "title", "weight", "symptom", "concealment"} <= set(row)


def test_parser_exposes_the_documented_commands():
    parser = build_parser()
    subparsers = [
        action for action in parser._actions if getattr(action, "choices", None)
    ]
    commands = set()
    for action in subparsers:
        commands.update(action.choices or {})
    assert {"inject", "grade", "demo", "faults"} <= commands


def test_inject_requires_a_paper_name(capsys):
    with pytest.raises(SystemExit):
        main(["inject"])


def test_inject_parser_accepts_strip_pcb():
    args = build_parser().parse_args(["inject", "--paper", "exam1", "--strip-pcb"])
    assert args.strip_pcb is True


def test_inject_rejects_unknown_fault_ids(capsys):
    exit_code = main(["inject", "--paper", "x", "--faults", "PFG-NOPE"])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert "unknown fault id" in captured.err
    assert "PFG-R-VALUE" in captured.err


def test_grade_requires_an_answer_key_and_submission():
    with pytest.raises(SystemExit):
        main(["grade"])


def test_grade_reports_a_missing_submission_as_a_failure(tmp_path, capsys, answer_key_payload):
    key_path = tmp_path / "key.json"
    key_path.write_text(json.dumps(answer_key_payload), encoding="utf-8")
    exit_code = main(
        ["grade", "--answer-key", str(key_path), "--submission", str(tmp_path / "nope.json")]
    )
    assert exit_code == 1
    assert "grade failed" in capsys.readouterr().err


def test_grade_prints_a_readable_report(tmp_path, capsys, answer_key_payload, faulted):
    key_path = tmp_path / "key.json"
    key_path.write_text(json.dumps(answer_key_payload), encoding="utf-8")
    submission = tmp_path / "submission.json"
    submission.write_text(json.dumps(faulted.to_dict()), encoding="utf-8")

    exit_code = main(["grade", "--answer-key", str(key_path), "--submission", str(submission)])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "score" in out
    assert "passed" in out
    for fault_id in PLAYBOOK:
        assert fault_id in out


def test_grade_json_mode_writes_a_machine_readable_report(
    tmp_path, capsys, answer_key_payload, faulted
):
    key_path = tmp_path / "key.json"
    key_path.write_text(json.dumps(answer_key_payload), encoding="utf-8")
    submission = tmp_path / "submission.json"
    submission.write_text(json.dumps(faulted.to_dict()), encoding="utf-8")
    report_path = tmp_path / "report.json"

    exit_code = main(
        [
            "grade",
            "--answer-key",
            str(key_path),
            "--submission",
            str(submission),
            "--json",
            "--out",
            str(report_path),
        ]
    )
    assert exit_code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["score"] == pytest.approx(0.0)
    assert printed["max_score"] == pytest.approx(100.0)
    assert report_path.exists()
    assert json.loads(report_path.read_text(encoding="utf-8"))["max_score"] == pytest.approx(100.0)


def test_grade_of_a_fully_repaired_submission_reports_a_pass(
    tmp_path, capsys, answer_key_payload
):
    from pcb_fault_gym import exam_builder as eb
    from pcb_fault_gym.faults import (
        ReplaceComponent,
        SetComponentRotation,
        SetPinNet,
        op_from_dict,
    )
    from pcb_fault_gym.grader import graph_from_canonical

    paper = graph_from_canonical(answer_key_payload["healthy_netlist"])
    faults = answer_key_payload["faults"]
    faulted = eb.replay_ops(paper, [op_from_dict(op) for f in faults for op in f["ops"]])
    healed = eb.replay_ops(
        faulted,
        [
            ReplaceComponent(designator="R2", device_name="D", expected_value="100kΩ"),
            SetComponentRotation(designator="D2", rotation=0.0),
            SetPinNet(designator="U2", pin="2", net="THR"),
            SetPinNet(designator="R3", pin="1", net="THR"),
        ],
    )
    key_path = tmp_path / "key.json"
    key_path.write_text(json.dumps(answer_key_payload), encoding="utf-8")
    submission = tmp_path / "submission.json"
    submission.write_text(json.dumps(healed.to_dict()), encoding="utf-8")

    exit_code = main(
        ["grade", "--answer-key", str(key_path), "--submission", str(submission), "--json"]
    )
    assert exit_code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["score"] == pytest.approx(100.0)
    assert printed["passed"] is True
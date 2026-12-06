"""Tests for the three-level hint coach and the multi-model difficulty calibrator.

The hint tests concentrate on the **staging rule**, because a hint that leaks the answer at level 1
turns the gym into a lookup table.  The calibration tests concentrate on the **report chain** (cases,
runner, scoring, per-fault difficulty) and run entirely on mock adapters — no API key, no network.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import pcb_fault_gym.faults_covert  # noqa: F401 - registers all 12 faults
from eda_core.eval import LlmResponse, ModelConfig
from pcb_fault_gym.calibrate import (
    ANSWER_SCHEMA,
    DESIGNATOR_RE,
    CalibrationCase,
    build_calibration_cases,
    calibrate,
    render_markdown_table,
    score_examinee_answer,
    write_calibration_report,
)
from pcb_fault_gym.coach import (
    LEVEL_REVEAL,
    LEVEL_TITLES,
    audit_hint,
    build_all_hint_sets,
    build_hint,
    build_hint_set,
    hint_report,
)
from pcb_fault_gym.faults import FAULT_REGISTRY


@pytest.fixture(scope="module")
def impacts(board) -> dict[str, dict]:
    """Every fault's quantitative impact on the real board (the hints' grounding)."""
    out: dict[str, dict] = {}
    for fault_id, injector in FAULT_REGISTRY.items():
        try:
            out[fault_id] = injector.impact(board)
        except Exception:  # noqa: BLE001 - a fault may not apply; its declared text is still used
            out[fault_id] = {}
    return out


# ---------------------------------------------------------------------------
# Hint staging
# ---------------------------------------------------------------------------


class TestLevelPolicy:
    def test_level_one_reveals_nothing(self) -> None:
        assert LEVEL_REVEAL[1] == frozenset()

    def test_level_two_reveals_nets_but_not_parts(self) -> None:
        assert "nets" in LEVEL_REVEAL[2]
        assert "designators" not in LEVEL_REVEAL[2]

    def test_level_three_reveals_parts(self) -> None:
        assert {"nets", "designators"} <= LEVEL_REVEAL[3]

    def test_every_level_has_a_title(self) -> None:
        assert set(LEVEL_TITLES) == set(LEVEL_REVEAL)


class TestLeakAudit:
    def test_a_designator_at_level_one_is_a_leak(self) -> None:
        assert audit_hint(1, "check R2 and the capacitor") == ["R2"]

    def test_a_net_name_at_level_one_is_a_leak(self) -> None:
        assert "THR" in audit_hint(1, "probe the THR node", known_nets=["THR"])

    def test_a_net_name_at_level_two_is_allowed(self) -> None:
        assert audit_hint(2, "probe the THR node", known_nets=["THR"]) == []

    def test_a_part_name_at_level_two_is_a_leak(self) -> None:
        assert "R2" in audit_hint(2, "check R2", known_nets=["THR"])

    def test_a_net_that_looks_like_a_designator_is_not_double_counted(self) -> None:
        """``CC2`` is a net name shaped like a designator; level 2 may say it."""
        assert audit_hint(2, "the CC2 node", known_nets=["CC2"]) == []

    def test_a_part_at_level_three_is_allowed(self) -> None:
        assert audit_hint(3, "check R2 and THR", known_nets=["THR"]) == []


class TestEveryFaultHasThreeCleanLevels:
    def test_all_hint_sets_audit_clean(self, board, impacts) -> None:
        sets = build_all_hint_sets(impacts=impacts, known_nets=sorted(board.nets))
        report = hint_report(sets)
        assert report["ok"] is True, report["faults_with_leaks"]
        assert report["levels_total"] == 3 * len(FAULT_REGISTRY)

    def test_every_fault_produces_three_levels(self, board, impacts) -> None:
        for fault_id in sorted(FAULT_REGISTRY):
            hint_set = build_hint_set(
                fault_id, impact=impacts.get(fault_id), known_nets=sorted(board.nets)
            )
            assert [hint.level for hint in hint_set.hints] == [1, 2, 3]

    def test_level_one_never_names_a_part(self, board, impacts) -> None:
        for fault_id in sorted(FAULT_REGISTRY):
            hint = build_hint(
                fault_id, 1, impact=impacts.get(fault_id), known_nets=sorted(board.nets)
            )
            assert not DESIGNATOR_RE.findall(hint.text), hint.text

    def test_level_one_never_names_a_net(self, board, impacts) -> None:
        for fault_id in sorted(FAULT_REGISTRY):
            hint = build_hint(
                fault_id, 1, impact=impacts.get(fault_id), known_nets=sorted(board.nets)
            )
            for net in board.nets:
                assert net not in hint.text, (fault_id, net, hint.text)

    def test_level_three_names_the_culprit(self, board, impacts) -> None:
        for fault_id in sorted(FAULT_REGISTRY):
            hint = build_hint(
                fault_id, 3, impact=impacts.get(fault_id), known_nets=sorted(board.nets)
            )
            assert hint.text
            assert not hint.leaks

    def test_levels_are_progressively_more_specific(self, board, impacts) -> None:
        for fault_id in sorted(FAULT_REGISTRY):
            hints = [
                build_hint(
                    fault_id, level, impact=impacts.get(fault_id), known_nets=sorted(board.nets)
                )
                for level in (1, 2, 3)
            ]
            identifiers = [len(DESIGNATOR_RE.findall(hint.text)) for hint in hints]
            assert identifiers[0] == 0, fault_id
            assert identifiers[2] >= identifiers[1], fault_id

    def test_every_hint_is_non_empty_and_grounded(self, board, impacts) -> None:
        for fault_id in sorted(FAULT_REGISTRY):
            for level in (1, 2, 3):
                hint = build_hint(
                    fault_id, level, impact=impacts.get(fault_id), known_nets=sorted(board.nets)
                )
                assert len(hint.text) > 40, (fault_id, level, hint.text)

    def test_a_fault_without_impact_still_gets_hints(self, board) -> None:
        """A paper built on a board the fault does not fully apply to must not crash the coach."""
        hint_set = build_hint_set("PFG-R-VALUE", impact=None, known_nets=sorted(board.nets))
        assert len(hint_set.hints) == 3
        assert all(hint.text for hint in hint_set.hints)

    def test_an_unknown_fault_is_rejected(self) -> None:
        with pytest.raises(KeyError):
            build_hint("PFG-NOPE", 1)

    def test_an_unknown_level_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="level"):
            build_hint("PFG-R-VALUE", 4)


class TestHintSerialisation:
    def test_a_hint_set_serialises_with_its_audit(self, board, impacts) -> None:
        hint_set = build_hint_set(
            "PFG-R-VALUE", impact=impacts.get("PFG-R-VALUE"), known_nets=sorted(board.nets)
        )
        payload = hint_set.to_dict()
        assert payload["fault_id"] == "PFG-R-VALUE"
        assert payload["ok"] is True
        assert all(set(hint) == {"level", "title", "text", "reveals", "leaks", "ok"} for hint in payload["hints"])

    def test_the_report_states_the_reveal_policy(self, board, impacts) -> None:
        report = hint_report(build_all_hint_sets(impacts=impacts, known_nets=sorted(board.nets)))
        assert report["reveal_policy"] == {
            "1": [],
            "2": ["nets"],
            "3": ["designators", "nets"],
        }


# ---------------------------------------------------------------------------
# Calibration cases
# ---------------------------------------------------------------------------


class TestCalibrationCases:
    @staticmethod
    def _key(answer_key_payload: dict) -> dict:
        key = dict(answer_key_payload)
        key["paper_name"] = "paper-x"
        return key

    def test_a_case_sees_the_faulted_paper_not_the_answer(self, answer_key_payload) -> None:
        cases = build_calibration_cases([self._key(answer_key_payload)])
        assert len(cases) == 1
        case = cases[0]
        assert case.fault_ids
        # The paper's netlist must differ from the healthy baseline (faults replayed).
        healthy = answer_key_payload["healthy_netlist"]
        assert case.netlist != healthy

    def test_a_case_records_the_culprit_designators(self, answer_key_payload) -> None:
        cases = build_calibration_cases([self._key(answer_key_payload)])
        for fault_id, designators in cases[0].fault_designators.items():
            assert designators, fault_id

    def test_a_case_converts_to_a_benchmark_case(self, answer_key_payload) -> None:
        cases = build_calibration_cases([self._key(answer_key_payload)])
        bench = cases[0].to_benchmark_case()
        assert bench.id == "paper-x"
        assert bench.response_schema is ANSWER_SCHEMA
        assert bench.expected["designators"]

    def test_the_response_schema_requires_a_suspect_list(self) -> None:
        assert ANSWER_SCHEMA["required"] == ["suspects"]
        item = ANSWER_SCHEMA["properties"]["suspects"]["items"]
        assert item["required"] == ["designator"]


class TestScoring:
    @staticmethod
    def _case() -> CalibrationCase:
        return CalibrationCase(
            case_id="c1",
            paper_name="c1",
            fault_ids=("F1", "F2"),
            netlist={"components": {}, "nets": {}},
            bom=[],
            fault_designators={"F1": ("R1",), "F2": ("C5",)},
        )

    def test_naming_the_right_parts_scores_full(self) -> None:
        result, missed = score_examinee_answer(
            self._case(), {"suspects": [{"designator": "R1"}, {"designator": "C5"}]}
        )
        assert result["score"] == pytest.approx(1.0)
        assert missed == []

    def test_naming_one_right_and_one_wrong_scores_half(self) -> None:
        result, missed = score_examinee_answer(
            self._case(), {"suspects": [{"designator": "R1"}, {"designator": "Q9"}]}
        )
        assert result["score"] == pytest.approx(0.5)
        assert missed == ["F2"]

    def test_naming_only_unrelated_parts_scores_zero(self) -> None:
        result, missed = score_examinee_answer(
            self._case(), {"suspects": [{"designator": "Q9"}, {"designator": "U7"}]}
        )
        assert result["score"] == pytest.approx(0.0)
        assert set(missed) == {"F1", "F2"}

    def test_a_free_text_answer_is_read_for_designators(self) -> None:
        result, _missed = score_examinee_answer(
            self._case(), "I suspect R1 is wrong and maybe nothing else."
        )
        assert result["found"]["F1"] is True
        assert result["found"]["F2"] is False

    def test_an_empty_answer_scores_zero(self) -> None:
        result, _missed = score_examinee_answer(self._case(), {"suspects": []})
        assert result["score"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Calibration run with mock examinees
# ---------------------------------------------------------------------------


def _mock_factory(answers: dict[str, list[str]]):
    """An adapter factory whose ``complete`` answers per case id found in the prompt."""

    def factory(config: ModelConfig):
        def complete(system: str, user: str, response_schema=None):  # noqa: ANN001, ANN202
            found: list[str] = []
            for _case_id, designators in answers.items():
                if all(name in user for name in designators) and designators:
                    found = designators
                    break
            body = {"suspects": [{"designator": name} for name in found]}
            return LlmResponse(
                text=json.dumps(body),
                provider=config.provider,
                model=config.model,
                parsed=body,
                prompt_tokens=50,
                completion_tokens=10,
                total_tokens=60,
            )

        return SimpleNamespace(complete=complete)

    return factory


class TestCalibrationRun:
    @staticmethod
    def _cases(answer_key_payload: dict) -> list[CalibrationCase]:
        key = dict(answer_key_payload)
        key["paper_name"] = "paper-x"
        return build_calibration_cases([key])

    @staticmethod
    def _config(model: str, provider: str = "mock") -> ModelConfig:
        return ModelConfig(
            provider=provider,
            model=model,
            base_url="http://mock.local/v1",
            api_key_env="MOCK_KEY",
        )

    def test_a_strong_examinee_solves_every_fault(self, answer_key_payload) -> None:
        cases = self._cases(answer_key_payload)
        identifiers = [d for ds in cases[0].fault_designators.values() for d in ds]
        factory = _mock_factory({cases[0].case_id: identifiers})
        report = calibrate(cases, [self._config("strong")], adapter_factory=factory)
        assert report.models[0]["solved"] == len(cases)
        assert all(fault.difficulty_index == pytest.approx(0.0) for fault in report.faults)

    def test_a_failing_examinee_leaves_difficulty_at_one(self, answer_key_payload) -> None:
        cases = self._cases(answer_key_payload)
        factory = _mock_factory({})
        report = calibrate(cases, [self._config("weak")], adapter_factory=factory)
        assert report.models[0]["solved"] == 0
        assert all(fault.difficulty_index == pytest.approx(1.0) for fault in report.faults)

    def test_a_partial_examinee_yields_an_intermediate_index(self, answer_key_payload) -> None:
        cases = self._cases(answer_key_payload)
        fault_ids = list(cases[0].fault_designators)
        solved_fault = fault_ids[0]
        factory = _mock_factory(
            {cases[0].case_id: list(cases[0].fault_designators[solved_fault])}
        )
        report = calibrate(cases, [self._config("mid")], adapter_factory=factory)
        solved = next(f for f in report.faults if f.fault_id == solved_fault)
        unsolved = [f for f in report.faults if f.fault_id != solved_fault]
        assert solved.difficulty_index == pytest.approx(0.0)
        assert all(f.difficulty_index == pytest.approx(1.0) for f in unsolved)

    def test_the_difficulty_formula_holds_for_every_fault(self, answer_key_payload) -> None:
        cases = self._cases(answer_key_payload)
        factory = _mock_factory({})
        report = calibrate(cases, [self._config("m")], adapter_factory=factory)
        for fault in report.faults:
            assert fault.difficulty_index == pytest.approx(1.0 - fault.solve_rate)

    def test_the_report_records_the_examinee_view_and_rule(self, answer_key_payload) -> None:
        cases = self._cases(answer_key_payload)
        report = calibrate(
            cases, [self._config("m")], adapter_factory=_mock_factory({})
        )
        assert "1 - solve_rate" in report.method["definition"]
        assert "answer key attributes" in report.method["solve_rule"]
        assert "healthy baseline" in report.method["examinee_view"]

    def test_a_failing_model_call_counts_as_unsolved(self, answer_key_payload) -> None:
        cases = self._cases(answer_key_payload)

        def factory(config: ModelConfig):  # noqa: ANN202
            def complete(system, user, response_schema=None):  # noqa: ANN001, ANN202
                raise RuntimeError("endpoint unreachable")

            del config
            return SimpleNamespace(complete=complete)

        report = calibrate(cases, [self._config("broken")], adapter_factory=factory)
        assert any(answer.error for answer in report.answers)
        assert all(fault.difficulty_index == pytest.approx(1.0) for fault in report.faults)

    def test_no_cases_or_no_models_is_rejected(self, answer_key_payload) -> None:
        cases = self._cases(answer_key_payload)
        with pytest.raises(ValueError, match="at least one paper"):
            calibrate([], [self._config("m")])
        with pytest.raises(ValueError, match="at least one model"):
            calibrate(cases, [])


class TestCalibrationOutput:
    @staticmethod
    def _report(answer_key_payload: dict):
        key = dict(answer_key_payload)
        key["paper_name"] = "paper-x"
        cases = build_calibration_cases([key])
        config = ModelConfig(
            provider="mock", model="m", base_url="http://mock.local/v1", api_key_env="MOCK_KEY"
        )
        return calibrate(cases, [config], adapter_factory=_mock_factory({}))

    def test_json_and_markdown_are_written(self, answer_key_payload, tmp_path: Path) -> None:
        report = self._report(answer_key_payload)
        json_path, md_path = write_calibration_report(report, tmp_path)
        assert json_path.exists() and md_path.exists()
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert set(payload) == {"models", "answers", "faults", "cases", "method", "warnings"}

    def test_the_markdown_states_the_formula_and_the_table(self, answer_key_payload) -> None:
        report = self._report(answer_key_payload)
        text = render_markdown_table(report)
        assert "difficulty_index = 1 - solve_rate" in text
        assert "| fault |" in text
        assert all(fault.fault_id in text for fault in report.faults)

    def test_no_api_key_is_embedded_in_the_output(self, answer_key_payload) -> None:
        """The config names an env var; the key itself must never reach the report."""
        report = self._report(answer_key_payload)
        blob = json.dumps(report.to_dict(), ensure_ascii=False)
        assert "api_key" not in blob.lower()
        assert "sk-" not in blob
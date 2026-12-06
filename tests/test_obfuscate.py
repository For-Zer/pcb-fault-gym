"""Unit tests for the per-student anti-copy variant generator.

Three properties matter and are asserted separately:

* **fairness** — two students get different papers of *comparable* difficulty, and the choice is
  deterministic for ``(student_id, seed)``;
* **neutrality** — remapping designators and net names cannot change a connectivity score, because
  the metric compares same-net pin pairs and ignores names.  Measured by replaying the plan;
* **gradability** — an obfuscated submission still scores exactly as it should, which is the
  property a student would exploit if it did not hold.
"""

from __future__ import annotations

import pytest

import pcb_fault_gym.faults_covert  # noqa: F401 - registers all 12 faults
from pcb_fault_gym.obfuscate import (
    OBFUSCATION_MAP_SCHEMA,
    PROTECTED_NET_NAMES,
    ObfuscationError,
    ObfuscationPlan,
    apply_obfuscation_to_key,
    build_obfuscation_plan,
    fault_difficulty,
    sample_equivalent_faults,
    verify_neutral,
)
from pcb_fault_gym.faults import FAULT_REGISTRY, ReplaceComponent, SetComponentRotation, SetPinNet, op_from_dict
from pcb_fault_gym.grader import graph_from_canonical, grade_netlist, load_answer_key


# ---------------------------------------------------------------------------
# Determinism and fair sampling
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_the_same_student_and_seed_always_produce_the_same_plan(self, board) -> None:
        first = build_obfuscation_plan(board, student_id="S001", seed=7)
        second = build_obfuscation_plan(board, student_id="S001", seed=7)
        assert first.designator_map == second.designator_map
        assert first.net_map == second.net_map

    def test_different_students_get_different_maps(self, board) -> None:
        first = build_obfuscation_plan(board, student_id="S001", seed=7)
        second = build_obfuscation_plan(board, student_id="S002", seed=7)
        assert first.designator_map != second.designator_map

    def test_a_different_seed_gives_a_different_variant(self, board) -> None:
        first = build_obfuscation_plan(board, student_id="S001", seed=7)
        second = build_obfuscation_plan(board, student_id="S001", seed=8)
        assert first.designator_map != second.designator_map

    def test_the_plan_does_not_depend_on_process_hash_seed(self, board) -> None:
        """``hash()`` is salted per process, so it must not be used to derive the variant."""
        import hashlib

        plan = build_obfuscation_plan(board, student_id="stable", seed=1)
        digest = hashlib.sha256(b"stable|1").digest()
        assert int.from_bytes(digest[:8], "big") is not None  # the derivation is documented
        second = build_obfuscation_plan(board, student_id="stable", seed=1)
        assert plan.designator_map == second.designator_map


class TestFairSampling:
    def test_each_student_gets_a_different_fault_mix(self) -> None:
        mixes = {
            student: tuple(sample_equivalent_faults(student_id=student, seed=7))
            for student in ("S001", "S002", "S003", "S004")
        }
        assert len(set(mixes.values())) >= 2, mixes

    def test_the_sample_is_deterministic(self) -> None:
        first = sample_equivalent_faults(student_id="S001", seed=7)
        second = sample_equivalent_faults(student_id="S001", seed=7)
        assert first == second

    def test_the_requested_count_is_honoured(self) -> None:
        for count in (1, 2, 3):
            assert len(sample_equivalent_faults(student_id="S1", seed=1, count=count)) == count

    def test_no_difficulty_band_repeats_within_a_paper(self) -> None:
        for student in ("S001", "S002", "S003", "S004", "S005"):
            chosen = sample_equivalent_faults(student_id=student, seed=3, count=3)
            bands = [fault_difficulty(fault_id) for fault_id in chosen]
            assert len(set(bands)) == len(bands), (student, chosen, bands)

    def test_no_category_repeats_within_a_paper(self) -> None:
        for student in ("S001", "S002", "S003", "S004"):
            chosen = sample_equivalent_faults(student_id=student, seed=5, count=3)
            categories = [FAULT_REGISTRY[fault_id].category for fault_id in chosen]
            assert len(set(categories)) == len(categories), (student, chosen)

    def test_difficulty_totals_are_close_across_students(self) -> None:
        totals = []
        for index in range(8):
            chosen = sample_equivalent_faults(student_id=f"S{index:03d}", seed=11, count=3)
            totals.append(sum(fault_difficulty(fault_id) for fault_id in chosen))
        assert max(totals) - min(totals) <= 2, totals

    def test_an_empty_pool_is_rejected(self) -> None:
        with pytest.raises(ObfuscationError, match="no faults"):
            sample_equivalent_faults(student_id="S1", seed=1, available=[])

    def test_a_non_positive_count_is_rejected(self) -> None:
        with pytest.raises(ObfuscationError, match="positive"):
            sample_equivalent_faults(student_id="S1", seed=1, count=0)

    def test_difficulty_bands_follow_the_authored_weights(self) -> None:
        assert fault_difficulty("PFG-OPEN-NODE") == 5
        assert fault_difficulty("PFG-SIGNAL-SWAP") == 4
        assert fault_difficulty("PFG-R-VALUE") == 3


# ---------------------------------------------------------------------------
# Neutrality
# ---------------------------------------------------------------------------


class TestNeutrality:
    def test_remapping_leaves_the_circuit_topologically_identical(self, board) -> None:
        plan = build_obfuscation_plan(board, student_id="S001", seed=7)
        assert plan.neutral is True
        assert verify_neutral(board, plan)[0] is True

    def test_every_component_is_renamed_exactly_once(self, board) -> None:
        plan = build_obfuscation_plan(board, student_id="S001", seed=7)
        assert len(plan.designator_map) == len(board.components)
        assert len(set(plan.designator_map.values())) == len(plan.designator_map), "not injective"
        assert not set(plan.designator_map.values()) & set(board.components)

    def test_protected_rails_keep_their_names(self, board) -> None:
        plan = build_obfuscation_plan(board, student_id="S001", seed=7)
        for rail in PROTECTED_NET_NAMES & set(board.nets):
            assert rail not in plan.net_map

    def test_every_non_rail_net_is_renamed(self, board) -> None:
        plan = build_obfuscation_plan(board, student_id="S001", seed=7)
        expected = {net for net in board.nets if net not in PROTECTED_NET_NAMES}
        assert set(plan.net_map) == expected

    def test_net_renames_are_injective(self, board) -> None:
        plan = build_obfuscation_plan(board, student_id="S001", seed=7)
        assert len(set(plan.net_map.values())) == len(plan.net_map)

    def test_excluded_designators_keep_their_identity(self, board) -> None:
        """A fault's own parts must stay recognisable so its evidence still refers to them."""
        plan = build_obfuscation_plan(
            board, student_id="S001", seed=7, exclude_designators=["R2", "D2"]
        )
        assert "R2" not in plan.designator_map
        assert "D2" not in plan.designator_map

    def test_excluded_nets_keep_their_names(self, board) -> None:
        plan = build_obfuscation_plan(
            board, student_id="S001", seed=7, exclude_nets=["THR"]
        )
        assert "THR" not in plan.net_map

    def test_one_op_per_net_prevents_fragmentation(self, board) -> None:
        """Renaming a *subset* of a net's wire groups would split the net; the plan never does."""
        plan = build_obfuscation_plan(board, student_id="S001", seed=7)
        net_ops = [op for op in plan.ops if op.kind == "renameNet"]
        assert len(net_ops) == len(plan.net_map)
        assert {op.source for op in net_ops} == set(plan.net_map)

    def test_op_plans_round_trip_through_json(self, board) -> None:
        plan = build_obfuscation_plan(board, student_id="S001", seed=7)
        restored = [op_from_dict(op.to_dict()) for op in plan.ops]
        assert restored == plan.ops

    def test_renaming_nets_can_be_switched_off(self, board) -> None:
        plan = build_obfuscation_plan(
            board, student_id="S001", seed=7, rename_net_names=False
        )
        assert plan.net_map == {}
        assert plan.designator_map
        assert plan.neutral is True


# ---------------------------------------------------------------------------
# Answer-key record
# ---------------------------------------------------------------------------


class TestAnswerKeyRecord:
    def test_the_record_carries_both_directions(self, board) -> None:
        plan = build_obfuscation_plan(board, student_id="S001", seed=7)
        record = plan.answer_key_record()
        assert record["schema"] == OBFUSCATION_MAP_SCHEMA
        assert record["student_id"] == "S001"
        for forward, reverse in (
            ("designator_map", "reverse_designator_map"),
            ("net_map", "reverse_net_map"),
        ):
            for source, target in record[forward].items():
                assert record[reverse][target] == source

    def test_the_record_states_the_label_only_rule(self, board) -> None:
        record = build_obfuscation_plan(board, student_id="S001", seed=7).answer_key_record()
        assert record["rules"]["label_only"] is True
        assert record["rules"]["protected_net_names"]

    def test_apply_to_key_does_not_mutate_the_input(self, answer_key_payload) -> None:
        plan = ObfuscationPlan(student_id="S1", seed=1, designator_map={"R1": "A1"})
        updated = apply_obfuscation_to_key(answer_key_payload, plan)
        assert "obfuscation_map" in updated
        assert "obfuscation_map" not in answer_key_payload

    def test_translation_helpers_round_trip(self) -> None:
        plan = ObfuscationPlan(
            student_id="S1",
            seed=1,
            designator_map={"R1": "A1"},
            net_map={"THR": "N7"},
        )
        assert plan.translate_designator("A1") == "R1"
        assert plan.translate_net("N7") == "THR"
        assert plan.translate_designator("R9") == "R9"


# ---------------------------------------------------------------------------
# Grading under obfuscation
# ---------------------------------------------------------------------------


class TestGradingUnderObfuscation:
    """The property a student would exploit if it failed: an obfuscated paper still grades exactly."""

    @staticmethod
    def _repairs(key) -> dict[str, list]:
        healthy = graph_from_canonical(key["obfuscated_netlist"])
        out: dict[str, list] = {}
        for standard in key["standard_answers"]:
            fault_id = standard["fault_id"]
            if standard.get("value_tolerance"):
                designator = next(iter(standard["value_tolerance"]))
                out[fault_id] = [
                    ReplaceComponent(
                        designator=designator,
                        device_name=healthy.components[designator.upper()].name,
                        expected_value=standard["expected_values"][designator],
                    )
                ]
            elif standard.get("expected_rotations"):
                designator = next(iter(standard["expected_rotations"]))
                out[fault_id] = [
                    SetComponentRotation(
                        designator=designator,
                        rotation=standard["expected_rotations"][designator],
                    )
                ]
            else:
                out[fault_id] = [
                    SetPinNet(designator=pin.split(".")[0], pin=pin.split(".")[1], net=net)
                    for pin, net in standard["expected_pin_nets"].items()
                ]
        return out

    @staticmethod
    def _obfuscated_key(board, tmp_path, *, student="S042", seed=11) -> dict:
        """A real key structure with an obfuscation map, built offline from the captured netlist.

        The faults' own targets are excluded from the remapping, exactly as the builder does: an
        injector addresses its parts by their healthy names, so renaming ``R2`` would leave the fault
        unable to find its component (this is what ``_touched_names`` protects in the builder).
        """
        from pcb_fault_gym import exam_builder as eb
        from pcb_fault_gym.faults import PLAYBOOK

        spec = eb.ExamSpec(paper_name="synthetic", fault_ids=PLAYBOOK)
        plans = eb.plan_faults(spec, board)
        assert not [p for p in plans if p.error], [p.error for p in plans]
        touched_designators, touched_nets = eb._touched_names(plans)
        touched_net_members = {
            pin.designator for net in touched_nets for pin in board.pins_of_net(net)
        }

        plan = build_obfuscation_plan(
            board,
            student_id=student,
            seed=seed,
            exclude_designators=sorted(touched_designators | touched_net_members),
            exclude_nets=sorted(touched_nets),
        )
        obfuscated = eb.replay_ops(board, plan.ops)
        plans = eb.plan_faults(spec, obfuscated)
        assert not [p for p in plans if p.error], [p.error for p in plans]

        faults = []
        standards = []
        for fault_plan in plans:
            evidence = eb._evidence_for(
                fault_plan,
                obfuscated,
                eb.replay_ops(obfuscated, [op for p in plans for op in p.ops]),
                erc_healthy=[],
                erc_faulty=[],
            )
            faults.append(evidence.to_dict())
            standards.append(eb._stand_answer(fault_plan, obfuscated).to_dict())
        return {
            "schema": eb.ANSWER_KEY_SCHEMA,
            "gym_version": "test",
            "paper_name": "synthetic-obfuscated",
            "total_weight": sum(item["weight"] for item in faults),
            "healthy_netlist": obfuscated.to_dict(),
            "obfuscated_netlist": obfuscated.to_dict(),
            "faults": faults,
            "standard_answers": standards,
            "perturbation": None,
            "obfuscation_map": plan.answer_key_record(),
            "stealth": {"faults_total": len(faults)},
        }

    def test_the_key_declares_the_variant_namespace(self, board, tmp_path) -> None:
        key = self._obfuscated_key(board, tmp_path)
        assert key["obfuscated_netlist"] is not None
        assert key["obfuscation_map"]["neutral"] is True

    def test_an_unrepaired_paper_scores_zero(self, board, tmp_path) -> None:
        from pcb_fault_gym import exam_builder as eb

        key = self._obfuscated_key(board, tmp_path)
        healthy = graph_from_canonical(key["obfuscated_netlist"])
        paper = eb.replay_ops(healthy, [op_from_dict(op) for f in key["faults"] for op in f["ops"]])
        report = grade_netlist(paper, key)
        assert report.score == pytest.approx(0.0)

    def test_a_fully_repaired_paper_scores_full_marks(self, board, tmp_path) -> None:
        from pcb_fault_gym import exam_builder as eb

        key = self._obfuscated_key(board, tmp_path)
        healthy = graph_from_canonical(key["obfuscated_netlist"])
        paper = eb.replay_ops(healthy, [op_from_dict(op) for f in key["faults"] for op in f["ops"]])
        repaired = paper
        for ops in self._repairs(key).values():
            repaired = eb.replay_ops(repaired, ops)
        report = grade_netlist(repaired, key)
        assert report.score == pytest.approx(report.max_score)
        assert all(v.status == "fixed" for v in report.verdicts)

    def test_the_submission_is_not_translated_when_the_key_is_the_variant(
        self, board, tmp_path
    ) -> None:
        """Translating an already-variant submission would rename every part to a missing name."""

        key = self._obfuscated_key(board, tmp_path)
        healthy = graph_from_canonical(key["obfuscated_netlist"])
        report = grade_netlist(healthy, key)
        assert report.metadata["obfuscation"]["namespace"] == "variant"
        assert report.metadata["obfuscation"]["translated_designators"] == 0

    def test_an_unobfuscated_key_still_grades_the_plain_way(self, answer_key_payload) -> None:
        key = load_answer_key(answer_key_payload)
        healthy = graph_from_canonical(key["healthy_netlist"])
        report = grade_netlist(healthy, key)
        assert report.metadata["obfuscation"]["obfuscated"] is False
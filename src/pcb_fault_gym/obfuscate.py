"""Per-student anti-copy variant generator.

The gym needs one paper per student, and a student must not be able to recover the answer by
diffing their paper against the upstream open-source project.  Two label changes make such a diff
useless, and both are **score-neutral by construction**:

1. **designator remapping** — a bijection of component names (``R1`` -> ``B137``);
2. **net-name remapping** — a bijection of the *logic* net names, excluding the supply/ground rails
   so the paper still reads like a board.

Everything else about a variant — which faults it contains, at what difficulty, of which class — is
drawn from ``student_id`` + ``seed`` so it is reproducible and fair.

Why remapping is safe, and where it is not
------------------------------------------
The grader and the neutrality gate both score by **connectivity**:
:func:`eda_core.netlist.compare_pin_net_pairs` builds the set of same-net pin *pairs* and ignores
net names entirely (verified by reading the implementation).  A bijection on designators or on net
names therefore cannot change a score, and :func:`verify_neutral` proves it by replaying the plan in
memory and asserting topological equivalence against the original.

The one way renaming *can* break a board is renaming **some but not all** wire groups of a net:
JLCEDA tracks connectivity per canvas wire group, and a group's name is the only thing that joins it
to another group, so a partial rename fragments the net (measured previously on the 555 board:
relabelling a subset of ``THR`` moved 21 pin-pairs).  This module therefore emits exactly one
:class:`~pcb_fault_gym.faults.RenameNet` op per net — "rename *every* group carrying this name" —
which is what that op's implementation does.

Ground/rail protection is a **readability** rule, not a correctness one: a paper whose ``GND`` net
became ``N7`` would still grade correctly but would look wrong to a student, and the hint coach's
level-2 guidance ("check the ground side of C5") would read oddly.  The rails in
:data:`PROTECTED_NET_NAMES` are therefore never renamed.

Determinism
-----------
Every choice comes from a single ``random.Random`` stream seeded by a stable SHA-256 of
``student_id`` and ``seed`` (``hash()`` is salted per process and must not be used), so
``(student_id, seed, difficulty)`` fully determines the variant.  ``answer_key.json`` records the
mapping under ``obfuscation_map`` so the grader can translate a submission back, and so a teacher can
reproduce or audit any paper.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from eda_core.netlist import ComponentInfo, NetlistGraph, PinRef, is_topologically_equivalent

from .faults import FAULT_REGISTRY, RenameDesignator, RenameNet, SchematicOp

__all__ = [
    "ObfuscationPlan",
    "ObfuscationError",
    "PROTECTED_NET_NAMES",
    "OBFUSCATION_MAP_SCHEMA",
    "fault_difficulty",
    "sample_equivalent_faults",
    "build_obfuscation_plan",
    "verify_neutral",
    "apply_obfuscation_to_key",
]

#: Net names that are never renamed: supply and ground rails stay readable.
PROTECTED_NET_NAMES: frozenset[str] = frozenset(
    {"GND", "GNDP", "AGND", "PGND", "VSS", "VBUS", "VBAT", "VCC", "VDD", "SYS", "PWR", "VIN"}
)

#: Schema id of the mapping record written into ``answer_key.json``.
OBFUSCATION_MAP_SCHEMA = "pfg.obfuscation-map/1"

#: Prefixes for generated designators, chosen to look like ordinary board labels.
_DESIGNATOR_POOL = ("A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "N", "P", "T", "W")

#: Prefixes for generated net names.
_NET_POOL = ("N", "S", "M", "K", "Q", "W")


class ObfuscationError(ValueError):
    """Raised when a variant cannot be produced without changing the circuit."""


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def _seed_for(student_id: str, seed: int) -> int:
    """A stable integer seed from the student id and the paper seed.

    A truncated SHA-256 rather than ``hash()``: the same student must get the same paper on every
    machine and every process, and ``hash()`` is salted per process.
    """
    digest = hashlib.sha256(f"{student_id}|{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


# ---------------------------------------------------------------------------
# Difficulty and fair fault selection
# ---------------------------------------------------------------------------


def fault_difficulty(fault_id: str) -> int:
    """The 1-5 difficulty band a fault sits in, derived from its authored weight.

    Weight is the paper's point value; the gym uses it as the difficulty proxy because the same
    author assigns both and a 40-point fault is the harder one to find.  The mapping is explicit
    rather than a formula so the bands stay meaningful if weights are retuned.
    """
    weight = FAULT_REGISTRY[fault_id].weight
    if weight >= 40:
        return 5
    if weight >= 35:
        return 4
    if weight >= 30:
        return 3
    if weight >= 25:
        return 2
    return 1


def sample_equivalent_faults(
    *,
    student_id: str,
    seed: int,
    count: int = 3,
    target_difficulty: int | None = None,
    available: Sequence[str] | None = None,
) -> list[str]:
    """Pick ``count`` faults so every student gets a *comparable* paper.

    Two fairness rules, enforced rather than hoped for:

    * **no repeated difficulty band or category** — two value tampers are easier than a value tamper
      plus a hidden short, so a paper mixes classes;
    * **the difficulty total is matched**, not just the count: with no explicit target the library's
      median band total is used, which is what makes scores comparable between students who saw
      different papers.

    Selection is deterministic for ``(student_id, seed, count, target)``.
    """
    pool = list(available if available is not None else sorted(FAULT_REGISTRY))
    if not pool:
        raise ObfuscationError("no faults are available to sample from")
    if count <= 0:
        raise ObfuscationError("count must be positive")
    count = min(count, len(pool))

    rng = random.Random(_seed_for(student_id, seed))
    shuffled = list(pool)
    rng.shuffle(shuffled)

    if target_difficulty is None:
        bands = sorted(fault_difficulty(fault_id) for fault_id in pool)
        target = bands[len(bands) // 2] * count
    else:
        target = target_difficulty

    best: list[str] = []
    best_score: tuple[int, int] = (10**9, 10**9)
    # The pool is small (12 classes), so a bounded restart budget reliably finds an on-target mix.
    for _attempt in range(80):
        rng.shuffle(shuffled)
        chosen: list[str] = []
        used_bands: set[int] = set()
        used_categories: set[str] = set()
        for fault_id in shuffled:
            if len(chosen) >= count:
                break
            band = fault_difficulty(fault_id)
            category = FAULT_REGISTRY[fault_id].category
            if band in used_bands or category in used_categories:
                continue
            chosen.append(fault_id)
            used_bands.add(band)
            used_categories.add(category)
        if len(chosen) < count:
            continue
        total = sum(fault_difficulty(fault_id) for fault_id in chosen)
        score = (abs(total - target), -total)
        if score < best_score:
            best_score = score
            best = chosen
    if not best:
        # Distinct-band selection can starve a small pool; a plain draw is the documented fallback.
        best = rng.sample(pool, count)
    return sorted(best)


# ---------------------------------------------------------------------------
# Label remapping
# ---------------------------------------------------------------------------


@dataclass
class ObfuscationPlan:
    """The dry-run result of obfuscating a board: label maps plus their neutrality proof."""

    student_id: str
    seed: int
    designator_map: dict[str, str] = field(default_factory=dict)
    net_map: dict[str, str] = field(default_factory=dict)
    ops: list[SchematicOp] = field(default_factory=list)
    neutral: bool = False
    neutral_detail: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "student_id": self.student_id,
            "seed": self.seed,
            "designator_map": dict(self.designator_map),
            "net_map": dict(self.net_map),
            "ops": [op.to_dict() for op in self.ops],
            "neutral": self.neutral,
            "neutral_detail": dict(self.neutral_detail),
            "notes": list(self.notes),
        }

    def answer_key_record(self) -> dict[str, Any]:
        """The ``obfuscation_map`` block written into ``answer_key.json``."""
        return {
            "schema": OBFUSCATION_MAP_SCHEMA,
            "student_id": self.student_id,
            "seed": self.seed,
            "designator_map": dict(self.designator_map),
            "net_map": dict(self.net_map),
            "reverse_designator_map": {v: k for k, v in self.designator_map.items()},
            "reverse_net_map": {v: k for k, v in self.net_map.items()},
            "neutral": self.neutral,
            "ops": [op.to_dict() for op in self.ops],
            "rules": {
                "protected_net_names": sorted(PROTECTED_NET_NAMES),
                "label_only": True,
                "note": (
                    "designator and net-name bijections only; scoring compares same-net pin pairs, "
                    "which this cannot change"
                ),
            },
        }

    def translate_designator(self, designator: str) -> str:
        """Map a variant designator back to the healthy board's name."""
        return {v: k for k, v in self.designator_map.items()}.get(
            designator, designator
        )

    def translate_net(self, net: str) -> str:
        """Map a variant net name back to the healthy board's name."""
        return {v: k for k, v in self.net_map.items()}.get(net, net)


def build_obfuscation_plan(
    board: NetlistGraph,
    *,
    student_id: str,
    seed: int,
    rename_net_names: bool = True,
    designator_count: int | None = None,
    exclude_designators: Iterable[str] = (),
    exclude_nets: Iterable[str] = (),
) -> ObfuscationPlan:
    """Build the label-remapping half of a variant, without touching the editor.

    Parts excluded via ``exclude_designators`` keep their identity — a fault's own components must
    stay recognisable so its evidence and standard answer still refer to them — and the nets a fault
    depends on are passed through ``exclude_nets`` for the same reason.

    The plan is verified in memory by :func:`verify_neutral` before being returned; a plan that fails
    raises rather than being silently shipped.
    """
    plan = ObfuscationPlan(student_id=student_id, seed=seed)
    rng = random.Random(_seed_for(student_id, seed) ^ 0x5EED)

    protected = {str(item).upper() for item in exclude_designators}
    candidates = [
        designator
        for designator in sorted(board.components)
        if designator.upper() not in protected
    ]
    if designator_count is not None and designator_count < len(candidates):
        rng.shuffle(candidates)
        candidates = sorted(candidates[:designator_count])

    taken = set(board.components)
    for designator in candidates:
        for _attempt in range(len(_DESIGNATOR_POOL) * 40):
            prefix = _DESIGNATOR_POOL[rng.randrange(len(_DESIGNATOR_POOL))]
            candidate = f"{prefix}{rng.randint(20, 989)}"
            if candidate not in taken:
                taken.add(candidate)
                plan.designator_map[designator] = candidate
                plan.ops.append(RenameDesignator(source=designator, target=candidate))
                break

    if rename_net_names:
        protected_nets = PROTECTED_NET_NAMES | {str(item) for item in exclude_nets}
        net_taken = set(board.nets)
        for net in sorted(board.nets):
            if net in protected_nets:
                continue
            for _attempt in range(len(_NET_POOL) * 60):
                prefix = _NET_POOL[rng.randrange(len(_NET_POOL))]
                candidate = f"{prefix}{rng.randint(10, 899)}"
                if candidate not in net_taken:
                    net_taken.add(candidate)
                    plan.net_map[net] = candidate
                    plan.ops.append(RenameNet(source=net, target=candidate))
                    break

    if not plan.ops:
        plan.notes.append("nothing to rename; the variant is identical to the healthy board")
        plan.neutral = True
        return plan

    plan.neutral, plan.neutral_detail = verify_neutral(board, plan)
    if not plan.neutral:
        raise ObfuscationError(
            "the label remapping changed connectivity, so it is not score-neutral: "
            f"{plan.neutral_detail}"
        )
    return plan


def verify_neutral(
    board: NetlistGraph, plan: ObfuscationPlan
) -> tuple[bool, dict[str, Any]]:
    """Replay ``plan`` and prove it left the circuit's topology alone.

    Neutrality is the whole point of a variant — two students with different papers must be scored on
    the same scale — so it is *measured* with the same machinery the builder uses, not asserted in a
    comment.  The replay's designators are translated back first, so the comparison is between the
    same two namespaces.
    """
    from .exam_builder import replay_ops

    replayed = replay_ops(board, plan.ops)
    restored = _renamed_back(replayed, plan)
    equivalent = is_topologically_equivalent(restored, board)
    return equivalent, {
        "topologically_equivalent": equivalent,
        "designators_renamed": len(plan.designator_map),
        "nets_renamed": len(plan.net_map),
        "ops": len(plan.ops),
        "pin_pairs_healthy": _pair_count(board),
    }


def _pair_count(board: NetlistGraph) -> int:
    """Number of same-net pin pairs, the quantity a connectivity score is built from."""
    total = 0
    for pins in board.nets.values():
        count = len(pins)
        total += count * (count - 1) // 2
    return total


def _renamed_back(graph: NetlistGraph, plan: ObfuscationPlan) -> NetlistGraph:
    """Translate the replayed graph's designators back to the healthy board's names."""
    reverse = {target: source for source, target in plan.designator_map.items()}
    if not reverse:
        return graph

    components: dict[str, ComponentInfo] = {}
    for designator, info in graph.components.items():
        original = reverse.get(designator, designator)
        components[original] = ComponentInfo(
            designator=original,
            name=info.name,
            value=info.value,
            lcsc_id=info.lcsc_id,
            footprint=info.footprint,
            pins=info.pins,
            props=info.props,
        )
    pin_to_net: dict[PinRef, str] = {}
    for pin, net in graph.pin_to_net.items():
        original = reverse.get(pin.designator, pin.designator)
        pin_to_net[PinRef(original, pin.pin)] = net
    nets: dict[str, frozenset[PinRef]] = {}
    for net, pins in graph.nets.items():
        nets[net] = frozenset(
            PinRef(reverse.get(pin.designator, pin.designator), pin.pin) for pin in pins
        )
    return NetlistGraph(components=components, nets=nets, pin_to_net=pin_to_net)


def apply_obfuscation_to_key(
    answer_key: Mapping[str, Any], plan: ObfuscationPlan
) -> dict[str, Any]:
    """Return a copy of ``answer_key`` carrying the variant's label maps.

    Recording the map is not enough on its own: the grader reconciles the submission against the key,
    and both the key's fault records and its healthy baseline refer to the *original* labels.  The
    record therefore includes the reverse maps, which is what lets grading compare the two
    namespaces; the structural translation is done by the grader via
    :meth:`ObfuscationPlan.translate_designator` / :meth:`~ObfuscationPlan.translate_net`.
    """
    import copy as _copy

    translated = _copy.deepcopy(dict(answer_key))
    translated["obfuscation_map"] = plan.answer_key_record()
    return translated
"""Three-level progressive hints for each fault.

A hint system is only useful if it is *staged*: level 1 must point at a symptom or a measurement
without naming the culprit, level 2 narrows to a module or a net, and only level 3 names the part and
the quantitative check that proves it.  Getting this wrong turns the gym into a lookup table, so the
staging is a hard rule of this module and is enforced by tests, not by writing careful prose:

* :data:`LEVEL_REVEAL` declares, per level, which identifiers that level is allowed to print;
* :func:`audit_hint` re-reads a generated hint and reports every identifier it leaked early;
* :func:`build_hint_set` audits all three levels and records the verdict, so a leaked answer is
  visible in the artifact rather than living only in a reviewer's memory.

The hints are derived from each injector's own evidence (its planned ops and quantitative impact), so
they cannot drift from what the fault actually does.  Level 1 deliberately contains **no designator
and no net name at all** — a student reading it learns what to measure, not where.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .faults import FAULT_REGISTRY, SchematicOp

__all__ = [
    "Hint",
    "HintSet",
    "LEVEL_REVEAL",
    "build_hint",
    "build_hint_set",
    "audit_hint",
    "IDENTIFIER_RE",
]

#: Designator-shaped identifier (``R1``, ``C12``, ``U3``, ``LED1``) or a known net name.
IDENTIFIER_RE = re.compile(r"\b(?:[A-Z]{1,4}\d{1,3})\b")

#: Which identifiers each level may reveal: ``designators`` and ``nets`` are both gated.
#:
#: Level 1 is "what to measure"; level 2 is "which module/net"; level 3 is "which part and how".
LEVEL_REVEAL: dict[int, frozenset[str]] = {
    1: frozenset(),  # nothing: symptom and measurement only
    2: frozenset({"nets"}),  # a net or a functional block, never the part
    3: frozenset({"nets", "designators"}),  # the part and the quantitative check
}

#: Human labels for the levels, used in the report and the JSON output.
LEVEL_TITLES: dict[int, str] = {
    1: "L1 · symptom and what to measure",
    2: "L2 · narrow to a module / net",
    3: "L3 · locate the part and prove it",
}


@dataclass
class Hint:
    """One progressive hint level."""

    level: int
    title: str
    text: str
    #: Identifiers this level intentionally reveals (must be within :data:`LEVEL_REVEAL`).
    reveals: list[str] = field(default_factory=list)
    #: Audit result: identifiers printed that this level is not allowed to reveal.
    leaks: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.leaks

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "title": self.title,
            "text": self.text,
            "reveals": list(self.reveals),
            "leaks": list(self.leaks),
            "ok": self.ok,
        }


@dataclass
class HintSet:
    """All three levels for one fault, plus the audit verdict."""

    fault_id: str
    hints: list[Hint] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(hint.ok for hint in self.hints) and len(self.hints) == 3

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_id": self.fault_id,
            "ok": self.ok,
            "hints": [hint.to_dict() for hint in self.hints],
            "notes": list(self.notes),
        }


def _tokens(text: str) -> set[str]:
    return set(IDENTIFIER_RE.findall(text or ""))


def audit_hint(level: int, text: str, *, known_nets: Sequence[str] = ()) -> list[str]:
    """Identifiers printed by ``text`` that ``level`` is not allowed to reveal.

    Two ways an identifier can leak: a designator-shaped token, or an exact known net name appearing
    in the text.  Both are checked because a net such as ``SYS`` does not always look like a
    designator.

    A token that *is* a known net name is judged as a **net**, not as a designator.  Without that
    rule, ordinary net names that happen to look like designators (``CC2``, ``G2``, ``U4`` when a
    board names a net after a part) would be reported as leaking a part at a level that is allowed to
    reveal nets — a false positive that would make the audit unusable.
    """
    allowed = LEVEL_REVEAL.get(level, frozenset())
    nets = {net for net in known_nets if net}
    leaks: list[str] = []
    if "designators" not in allowed:
        for token in sorted(_tokens(text)):
            if "nets" in allowed and token in nets:
                continue  # a net name, permitted at this level
            leaks.append(token)
    if "nets" not in allowed:
        for net in nets:
            if re.search(rf"\b{re.escape(net)}\b", text or ""):
                leaks.append(net)
    return sorted(set(leaks))


def _impact(payload: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return payload or {}


def build_hint(
    fault_id: str,
    level: int,
    *,
    impact: Mapping[str, Any] | None = None,
    known_nets: Sequence[str] = (),
) -> Hint:
    """Build one level of guidance for a fault.

    The text is composed from the fault's own evidence, so it always describes what the fault
    actually changed.  ``impact`` is the injector's ``impact()`` payload; when it is missing the hint
    degrades to the injector's declared symptom/concealment rather than inventing specifics.
    """
    injector = FAULT_REGISTRY.get(fault_id)
    if injector is None:
        raise KeyError(f"unknown fault {fault_id!r}; registered: {sorted(FAULT_REGISTRY)}")
    if level not in LEVEL_REVEAL:
        raise ValueError(f"level must be one of {sorted(LEVEL_REVEAL)}, got {level!r}")
    data = _impact(impact)
    symptom = injector.symptom
    category = injector.category

    if level == 1:
        # No identifiers at all: describe the observable and the measurement that exposes it.
        measurement = {
            "value-tamper": "measure the passive parts around the node that misbehaves and compare "
            "them with their printed values",
            "polarity": "check the polarity of every diode/LED in the signal path against the "
            "silkscreen and the current direction",
            "open": "probe continuity through the suspected node: a node that looks connected in "
            "the drawing can still be split into two sub-nets",
            "miswire": "trace the suspect signal from source to destination and confirm every "
            "intermediate part sits between the same two nodes the design intends",
            "short": "look for a node that is *more* connected than the design allows — a short "
            "adds connections instead of removing them",
        }.get(category, "compare the netlist against the intended circuit")
        text = f"{symptom}. Start by {measurement}."
    elif level == 2:
        nets = _nets_touched(data, known_nets)
        where = (
            ", ".join(f"the {net} node" for net in sorted(set(nets)))
            if nets
            else "the affected block"
        )
        text = (
            f"The misbehaviour is confined to {where}. Compare that region's connections with the "
            f"intended circuit before checking individual parts: the fault is a "
            f"{category.replace('-', ' ')} change, so the part values may all be correct."
        )
    else:
        parts = sorted(set(_parts_touched(data)))
        how = _level3_proof(category, data)
        part_text = ", ".join(parts) if parts else "the part named in the model"
        text = f"The faulty item is in {part_text}. {how}"

    leaks = audit_hint(level, text, known_nets=known_nets)
    reveals = sorted(_tokens(text)) if "designators" in LEVEL_REVEAL[level] else []
    return Hint(
        level=level,
        title=LEVEL_TITLES[level],
        text=text,
        reveals=reveals,
        leaks=leaks,
    )


def _nets_touched(impact: Mapping[str, Any], known_nets: Sequence[str] = ()) -> list[str]:
    """Net names the fault's evidence mentions, as a level-2-safe summary.

    Two sources, both filtered against the board's real net names so a pin number or a prose fragment
    can never be mistaken for a net:

    * explicit net-typed fields (``net_a`` / ``node`` / ``merged_net`` …);
    * any string appearing anywhere in the evidence that **is** a known net name.

    ``healthy_bridge``'s ``role`` sentence is deliberately never read directly: treating that prose as
    a net name leaked a part designator into level 2 (measured).
    """
    known = set(known_nets)
    found: list[str] = []
    for key in (
        "net",
        "net_a",
        "net_b",
        "node",
        "new_net",
        "merged_net",
        "healthy_return_net",
        "faulted_return_net",
        "detached_from_net",
        "healthy_net",
        "faulted_net",
        "moved_net",
        "rail_side_net",
        "target_net",
        "wrong_net",
        "ground_net",
        "moved_pin_net",
    ):
        value = impact.get(key)
        if isinstance(value, str) and value:
            found.append(value)
    nets_field = impact.get("nets")
    if isinstance(nets_field, Mapping):
        found.extend(item for item in nets_field.values() if isinstance(item, str))
    # Any residual string that names a real net is a legitimate signal; this catches faults whose
    # evidence stores its nets inside a structure this function does not enumerate.
    if known:
        for value in _all_strings(impact):
            if value in known:
                found.append(value)
    return list(dict.fromkeys(item for item in found if item))


def _all_strings(value: Any, *, depth: int = 0) -> list[str]:
    """Every string reachable from ``value``, bounded so a pathological payload cannot hang."""
    if depth > 4:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        out: list[str] = []
        for item in value.values():
            out.extend(_all_strings(item, depth=depth + 1))
        return out
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        out = []
        for item in value:
            out.extend(_all_strings(item, depth=depth + 1))
        return out
    return []


def _parts_touched(impact: Mapping[str, Any]) -> list[str]:
    """Designators the fault's evidence names, for level 3 only.

    Only designator-typed fields are read.  ``pin_net_healthy`` / ``pin_net_faulted`` are mappings
    keyed by **pin number** (``"1"``, ``"2"``), so treating their keys as parts printed "the faulty
    item is in 1, 2, D2" — measured, and fixed by reading the *values* (net names) and the
    ``swapped`` / ``shorted_pins`` lists (which carry ``D2.1``-style references) instead.
    """
    found: list[str] = []
    for key in ("designator", "component", "part"):
        value = impact.get(key)
        if isinstance(value, str) and value:
            found.append(value)
    for key in ("shorted_pins", "isolated_pins", "moved_pins", "swapped"):
        value = impact.get(key)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for item in value:
                if isinstance(item, str):
                    found.append(item.split(".")[0])
                elif isinstance(item, Sequence) and item:
                    found.append(str(item[0]))
    for key in ("resistor", "limit_resistor", "current_limit_resistor"):
        value = impact.get(key)
        if isinstance(value, str) and value:
            found.append(value)
    # A fault whose evidence only stores pin->net maps still names its parts in the map's *values*
    # as ``DESIGNATOR.PIN``; recover the designator that way rather than from the pin-numbered keys.
    for key in ("pin_net_healthy", "pin_net_faulted"):
        value = impact.get(key)
        if not isinstance(value, Mapping):
            continue
        for item in value.values():
            if isinstance(item, str):
                found.append(item)
    designs = [
        item
        for item in found
        if item and re.fullmatch(r"[A-Z]{1,4}\d{1,3}", item)
    ]
    return list(dict.fromkeys(designs))


def _level3_proof(category: str, impact: Mapping[str, Any]) -> str:
    """The quantitative check that proves the fault, phrased for the student."""
    if impact.get("formula") and impact.get("faulted_forward_current_ma") is not None:
        return (
            f"The LED current must be {impact.get('healthy_forward_current_ma'):.2f} mA, not "
            f"{impact.get('faulted_forward_current_ma'):.2f} mA: check "
            f"{impact.get('formula')} and the series resistance."
        )
    if impact.get("rc_time_constant"):
        rc = impact["rc_time_constant"]
        return (
            f"The RC time constant must be {rc.get('healthy_s', 0) * 1e3:.2f} ms, not "
            f"{rc.get('faulted_s', 0) * 1e3:.2f} ms: verify the capacitor value and the series "
            f"resistance that sets it."
        )
    if impact.get("tau_scale"):
        return (
            f"The timing scales with capacitance: the ratio between the measured and the intended "
            f"period should be 1.0, but it is {impact['tau_scale']:.3g}."
        )
    if impact.get("value_change"):
        change = impact["value_change"]
        return (
            f"The part's value is off by {change.get('relative_pct', 0):+.1f}% from the intended "
            f"one; restore the printed design value (or any value inside its tolerance band)."
        )
    if impact.get("connections_lost") is not None:
        return (
            f"{impact.get('connections_lost')} intended pin-to-pin connection(s) are missing; "
            f"restore the pin-to-net relation the design expects."
        )
    if impact.get("connections_added") is not None:
        return (
            f"{impact.get('connections_added')} unintended connection(s) were introduced; undo the "
            f"merge so the two nodes are separate again."
        )
    if impact.get("net_count_change"):
        return "The net count is wrong; restore the original pin-to-net assignment."
    return f"Repair the {category.replace('-', ' ')} change described by the model."


def build_hint_set(
    fault_id: str,
    *,
    impact: Mapping[str, Any] | None = None,
    known_nets: Sequence[str] = (),
) -> HintSet:
    """Build and audit all three levels for one fault."""
    hint_set = HintSet(fault_id=fault_id)
    for level in sorted(LEVEL_REVEAL):
        hint_set.hints.append(
            build_hint(fault_id, level, impact=impact, known_nets=known_nets)
        )
    if not hint_set.ok:
        hint_set.notes.append(
            "one or more levels leaked an identifier they are not allowed to reveal; "
            "fix the template rather than shipping it"
        )
    return hint_set


def build_all_hint_sets(
    *,
    impacts: Mapping[str, Mapping[str, Any]] | None = None,
    known_nets: Sequence[str] = (),
) -> list[HintSet]:
    """All hint sets for the registered library, sorted by fault id (stable JSON order)."""
    impacts = impacts or {}
    return [
        build_hint_set(fault_id, impact=impacts.get(fault_id), known_nets=known_nets)
        for fault_id in sorted(FAULT_REGISTRY)
    ]


def hint_report(sets: Sequence[HintSet]) -> dict[str, Any]:
    """Serialise the hint library and state whether every level respects its reveal rule."""
    total_levels = sum(len(item.hints) for item in sets)
    leaking = [item.fault_id for item in sets if not item.ok]
    return {
        "faults": [item.to_dict() for item in sets],
        "levels_total": total_levels,
        "levels_leaking": sum(len([h for h in item.hints if not h.ok]) for item in sets),
        "faults_with_leaks": leaking,
        "reveal_policy": {str(level): sorted(names) for level, names in LEVEL_REVEAL.items()},
        "ok": not leaking and total_levels == 3 * len(sets),
    }


def ops_provenance(ops: Sequence[SchematicOp]) -> list[dict[str, Any]]:
    """The fault's own edit list, so a teacher can see what the hints are grounded in."""
    return [op.to_dict() for op in ops]
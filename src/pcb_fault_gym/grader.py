"""Multi-solution automatic grading.

The grader answers one question per submitted paper: *which of the blind-spot faults did the
student actually fix, and what does the circuit still get wrong?*  It must accept genuinely
different correct answers (a restored value, an equivalent-value part, swapped net assignments,
a relabelled bridge) and reject answers that only look fixed.

How grading works
-----------------
Grading is per fault, in two independent dimensions:

1. **Connectivity** — every pin the fault disturbed must end up on the *same conductor* as the
   other pins that belong with it.  The check cites net memberships from the answer key, never
   net names, so a student may rename, relabel or bridge freely: what matters is that the pins
   that share a node in the healthy circuit share a node again.  This is why equivalent repairs
   pass — the metric is a partition of pins into conductors, not a literal wire list.
2. **Parameters** — for a value fault the part must be inside an accepted relative band of the
   healthy nominal (default ±10 % from the answer key).  That band accepts a real equivalent
   part and rejects the paper's ×2.2 tamper.

A fault earns credit only when **every** dimension passes, so a value fault cannot be passed by
rewiring around it, and an open fault cannot be passed by swapping a resistor.

Two independent safety nets protect a full score:

* a **core-structure** check that fails if the student changed the component set or pin sets;
* a **new-damage** scan that walks the diff, removes every difference a recorded fault already
  explains, and reports what is left.  Anything left is a bug the student introduced, and it is
  penalised on top of the per-fault credit.

Real project submissions are exported read-only through :class:`eda_core.cli.EdaCliClient`;
every session is destroyed in ``finally`` and a session the user opened is never touched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from eda_core.cli import EdaCliClient
from eda_core.netlist import (
    ComponentInfo,
    NetlistGraph,
    PinRef,
    compare_pin_net_pairs,
    export_netlist_from_project,
    parse_jlceda_netlist,
)

from .faults import (
    format_ohms,
    parse_engineering_value,
    parse_farads,
    parse_ohms,
)

__all__ = [
    "GraderError",
    "FaultVerdict",
    "GradeReport",
    "STATUS_FIXED",
    "STATUS_PARTIAL",
    "STATUS_UNFIXED",
    "STATUS_STRUCTURE_BROKEN",
    "ANSWER_KEY_SCHEMA",
    "load_answer_key",
    "load_submission",
    "grade_submission",
    "grade_netlist",
    "DAMAGE_PENALTY_FRACTION",
    "MIN_DAMAGE_PENALTY",
]

#: Schema id shared with :mod:`pcb_fault_gym.exam_builder`.
ANSWER_KEY_SCHEMA = "pcb-fault-gym/exam-key@1"

STATUS_FIXED = "fixed"
STATUS_PARTIAL = "partially_fixed"
STATUS_UNFIXED = "unfixed"
STATUS_STRUCTURE_BROKEN = "structure_broken"

#: A newly introduced defect costs this fraction of the paper, with a floor so a single stray
#: short is never rounding-error cheap.
DAMAGE_PENALTY_FRACTION = 0.10
MIN_DAMAGE_PENALTY = 5.0


class GraderError(RuntimeError):
    """Raised when a paper or answer key cannot be read or graded."""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_answer_key(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Load and validate an answer key from a path or an in-memory mapping."""
    if isinstance(source, Mapping):
        key = dict(source)
    else:
        path = Path(source)
        if not path.exists():
            raise GraderError(f"answer key does not exist: {path}")
        try:
            key = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise GraderError(f"answer key is not valid JSON: {exc}") from exc
    _validate_answer_key(key)
    return key


def _validate_answer_key(key: Mapping[str, Any]) -> None:
    if key.get("schema") != ANSWER_KEY_SCHEMA:
        raise GraderError(f"answer key schema {key.get('schema')!r} is not {ANSWER_KEY_SCHEMA!r}")
    for field_name in ("healthy_netlist", "standard_answers", "faults"):
        if not key.get(field_name):
            raise GraderError(f"answer key has no {field_name}")
    if "components" not in key["healthy_netlist"]:
        raise GraderError("answer key healthy_netlist is not a canonical netlist dump")


#: Keys of ``obfuscation_map`` that carry a translation table the grader must apply.
_OBFUSCATION_TABLES = ("reverse_designator_map", "reverse_net_map")


def obfuscation_tables(answer: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """The variant's label translation tables, or two empty maps for an un-obfuscated paper.

    A per-student variant renames components and logic nets, so a submission speaks a different
    namespace from the answer key.  Grading compares *pins of a designator on a net*, so the
    submission has to be translated back into the key's namespace before any check runs — otherwise
    every fault would look untouched simply because its designator did not exist under that name.

    Supply/ground rails are never renamed (the generator protects them for readability), so the
    reverse net map legitimately omits them and an identity lookup is correct there.
    """
    record = answer.get("obfuscation_map") or {}
    designators = dict(record.get("reverse_designator_map") or {})
    nets = dict(record.get("reverse_net_map") or {})
    return designators, nets


def translate_submission(
    submission: NetlistGraph, answer: Mapping[str, Any]
) -> tuple[NetlistGraph, dict[str, Any]]:
    """Translate an obfuscated submission back into the answer key's namespace.

    Returns ``(translated_graph, metadata)``.  A paper without an ``obfuscation_map`` is returned
    unchanged, with metadata saying so, so the un-obfuscated path stays byte-identical.

    Direction matters, and it is decided by which baseline the key carries.  When the key stores an
    ``obfuscated_netlist`` baseline, the submission is already in the variant's namespace and nothing
    is translated; when it stores an ``original_netlist`` baseline (a key whose own records use the
    upstream labels), the submission is translated back through the reverse maps.  Translating a
    submission that is *already* in the key's namespace would move every designator to a name the
    baseline does not have and report the whole paper as structurally broken — which is exactly what
    was measured before this branch existed.
    """
    designator_map, net_map = obfuscation_tables(answer)
    if not designator_map and not net_map:
        return submission, {"obfuscated": False, "translated_designators": 0, "translated_nets": 0}
    if answer.get("obfuscated_netlist") is not None:
        # The key's own baseline is the variant; grader and submission already share a namespace.
        return submission, {
            "obfuscated": True,
            "translated_designators": 0,
            "translated_nets": 0,
            "namespace": "variant",
        }

    components: dict[str, ComponentInfo] = {}
    translated_components = 0
    for designator, info in submission.components.items():
        original = designator_map.get(designator, designator)
        if original != designator:
            translated_components += 1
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
    for pin, net in submission.pin_to_net.items():
        original_pin = designator_map.get(pin.designator, pin.designator)
        original_net = net_map.get(net, net)
        pin_to_net[PinRef(original_pin, pin.pin)] = original_net
    nets: dict[str, frozenset[PinRef]] = {}
    translated_nets = 0
    for net, pins in submission.nets.items():
        original_net = net_map.get(net, net)
        if original_net != net:
            translated_nets += 1
        nets[original_net] = frozenset(
            PinRef(designator_map.get(pin.designator, pin.designator), pin.pin) for pin in pins
        )
    translated = NetlistGraph(components=components, nets=nets, pin_to_net=pin_to_net)
    return translated, {
        "obfuscated": True,
        "translated_designators": translated_components,
        "translated_nets": translated_nets,
    }


def load_submission(
    source: str | Path | NetlistGraph | Mapping[str, Any],
    *,
    cli: EdaCliClient | None = None,
    attempts: int = 3,
) -> NetlistGraph:
    """Load a student submission as a netlist graph.

    Accepts a :class:`NetlistGraph`, a JLCEDA netlist payload, a ``.json`` netlist export, or a
    submitted ``.eprj3`` project/folder, which is exported headlessly and read-only.
    """
    if isinstance(source, NetlistGraph):
        return source
    if isinstance(source, Mapping):
        return parse_jlceda_netlist(dict(source))
    path = Path(source)
    if not path.exists():
        raise GraderError(f"submission does not exist: {path}")
    if path.suffix.lower() == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise GraderError(f"submission JSON is invalid: {exc}") from exc
        if {"components", "nets", "pin_to_net"} <= set(payload):
            return graph_from_canonical(payload)
        return parse_jlceda_netlist(payload)
    manifest = None
    if path.suffix.lower() == ".eprj3":
        manifest = path
    elif path.is_dir():
        candidate = path / f"{path.name}.eprj3"
        if candidate.exists():
            manifest = candidate
        else:
            found = sorted(path.glob("*.eprj3"))
            if len(found) != 1:
                raise GraderError(
                    f"{path} is not a single folder project (found {len(found)} manifests)"
                )
            manifest = found[0]
    if manifest is not None:
        client = cli or EdaCliClient.detect()
        return export_netlist_from_project(client, str(manifest), attempts=attempts)
    raise GraderError(
        f"unsupported submission {path}: expected a .json netlist or an .eprj3 project"
    )


def graph_from_canonical(payload: Mapping[str, Any]) -> NetlistGraph:
    """Rebuild a graph from :meth:`NetlistGraph.to_dict` output.

    A canonical dump carries designator/name/value/pins but no editor property table, so the
    rebuilt graph has empty ``props``.  Grading never compares property tables for exactly this
    reason: the authoritative parameters live in ``value``, which the dump does preserve.
    """
    components = {
        designator: ComponentInfo(
            designator=data["designator"],
            name=data.get("name") or designator,
            value=data.get("value"),
            lcsc_id=data.get("lcsc_id"),
            footprint=data.get("footprint"),
            pins=dict(data.get("pins") or {}),
            props={},
        )
        for designator, data in (payload.get("components") or {}).items()
    }
    pin_to_net = {
        PinRef.parse(pin_text): str(net)
        for pin_text, net in (payload.get("pin_to_net") or {}).items()
    }
    graph = NetlistGraph.build(components, pin_to_net, metadata=payload.get("metadata"))
    graph.validate()
    return graph


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class FaultVerdict:
    """What the grader concluded about one fault of one submission."""

    fault_id: str
    title: str
    category: str
    weight: float
    status: str
    earned: float
    connectivity_ok: bool
    parameters_ok: bool
    unresolved: list[dict[str, Any]] = field(default_factory=list)
    detail: str = ""
    equivalent_repair: bool = False
    checks: dict[str, Any] = field(default_factory=dict)

    @property
    def full_credit(self) -> bool:
        return self.earned > 0 and self.earned >= self.weight

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_id": self.fault_id,
            "title": self.title,
            "category": self.category,
            "weight": self.weight,
            "status": self.status,
            "earned": round(self.earned, 6),
            "connectivity_ok": self.connectivity_ok,
            "parameters_ok": self.parameters_ok,
            "unresolved": list(self.unresolved),
            "detail": self.detail,
            "equivalent_repair": self.equivalent_repair,
            "checks": dict(self.checks),
        }


@dataclass
class GradeReport:
    """The full graded result for one submission."""

    score: float
    max_score: float
    passed: bool
    verdicts: list[FaultVerdict] = field(default_factory=list)
    new_damage: list[dict[str, Any]] = field(default_factory=list)
    structure_ok: bool = True
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def percent(self) -> float:
        return 0.0 if self.max_score <= 0 else 100.0 * self.score / self.max_score

    @property
    def unrepaired_fault_ids(self) -> list[str]:
        return [v.fault_id for v in self.verdicts if not v.full_credit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 6),
            "max_score": round(self.max_score, 6),
            "percent": round(self.percent, 6),
            "passed": self.passed,
            "summary": self.summary,
            "structure_ok": self.structure_ok,
            "verdicts": [verdict.to_dict() for verdict in self.verdicts],
            "new_damage": list(self.new_damage),
            "unrepaired_fault_ids": self.unrepaired_fault_ids,
            "metadata": dict(self.metadata),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


# ---------------------------------------------------------------------------
# Helpers over the answer key
# ---------------------------------------------------------------------------


def _healthy_graph(answer: Mapping[str, Any]) -> NetlistGraph:
    return graph_from_canonical(answer["healthy_netlist"])


def _standard_for(answer: Mapping[str, Any], fault_id: str) -> Mapping[str, Any] | None:
    for standard in answer.get("standard_answers", []):
        if str(standard.get("fault_id")) == str(fault_id):
            return standard
    return None


def _fault_evidence_for(answer: Mapping[str, Any], fault_id: str) -> Mapping[str, Any] | None:
    for fault in answer.get("faults", []):
        if str(fault.get("fault_id")) == str(fault_id):
            return fault
    return None


def _expected_groups(
    answer: Mapping[str, Any], standard: Mapping[str, Any]
) -> dict[str, list[PinRef]]:
    """The healthy nodes this fault's repair must reproduce, as recorded by the injection.

    Sourced from the fault's **measured delta** — the connections the injection actually broke or
    added.  That matters for two reasons: a value-only fault has an empty delta and therefore
    demands no reconnection at all (it cannot be failed for a wiring problem another fault still
    has), and a connection fault is judged against the exact pairs it disturbed, including the
    pins *other* than the faulted component's own.
    """
    fault_id = str(standard.get("fault_id"))
    fault = _fault_evidence_for(answer, fault_id)
    groups: dict[str, list[PinRef]] = {}
    if fault is not None:
        delta = fault.get("delta") or {}
        for item in delta.get("missing_connections", []):
            net = str(item.get("net") or "")
            bucket = groups.setdefault(net, [])
            for side in ("a", "b"):
                pin = PinRef.parse(str(item[side]))
                if pin not in bucket:
                    bucket.append(pin)
        # A fault whose measured delta contains no connection change (a value-only tamper) has no
        # connectivity dimension at all.  Returning the empty map — rather than falling through to
        # the healthy-pin fallback — is what stops such a fault from being failed because another
        # fault's wiring is still broken.
        return {net: sorted(pins) for net, pins in groups.items()}
    # No recorded evidence (hand-built key): cluster the standard answer's own expected pins.
    for pin_text, net in (standard.get("expected_pin_nets") or {}).items():
        groups.setdefault(str(net), []).append(PinRef.parse(str(pin_text)))
    return {net: sorted(pins) for net, pins in groups.items()}


def _required_absences(
    answer: Mapping[str, Any], standard: Mapping[str, Any]
) -> list[tuple[PinRef, PinRef, str]]:
    """Pairs the fault *created* that a repair must remove."""
    fault = _fault_evidence_for(answer, str(standard.get("fault_id")))
    out: list[tuple[PinRef, PinRef, str]] = []
    if fault is not None:
        for item in (fault.get("delta") or {}).get("extra_connections", []):
            out.append(
                (
                    PinRef.parse(str(item["a"])),
                    PinRef.parse(str(item["b"])),
                    str(item.get("net") or ""),
                )
            )
    return out


# ---------------------------------------------------------------------------
# Dimension 1: connectivity
# ---------------------------------------------------------------------------


def _check_connectivity(
    submission: NetlistGraph,
    answer: Mapping[str, Any],
    standard: Mapping[str, Any],
) -> tuple[bool, list[dict[str, Any]], dict[str, Any]]:
    """Are the pins the fault disturbed back on the conductors they belong to?

    Net *names* are deliberately ignored: the question is whether each group the healthy circuit
    keeps together is together again.  That is precisely what makes a renamed net, a net label, an
    added bridging wire and a swapped pin-net assignment all score the same.
    """
    groups = _expected_groups(answer, standard)
    unresolved: list[dict[str, Any]] = []
    checked = 0
    # Net *names* must never be compared: a student may relabel every node (an accepted
    # equivalent repair) and the connectivity question is still "are these pins on one
    # conductor, and are these two pins on different conductors?".  So the whole check is
    # expressed as same-conductor / different-conductor predicates over pins.
    all_expected = [pin for pins in groups.values() for pin in pins]
    for net, pins in groups.items():
        for pin in pins:
            if submission.net_of(pin) is None:
                unresolved.append(
                    {
                        "check": "pin_connected",
                        "pin": str(pin),
                        "expected_group": net,
                        "message": f"{pin} is left floating; it belongs on the {net} node",
                    }
                )
            checked += 1
        for index, first in enumerate(pins):
            for second in pins[index + 1 :]:
                checked += 1
                if not _same_conductor(submission, first, second):
                    unresolved.append(
                        {
                            "check": "connection",
                            "a": str(first),
                            "b": str(second),
                            "expected_group": net,
                            "message": (
                                f"{first} and {second} still sit on different conductors; they "
                                f"must share the node again (their current labels are "
                                f"{_label(submission, first)} and {_label(submission, second)})"
                            ),
                        }
                    )
    # A polarity fault is a *swap*: the two pins each end up on the other's node.  Grouping by
    # broken pairs catches it only partly, so the fault's own recorded "extra" connections are
    # checked too — those pairs must be gone.
    for first, second, net in _required_absences(answer, standard):
        checked += 1
        if _same_conductor(submission, first, second):
            unresolved.append(
                {
                    "check": "forbidden_connection",
                    "a": str(first),
                    "b": str(second),
                    "net": net,
                    "message": (
                        f"{first} and {second} are still shorted together; this connection must "
                        f"not exist after the repair"
                    ),
                }
            )
    ok = not unresolved
    return ok, unresolved, {
        "expected_groups": {net: [str(pin) for pin in pins] for net, pins in groups.items()},
        "pins_in_scope": len(all_expected),
        "checks_performed": checked,
        "unresolved": len(unresolved),
        "net_names_compared": False,
    }


def _same_conductor(graph: NetlistGraph, first: PinRef, second: PinRef) -> bool:
    """True when two pins sit on one electrical conductor, regardless of what it is called."""
    net = graph.net_of(first)
    return bool(net) and net == graph.net_of(second)


def _label(graph: NetlistGraph, pin: PinRef) -> str:
    return graph.net_of(pin) or "floating"


def _same_node(graph: NetlistGraph, first: PinRef, second: PinRef) -> bool:
    """Alias kept for readability at call sites that reason in terms of a node, not a name."""
    return _same_conductor(graph, first, second)


# ---------------------------------------------------------------------------
# Dimension 2: parameters
# ---------------------------------------------------------------------------


def _check_parameters(
    submission: NetlistGraph, standard: Mapping[str, Any]
) -> tuple[bool, list[dict[str, Any]], dict[str, Any]]:
    """Is every faulted part back inside its accepted parameter band?"""
    rules = standard.get("value_tolerance") or {}
    unresolved: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for designator, rule in rules.items():
        if not isinstance(rule, Mapping):
            continue
        kind = str(rule.get("kind") or "resistance")
        nominal = rule.get("nominal_ohms")
        band = float(rule.get("accepted_relative_band") or 0.0)
        component = submission.components.get(designator.upper())
        if component is None:
            unresolved.append(
                {
                    "check": "value",
                    "designator": designator,
                    "message": f"{designator} is missing from the repaired paper",
                }
            )
            continue
        actual = _parse_value(kind, component.value)
        record = {
            "nominal_text": rule.get("nominal_text"),
            "nominal_value": nominal,
            "actual_text": component.value,
            "actual_value": actual,
            "accepted_relative_band": band,
        }
        details[designator] = record
        if nominal is None:
            continue
        if actual is None:
            unresolved.append(
                {
                    "check": "value",
                    "designator": designator,
                    "actual_text": component.value,
                    "message": f"{designator} has an unreadable value {component.value!r}",
                }
            )
            continue
        error = abs(actual - float(nominal)) / abs(float(nominal)) if nominal else 0.0
        record["relative_error"] = round(error, 9)
        if error > band:
            unresolved.append(
                {
                    "check": "value",
                    "designator": designator,
                    "actual_text": component.value,
                    "nominal_text": rule.get("nominal_text"),
                    "relative_error": round(error, 9),
                    "accepted_relative_band": band,
                    "message": (
                        f"{designator} is {component.value} but this node needs "
                        f"{rule.get('nominal_text')} ±{100.0 * band:.0f}% "
                        f"({100.0 * error:.1f}% off)"
                    ),
                }
            )
    return not unresolved, unresolved, {"value_rules": details, "unresolved": len(unresolved)}


def _parse_value(kind: str, text: Any) -> float | None:
    if kind == "resistance":
        return parse_ohms(text)
    if kind == "capacitance":
        return parse_farads(text)
    return parse_engineering_value(text)


# ---------------------------------------------------------------------------
# Equivalent-answer detection
# ---------------------------------------------------------------------------


def _is_equivalent(
    submission: NetlistGraph,
    standard: Mapping[str, Any],
    answer: Mapping[str, Any],
) -> bool:
    """Did the student reach the right circuit by a route other than the literal recipe?

    Two shapes count as equivalent and both are explicitly exercised by the test suite:

    * **equivalent part** — the value text differs from the nominal text but stays in band;
    * **equivalent wiring** — the pins this fault must rejoin are grouped correctly, but under a
      net name that differs from the healthy one (renamed node, net-label bridge, swapped
      pin-net assignment).

    The wiring comparison is scoped to the components *this fault's own ops* touch.  Scoping it
    any wider produces false positives: a value fault records the timer's pins because that is
    how its effect is observed, but it does not own their wiring, so a paper whose timer node is
    still split would otherwise be reported as an "equivalent repair" of the value fault.
    """
    for designator, rule in (standard.get("value_tolerance") or {}).items():
        if not isinstance(rule, Mapping):
            continue
        component = submission.components.get(str(designator).upper())
        if component is None:
            continue
        nominal_text = rule.get("nominal_text")
        if nominal_text and component.value != nominal_text:
            return True
    for pin_text, expected_net in _fault_scope(answer, standard).items():
        pin = PinRef.parse(str(pin_text))
        actual = submission.net_of(pin)
        if actual and actual != expected_net:
            return True
    return False


def _fault_scope(
    answer: Mapping[str, Any], standard: Mapping[str, Any]
) -> dict[str, str]:
    """Pins whose conductor this fault owns, narrowed to the components its ops touch."""
    fault = _fault_evidence_for(answer, str(standard.get("fault_id"))) or {}
    owned: set[str] = set()
    for op in fault.get("ops", []):
        designator = op.get("designator")
        if designator:
            owned.add(str(designator).upper())
    expected = {
        str(pin): str(net) for pin, net in (standard.get("expected_pin_nets") or {}).items()
    }
    if not owned:
        return expected
    scoped = {
        pin: net
        for pin, net in expected.items()
        if pin.partition(".")[0].upper() in owned
    }
    return scoped or expected


# ---------------------------------------------------------------------------
# Structure + new-damage gates
# ---------------------------------------------------------------------------


def _structure_ok(submission: NetlistGraph, answer: Mapping[str, Any]) -> bool:
    """Did the student keep the component set and each part's pin set intact?"""
    healthy = _healthy_graph(answer)
    if set(submission.components) != set(healthy.components):
        return False
    return all(
        submission.components[designator].pin_numbers == component.pin_numbers
        for designator, component in healthy.components.items()
    )


def _explained_pairs(answer: Mapping[str, Any]) -> tuple[set[frozenset[str]], set[frozenset[str]]]:
    """Pin pairs whose presence/absence a recorded fault already accounts for."""
    missing: set[frozenset[str]] = set()
    extra: set[frozenset[str]] = set()
    for fault in answer.get("faults", []):
        delta = fault.get("delta") or {}
        for item in delta.get("missing_connections", []):
            missing.add(frozenset({str(item["a"]), str(item["b"])}))
        for item in delta.get("extra_connections", []):
            extra.add(frozenset({str(item["a"]), str(item["b"])}))
    return missing, extra


def _scan_new_damage(
    submission: NetlistGraph, answer: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Differences from the healthy circuit that no recorded fault explains.

    The paper's own faults are subtracted first, so an unrepaired fault is reported by its own
    verdict rather than double-counted as fresh damage.  What remains is a defect the student
    introduced while repairing.
    """
    healthy = _healthy_graph(answer)
    explained_missing, explained_extra = _explained_pairs(answer)
    connectivity = compare_pin_net_pairs(submission, healthy, compare_components=False)
    damage: list[dict[str, Any]] = []

    for conn in connectivity.missing_connections:
        pair = frozenset({str(conn.a), str(conn.b)})
        if pair in explained_missing:
            continue
        damage.append(
            {
                "kind": "missing_connection",
                "a": str(conn.a),
                "b": str(conn.b),
                "net": conn.net,
                "message": f"{conn.a} and {conn.b} should still be connected but are not",
            }
        )
    for conn in connectivity.extra_connections:
        pair = frozenset({str(conn.a), str(conn.b)})
        if pair in explained_extra:
            continue
        damage.append(
            {
                "kind": "extra_connection",
                "a": str(conn.a),
                "b": str(conn.b),
                "net": conn.net,
                "message": f"{conn.a} and {conn.b} are shorted together but must not be",
            }
        )

    # Values are compared only for parts the key records, because the canonical dump carries no
    # editor property table (and property-table noise is not damage).
    for designator, expected in healthy.components.items():
        if expected.value is None:
            continue
        actual = submission.components.get(designator)
        if actual is None:
            continue
        if _value_family(expected.value) != _value_family(actual.value):
            if designator in _keyed_value_designators(answer):
                # Belongs to a value fault; that fault's own verdict reports it.
                continue
            damage.append(
                {
                    "kind": "wrong_value",
                    "designator": designator,
                    "expected": expected.value,
                    "actual": actual.value,
                    "message": f"{designator} is {actual.value} but the circuit needs {expected.value}",
                }
            )
    return damage


def _value_family(value: Any) -> tuple[str, str] | None:
    """Normalise a component value to ``(kind, canonical)`` so text formatting is not damage."""
    text = "" if value is None else str(value).strip()
    if not text:
        return None
    ohms = parse_ohms(text)
    if ohms is not None:
        return ("resistance", format_ohms(ohms))
    farads = parse_farads(text)
    if farads is not None:
        return ("capacitance", f"{farads:.12g}")
    return ("text", text)


def _keyed_value_designators(answer: Mapping[str, Any]) -> set[str]:
    out: set[str] = set()
    for standard in answer.get("standard_answers", []):
        out.update(str(designator).upper() for designator in (standard.get("value_tolerance") or {}))
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def grade_netlist(
    submission: NetlistGraph | Mapping[str, Any] | str | Path,
    answer_key: str | Path | Mapping[str, Any],
    *,
    cli: EdaCliClient | None = None,
) -> GradeReport:
    """Grade a submission against an answer key."""
    answer = load_answer_key(answer_key)
    graph = load_submission(submission, cli=cli)
    graph, obfuscation = translate_submission(graph, answer)
    report = _grade_graph(graph, answer)
    report.metadata["obfuscation"] = obfuscation
    return report


def grade_submission(
    submission: str | Path | NetlistGraph | Mapping[str, Any],
    answer_key: str | Path | Mapping[str, Any],
    *,
    cli: EdaCliClient | None = None,
) -> GradeReport:
    """Grade a named submission and record where it came from."""
    answer = load_answer_key(answer_key)
    graph = load_submission(submission, cli=cli)
    graph, obfuscation = translate_submission(graph, answer)
    report = _grade_graph(graph, answer)
    report.metadata["submission"] = (
        "<in-memory netlist>"
        if isinstance(submission, (NetlistGraph, Mapping))
        else str(submission)
    )
    report.metadata["obfuscation"] = obfuscation
    return report


def _grade_graph(submission: NetlistGraph, answer: Mapping[str, Any]) -> GradeReport:
    structure_ok = _structure_ok(submission, answer)
    max_score = float(answer.get("total_weight") or 0.0)
    if max_score <= 0:
        max_score = sum(float(s.get("weight") or 0.0) for s in answer["standard_answers"])

    verdicts: list[FaultVerdict] = []
    for standard in answer.get("standard_answers", []):
        weight = float(standard.get("weight") or 0.0)
        connectivity_ok, unresolved, conn_checks = _check_connectivity(submission, answer, standard)
        parameters_ok, value_unresolved, value_checks = _check_parameters(submission, standard)
        unresolved_all = [*unresolved, *value_unresolved]
        both_ok = connectivity_ok and parameters_ok
        equivalent = bool(both_ok) and _is_equivalent(submission, standard, answer)

        if not structure_ok:
            status = STATUS_STRUCTURE_BROKEN
            earned = 0.0
            detail = (
                f"{standard.get('title')}: the paper's component set or pin sets were modified, "
                f"so it cannot be graded as a repair"
            )
        elif both_ok:
            status = STATUS_FIXED
            earned = weight
            detail = (
                f"repaired: {standard.get('title')} — "
                f"{'equivalent' if equivalent else 'standard'} repair accepted"
            )
        elif connectivity_ok or parameters_ok:
            status = STATUS_PARTIAL
            earned = 0.0
            detail = (
                f"incomplete: {standard.get('title')} — "
                + (
                    "the connections are right but the parameter is still out of band"
                    if connectivity_ok
                    else "the parameter is right but the connections are still broken"
                )
            )
        else:
            status = STATUS_UNFIXED
            earned = 0.0
            detail = f"not repaired: {standard.get('title')}"

        verdicts.append(
            FaultVerdict(
                fault_id=str(standard.get("fault_id")),
                title=str(standard.get("title")),
                category=str(standard.get("category")),
                weight=weight,
                status=status,
                earned=earned,
                connectivity_ok=connectivity_ok,
                parameters_ok=parameters_ok,
                unresolved=unresolved_all,
                detail=detail,
                equivalent_repair=equivalent,
                checks={
                    "connectivity": conn_checks,
                    "parameters": value_checks,
                },
            )
        )

    earned_total = sum(verdict.earned for verdict in verdicts)
    damage = _scan_new_damage(submission, answer) if structure_ok else []
    damage_penalty = 0.0
    if damage:
        damage_penalty = min(
            max_score,
            max(MIN_DAMAGE_PENALTY, DAMAGE_PENALTY_FRACTION * max_score) * len(damage),
        )
    score = max(0.0, earned_total - damage_penalty)
    passed = score >= max_score - 1e-9

    return GradeReport(
        score=round(score, 6),
        max_score=round(max_score, 6),
        passed=passed,
        verdicts=verdicts,
        new_damage=damage,
        structure_ok=structure_ok,
        summary=_summarise(verdicts, damage, score, max_score, structure_ok),
        metadata={
            "earned_before_penalty": round(earned_total, 6),
            "damage_penalty": round(damage_penalty, 6),
            "unrepaired_fault_ids": [
                verdict.fault_id for verdict in verdicts if not verdict.full_credit
            ],
            "equivalent_repair_fault_ids": [
                verdict.fault_id for verdict in verdicts if verdict.equivalent_repair
            ],
        },
    )


def _summarise(
    verdicts: Sequence[FaultVerdict],
    damage: Sequence[Mapping[str, Any]],
    score: float,
    max_score: float,
    structure_ok: bool,
) -> str:
    parts = [f"score {score:.1f}/{max_score:.1f}"]
    fixed = [v.fault_id for v in verdicts if v.status == STATUS_FIXED]
    partial = [v.fault_id for v in verdicts if v.status == STATUS_PARTIAL]
    unfixed = [v.fault_id for v in verdicts if v.status == STATUS_UNFIXED]
    if fixed:
        parts.append(f"fixed: {', '.join(fixed)}")
    if partial:
        parts.append(f"partial: {', '.join(partial)}")
    if unfixed:
        parts.append(f"unfixed: {', '.join(unfixed)}")
    if damage:
        kinds = sorted({str(item.get('kind')) for item in damage})
        parts.append(f"new defects ({len(damage)}: {', '.join(kinds)})")
    if not structure_ok:
        parts.append("component/pin structure modified")
    return "; ".join(parts)
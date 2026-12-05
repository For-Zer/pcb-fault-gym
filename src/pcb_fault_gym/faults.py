"""Stealth fault library: a plugin base class, declarative edit operations, and the first
three high-concealment faults.

Design contract
---------------
A fault is *not* a script that pokes the editor.  It is **pure planning**: given a healthy
:class:`eda_core.netlist.NetlistGraph`, an injector returns a list of
:class:`SchematicOp` values — plain, JSON-serialisable declarations of what to change.  The
builder (:mod:`pcb_fault_gym.exam_builder`) is the only component that talks to the EDA
editor, and it executes those ops through the verified API surface.

That split buys three things a training gym needs:

1. **Faults are testable without the editor.**  A plugin's plan, targets and quantitative
   impact model are unit-tested against a captured real netlist, so a bad fault definition
   is caught before it ever touches a project file.
2. **Faults are auditable.**  The exam's answer key stores the exact op list, which doubles
   as the "how to undo" recipe and as the anti-cheat explanation.
3. **The library is open for extension.**  :data:`FAULT_REGISTRY` plus
   :func:`register_fault` / :func:`load_plugin_modules` let a later batch of faults ship as
   separate modules (or entry points) without touching the builder or the grader.

Concealment, measured not asserted
----------------------------------
Every injector states how it expects to hide from the editor's own checks.  The builder then
*measures* the ERC violation multiset before and after injection and records whether the
fault was invisible (see :class:`FaultEvidence`).  A fault that does not survive that
measurement fails the exam build instead of quietly degrading the exercise.

Grounded in JLCEDA Pro 4.1.126
------------------------------
The op vocabulary matches what the installed client was measured to support:

* ``SetComponentProperty`` / ``SetComponentRotation`` → ``sch_SourcePrimitiveComponent.update``.
  ``properties`` is a whole-table write, so reserved internal keys are filtered out first and
  the builder asserts the resulting netlist differs *only* in the value or the pins.
* ``SetPinNet`` / ``RenameNet`` → ``sch_PrimitiveWire.modify({net})`` on the canvas wire group
  that carries the net.  The editor tracks connectivity per *wire group*, so renaming a
  subset of a net's groups splits the net; that is the mechanism behind the hidden-open fault
  and was verified to leave ERC byte-identical.
* ``RemovePinWire`` → ``sch_SourcePrimitiveWire.remove`` (leaves the pin floating: ERC-visible,
  so it is an *option* for a deliberately loud variant, off by default).
* ``AddWire`` → ``sch_SourcePrimitiveWire.add``.

Every op is addressed semantically (by designator / pin / net name), never by primitive id,
so a plan keeps working across a fresh copy of the board and across anti-copy variants that
renumber designators.
"""

from __future__ import annotations

import importlib
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Iterable, Mapping, Sequence

from eda_core.netlist import ComponentInfo, NetlistGraph, PinRef

__all__ = [
    "SchematicOp",
    "SetComponentProperty",
    "SetComponentRotation",
    "SetPinNet",
    "RemovePinWire",
    "AddWire",
    "RenameNet",
    "RenameDesignator",
    "OP_TYPES",
    "op_from_dict",
    "FaultInjector",
    "FaultTargetError",
    "FaultEvidence",
    "TimingResistorTamper",
    "PolarityReversal",
    "HiddenNodeSplit",
    "FAULT_REGISTRY",
    "FAULT_ID_PREFIX",
    "PLAYBOOK",
    "register_fault",
    "get_injector",
    "list_faults",
    "load_plugin_modules",
    "build_perturbation_ops",
    "parse_engineering_value",
    "parse_ohms",
    "parse_farads",
    "format_ohms",
    "format_farads",
    "timing_branch_metrics",
    "resistor_current",
]

#: Fault identifiers carry a prefix so an answer key never collides with a designator or a
#: net name when someone greps the JSON.
FAULT_ID_PREFIX = "PFG-"


# ---------------------------------------------------------------------------
# Engineering value parsing (JLCEDA stores human strings such as "100kΩ" / "1uF")
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"^\s*(?P<num>[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
_SCALE: dict[str, float] = {
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "µ": 1e-6,  # micro sign
    "μ": 1e-6,  # greek mu
    "m": 1e-3,
    "": 1.0,
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "G": 1e9,
}
#: RKM notation ("4M7", "4k7", "R47") packs the decimal point into the multiplier position.
_RKM_RE = re.compile(r"^(?P<prefix>[pnuµmkKMGR])(?P<digits>\d+)$")
_OHM_WORDS = ("Ω", "ohm", "OHM", "Ohm", "OHMS", "R")


def _apply_prefix(prefix: str, number: float) -> float | None:
    if prefix not in _SCALE:
        return None
    return number * _SCALE[prefix]


def parse_engineering_value(text: Any) -> float | None:
    """Parse an EDA value string into a base-SI number.

    Handles the shapes JLCEDA actually stores — ``"100kΩ"``, ``"1.2kΩ"``, ``"0.1Ω"``,
    ``"4M7"`` (RKM), ``"10nF"``, ``"1uF"``, ``"4.7uF"``, ``"100 pF"`` — plus bare numbers.
    Tolerances live in separate properties, so decoration around the value is ignored.
    Returns ``None`` when nothing numeric can be read.
    """
    if text is None:
        return None
    raw = str(text).strip().replace(" ", "").replace("\u2009", "")
    if not raw:
        return None
    match = _NUM_RE.match(raw)
    if not match:
        return None
    number = float(match.group("num"))
    rest = raw[match.end():]
    if not rest:
        return number
    # Strip a trailing unit word ("Ω", "ohm", "F" ...) to isolate the prefix.
    for unit in ("OHMS", "ohms", "Ohm", "ohm", "OHM", "Ω"):
        if rest.endswith(unit):
            return _apply_prefix(rest[: -len(unit)], number)
    if rest.endswith("F"):
        return _apply_prefix(rest[:-1], number)
    if rest.endswith("R"):
        return _apply_prefix(rest[:-1], number)
    # RKM: "4M7" == 4.7 MΩ, "2k2" == 2.2 kΩ, "R47" == 0.47 Ω.  The prefix sits *between* the
    # integer and fractional digit, which is why this cannot be read as "47 * 1e6".
    rkm = _RKM_RE.match(rest)
    if rkm and len(rkm.group("digits")) == 1:
        combined = f"{int(number)}.{rkm.group('digits')}"
        return _apply_prefix(rkm.group("prefix"), float(combined))
    if rest.startswith("R") and len(rest) == 2 and rest[1].isdigit():
        return float(f"0.{rest[1]}")
    # Bare prefix: "100k", "1m"
    if rest in _SCALE:
        return _apply_prefix(rest, number)
    return None


def parse_ohms(text: Any) -> float | None:
    """Resistance in ohms, or ``None`` if ``text`` is not a resistance value."""
    if text is None:
        return None
    raw = str(text).strip()
    if not raw:
        return None
    # Capacitors also parse through the generic path ("10nF" -> 1e-08), so insist on an ohm
    # marker (Ω / ohm / R) or a bare-number/RKM form before accepting the value.
    has_ohm_marker = any(word in raw for word in _OHM_WORDS)
    if re.search(r"F$", raw.replace(" ", "")):
        return None
    parsed = parse_engineering_value(raw)
    if parsed is None:
        return None
    if has_ohm_marker:
        return parsed
    if re.fullmatch(r"\s*[+-]?\d+(?:\.\d+)?\s*(?:[pnuµmkKMG][0-9]{0,1})?\s*", raw):
        return parsed
    if _RKM_RE.match(raw.replace(" ", "")):
        return parsed
    return None


def parse_farads(text: Any) -> float | None:
    """Capacitance in farads, or ``None`` if ``text`` is not a capacitance value."""
    if text is None:
        return None
    raw = str(text).strip().replace(" ", "")
    if not raw:
        return None
    if not raw.upper().endswith("F"):
        return None
    parsed = parse_engineering_value(raw)
    if parsed is None:
        return None
    # 1e-3..1e3 F is outside any real capacitor on such a board.
    return parsed if parsed < 1.0 else None


def _trim(value: float) -> str:
    return f"{value:.6g}"


def format_ohms(value: float) -> str:
    """Render an ohm value the way the EDA library prints it (``1.2kΩ``)."""
    for suffix, scale in (("MΩ", 1e6), ("kΩ", 1e3)):
        if abs(value) >= scale:
            return f"{_trim(value / scale)}{suffix}"
    return f"{_trim(value)}Ω"


def format_farads(value: float) -> str:
    """Render a farad value the way the EDA library prints it (``100nF``)."""
    for suffix, scale in (("uF", 1e-6), ("nF", 1e-9), ("pF", 1e-12)):
        if abs(value) >= scale:
            return f"{_trim(value / scale)}{suffix}"
    return f"{_trim(value)}F"


# ---------------------------------------------------------------------------
# Declarative edit operations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SchematicOp:
    """One declarative schematic edit.

    Ops are addressed by *business identity* (designator, pin number, net name) so the same
    plan replays on a freshly copied project and on a variant whose designators were
    shuffled.  Each concrete op declares a ``kind`` used as the JSON discriminator and the
    builder's dispatch key.
    """

    kind: ClassVar[str] = ""

    def to_dict(self) -> dict[str, Any]:  # pragma: no cover - every subclass implements
        raise NotImplementedError

    def describe(self) -> str:  # pragma: no cover - every subclass implements
        raise NotImplementedError


@dataclass(frozen=True)
class SetComponentProperty(SchematicOp):
    """Overwrite business properties of a placed component.

    The resistor-tamper family only changes the ``Value`` string, so netlist connectivity —
    and therefore ERC — stays byte-identical.
    """

    designator: str
    properties: Mapping[str, str]
    kind: ClassVar[str] = "setComponentProperty"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "designator": self.designator,
            "properties": dict(self.properties),
        }

    def describe(self) -> str:
        body = ", ".join(f"{key}={value!r}" for key, value in sorted(self.properties.items()))
        return f"set {self.designator} properties: {body}"


@dataclass(frozen=True)
class ReplaceComponent(SchematicOp):
    """Swap a placed component for a genuinely different part from the same library.

    This is the honest way to inject a wrong-value fault.  Editing only the ``Value`` text
    leaves the symbol/library binding inconsistent, and the editor's ERC reports it as
    ``ATTRMATCHCODE`` (measured: writing ``Value`` directly raises exactly that warning, naming
    the component).  Replacing the part instead swaps the device properly — connectivity,
    symbol binding and library reference all stay consistent — and the ERC multiset is
    identical to the healthy board (also measured).

    ``device_name`` is the library device name (``"0402WGF2203TCE"``); the executor resolves it
    inside the *same library the current part comes from*, so nothing is hardcoded globally.
    """

    designator: str
    device_name: str
    expected_value: str
    kind: ClassVar[str] = "replaceComponent"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "designator": self.designator,
            "device_name": self.device_name,
            "expected_value": self.expected_value,
        }

    def describe(self) -> str:
        return (
            f"replace {self.designator} with library device {self.device_name!r} "
            f"(value becomes {self.expected_value!r})"
        )


@dataclass(frozen=True)
class SetComponentRotation(SchematicOp):
    """Rotate a placed component.

    For a two-pin polarised part this swaps which net each pin lands on, which is exactly how
    a reversed LED/diode manifests in a netlist — verified on 4.1.126: rotating ``D2`` 0°→180°
    moved ``D2.1`` from ``SYS`` to ``LEDN`` and ``D2.2`` the other way, ERC unchanged.
    """

    designator: str
    rotation: float
    kind: ClassVar[str] = "setComponentRotation"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "designator": self.designator, "rotation": self.rotation}

    def describe(self) -> str:
        return f"set {self.designator} rotation to {self.rotation:g}°"


@dataclass(frozen=True)
class SetPinNet(SchematicOp):
    """Rename the wire group carrying the stub attached to one pin.

    The editor tracks connectivity per wire group, so renaming the group at a pin is what
    moves that pin onto a different net.  This is the primitive behind both the hidden-open
    fault (rename a subset of a net's groups away) and its repair (rename them back).
    Verified: renaming the two ``THR`` stubs to ``THR_SPLIT`` split the five-pin timing node
    into ``THR{3}`` + ``THR_SPLIT{2}`` with ERC identical.
    """

    designator: str
    pin: str
    net: str
    kind: ClassVar[str] = "setPinNet"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "designator": self.designator, "pin": self.pin, "net": self.net}

    def describe(self) -> str:
        return f"rename the wire at {self.designator}.{self.pin} to net {self.net!r}"


@dataclass(frozen=True)
class RemovePinWire(SchematicOp):
    """Delete the wire stub attached to one pin, leaving that pin floating.

    This one *is* ERC-visible (``CHECKFLOATPIN``), which is why the stealth library never puts
    it on a paper by default: it exists for a deliberately loud practice variant.
    """

    designator: str
    pin: str
    kind: ClassVar[str] = "removePinWire"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "designator": self.designator, "pin": self.pin}

    def describe(self) -> str:
        return f"remove the wire stub at {self.designator}.{self.pin}"


@dataclass(frozen=True)
class AddWire(SchematicOp):
    """Draw one horizontal/vertical wire segment carrying ``net``.

    ``line`` is ``(x1, y1, x2, y2)`` in schematic source units (the coordinate space the
    editor reports for pins).  Used for repairs that reconnect a cut stub.
    """

    line: tuple[float, float, float, float]
    net: str
    kind: ClassVar[str] = "addWire"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "line": list(self.line), "net": self.net}

    def describe(self) -> str:
        x1, y1, x2, y2 = self.line
        return f"draw wire ({x1:g},{y1:g})→({x2:g},{y2:g}) on net {self.net!r}"


@dataclass(frozen=True)
class RenameNet(SchematicOp):
    """Rename *every* wire group belonging to one net.

    Part of the anti-copy perturbation hook: a generated paper can carry different net labels
    from the upstream project and from another paper.  Grading ignores net names, so this can
    never change a score — it only removes the "diff against the original" shortcut.
    """

    source: str
    target: str
    kind: ClassVar[str] = "renameNet"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "source": self.source, "target": self.target}

    def describe(self) -> str:
        return f"rename net {self.source!r} to {self.target!r}"


@dataclass(frozen=True)
class RenameDesignator(SchematicOp):
    """Renumber a component.

    The other half of the anti-copy perturbation hook.  Verified on 4.1.126
    (``R1``→``R100``→``R1`` round-trips cleanly and the netlist follows immediately).
    """

    source: str
    target: str
    kind: ClassVar[str] = "renameDesignator"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "source": self.source, "target": self.target}

    def describe(self) -> str:
        return f"renumber {self.source} to {self.target}"


OP_TYPES: dict[str, type[SchematicOp]] = {
    cls.kind: cls
    for cls in (
        ReplaceComponent,
        SetComponentProperty,
        SetComponentRotation,
        SetPinNet,
        RemovePinWire,
        AddWire,
        RenameNet,
        RenameDesignator,
    )
}


def op_from_dict(payload: Mapping[str, Any]) -> SchematicOp:
    """Rebuild an op from its JSON form (answer keys round-trip through JSON)."""
    cls = OP_TYPES.get(str(payload.get("kind")))
    if cls is None:
        raise ValueError(
            f"unknown schematic op kind {payload.get('kind')!r}; known: {sorted(OP_TYPES)}"
        )
    fields = {key: value for key, value in payload.items() if key != "kind"}
    if cls is AddWire:
        fields["line"] = tuple(float(part) for part in fields["line"])
    elif cls is SetComponentProperty:
        fields["properties"] = dict(fields["properties"])
    return cls(**fields)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------


@dataclass
class FaultEvidence:
    """Everything the builder measured about one injected fault.

    ``delta`` is derived by diffing the healthy and injected netlists, so it doubles as the
    machine-checkable proof of the fault and as the grader's attribution table.
    """

    fault_id: str
    category: str
    title: str
    weight: float
    symptom: str = ""
    concealment: str = ""
    ops: list[dict[str, Any]] = field(default_factory=list)
    missing_connections: list[dict[str, str]] = field(default_factory=list)
    extra_connections: list[dict[str, str]] = field(default_factory=list)
    value_changes: list[dict[str, Any]] = field(default_factory=list)
    component_changes: list[dict[str, Any]] = field(default_factory=list)
    impact: dict[str, Any] = field(default_factory=dict)
    stealth: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def visible_to_erc(self) -> bool:
        return bool(self.stealth.get("visible_to_erc"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_id": self.fault_id,
            "category": self.category,
            "title": self.title,
            "weight": self.weight,
            "symptom": self.symptom,
            "concealment": self.concealment,
            "ops": list(self.ops),
            "delta": {
                "missing_connections": list(self.missing_connections),
                "extra_connections": list(self.extra_connections),
                "value_changes": list(self.value_changes),
                "component_changes": list(self.component_changes),
            },
            "impact": dict(self.impact),
            "stealth": dict(self.stealth),
            "notes": list(self.notes),
        }


class FaultTargetError(ValueError):
    """Raised when the board does not offer the components/connections a fault needs.

    Fail-fast beats silently injecting a mangled fault: a paper whose defect is not the
    intended one would be ungradeable.
    """


# ---------------------------------------------------------------------------
# Plugin base class
# ---------------------------------------------------------------------------


class FaultInjector(ABC):
    """Base class for every fault plugin.

    Subclasses declare identity as class attributes and implement :meth:`plan`.  ``plan``
    must be pure (no I/O) and must raise :class:`FaultTargetError` when the healthy netlist
    does not provide the structure the fault needs.
    """

    fault_id: ClassVar[str] = ""
    category: ClassVar[str] = ""
    title: ClassVar[str] = ""
    #: Points this fault is worth on a 100-point paper.
    weight: ClassVar[float] = 0.0
    #: Student-facing symptom wording (never the answer).
    symptom: ClassVar[str] = ""
    #: How this fault hides from the editor's own checks.
    concealment: ClassVar[str] = ""

    def __init__(self, **params: Any) -> None:
        self.params: dict[str, Any] = dict(params)

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"{type(self).__name__}({self.params!r})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_id": self.fault_id,
            "category": self.category,
            "title": self.title,
            "weight": self.weight,
            "symptom": self.symptom,
            "concealment": self.concealment,
            "params": dict(self.params),
        }

    # -- planning ---------------------------------------------------------
    @abstractmethod
    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        """Return the edits that turn ``board`` (healthy) into this fault's exam paper."""

    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        """Quantify what the fault does to the circuit, derived from the real netlist."""
        return {}

    def validate(self, board: NetlistGraph) -> list[str]:
        """Return advisory notes; raise :class:`FaultTargetError` when unusable."""
        return []

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def require_component(board: NetlistGraph, designator: str) -> ComponentInfo:
        comp = board.components.get(designator.upper())
        if comp is None:
            raise FaultTargetError(
                f"component {designator} is not on the board (have: {sorted(board.components)})"
            )
        return comp

    @staticmethod
    def net_of(board: NetlistGraph, designator: str, pin: str) -> str | None:
        return board.net_of(PinRef(designator, pin))

    def require_net(self, board: NetlistGraph, designator: str, pin: str) -> str:
        net = self.net_of(board, designator, pin)
        if not net:
            raise FaultTargetError(f"{designator}.{pin} is on no net in the healthy board")
        return net


# ---------------------------------------------------------------------------
# Quantitative helpers derived from the real netlist
# ---------------------------------------------------------------------------


def _component_value(board: NetlistGraph, designator: str, parser, kind: str) -> float:
    comp = board.components.get(designator.upper())
    if comp is None:
        raise FaultTargetError(f"{designator} missing from the board")
    value = parser(comp.value)
    if value is None:
        raise FaultTargetError(
            f"{designator} ({comp.name!r}) has no parseable {kind} value: {comp.value!r}"
        )
    return value


def timing_branch_metrics(board: NetlistGraph, resistor: str) -> dict[str, Any]:
    """Describe the RC branch a resistor sits in, from the board's own values.

    For a resistor tying net *A* to net *B*: every capacitor with a pin on *A* is a load on
    the A side (and likewise B), so the resistor's own charging time constant on that side is
    ``R × C_side``.  Because *only R changes* in a value-tamper fault and a fixed RC network's
    period is proportional to its resistance, the oscillator period scales by exactly
    ``R_faulted / R_healthy`` and the frequency by its inverse.  Those are exact statements
    about the altered network, not curve fits.
    """
    component = board.components.get(resistor.upper())
    if component is None:
        raise FaultTargetError(f"{resistor} missing from the board")
    if len(component.pins) != 2:
        raise FaultTargetError(f"{resistor} is not a two-pin part")
    if parse_ohms(component.value) is None:
        raise FaultTargetError(
            f"{resistor} has no parseable resistance ({component.value!r}); the branch model "
            f"describes a resistor"
        )
    pins = sorted(component.pins)
    net_a = board.net_of(PinRef(resistor, pins[0]))
    net_b = board.net_of(PinRef(resistor, pins[1]))
    if not net_a or not net_b:
        raise FaultTargetError(f"{resistor} is not fully wired: {net_a!r} / {net_b!r}")

    def capacitors_on(net: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for designator in sorted(board.components):
            part = board.components[designator]
            if not (part.value or "").strip().upper().endswith("F"):
                continue
            farads = parse_farads(part.value)
            if farads is None:
                continue
            if any(board.net_of(PinRef(designator, pin)) == net for pin in part.pins):
                out.append({"designator": designator, "farads": farads, "value": part.value})
        return out

    caps_a = capacitors_on(net_a)
    caps_b = capacitors_on(net_b)
    return {
        "resistor": resistor.upper(),
        "net_a": net_a,
        "net_b": net_b,
        "capacitors_on_net_a": caps_a,
        "capacitors_on_net_b": caps_b,
        "capacitance_on_net_a_f": sum(item["farads"] for item in caps_a),
        "capacitance_on_net_b_f": sum(item["farads"] for item in caps_b),
    }


def resistor_current(
    ohms: float, *, voltage_across_v: float, forward_voltage_v: float = 0.0
) -> float:
    """Series-resistor current in amperes: ``I = (V - V_F) / R``, clamped at zero."""
    if ohms <= 0:
        raise ValueError("resistance must be positive")
    return max(0.0, (voltage_across_v - forward_voltage_v) / ohms)


def _relative_change(before: float, after: float) -> dict[str, float]:
    if before == 0:
        return {"absolute": after - before}
    return {
        "absolute": after - before,
        "relative_pct": round(100.0 * (after - before) / before, 6),
    }


# ---------------------------------------------------------------------------
# Fault 1 — timing / current-limit resistor value tamper
# ---------------------------------------------------------------------------


class TimingResistorTamper(FaultInjector):
    """Fault 1 — a timing resistor's value is quietly pushed to an E-series neighbour.

    On the 555 breathing board, ``R2`` (100 kΩ) ties the timer's TRIG/THRES node ``THR`` to
    the circuit reference ``SYS``; the timing capacitor ``C1`` (1 µF) sits on that node.  The
    injected 220 kΩ therefore stretches the node's charging time constant from 100 ms to
    220 ms: the breathing rhythm roughly halves and the on/off ratio shifts, while the board
    still breathes and every connectivity check still passes.

    Repairing it means restoring the value, or any equivalent value inside the tolerance band
    the answer key records.
    """

    fault_id = FAULT_ID_PREFIX + "R-VALUE"
    category = "value-tamper"
    title = "555 timing resistor value tampered"
    weight = 30.0
    symptom = "the breathing LED still lights but its rhythm is clearly slower and brighter"
    concealment = (
        "ERC/DRC never inspect component values; the netlist topology is untouched, so the "
        "fault is invisible to every automated check the editor runs"
    )

    #: How far (as a multiple) the injected value is pushed from the healthy one.
    DEFAULT_TAMPER_FACTOR = 2.2
    #: The real 0402 thick-film device the injected value is expected to be sourced from.  Named
    #: explicitly so the exam records *which purchased part* students would find, and so the
    #: executor can prove the replacement resolved to the intended resistance.
    DEFAULT_DEVICE_NAME = "0402WGF2203TCE"

    def __init__(
        self,
        *,
        designator: str = "R2",
        tamper_factor: float | None = None,
        keep_net: str = "SYS",
        timing_node_pin: tuple[str, str] | None = ("U2", "2"),
        device_name: str | None = None,
        tampered_value_text: str | None = None,
    ) -> None:
        self.designator = designator
        self.tamper_factor = float(
            self.DEFAULT_TAMPER_FACTOR if tamper_factor is None else tamper_factor
        )
        self.keep_net = keep_net
        self.timing_node_pin = tuple(timing_node_pin) if timing_node_pin else None
        self.device_name = device_name or self.DEFAULT_DEVICE_NAME
        self._tampered_text_override = tampered_value_text
        super().__init__(
            designator=designator,
            tamper_factor=self.tamper_factor,
            keep_net=keep_net,
            timing_node_pin=self.timing_node_pin,
            device_name=self.device_name,
            tampered_value_text=tampered_value_text,
        )

    # -- planning ---------------------------------------------------------
    def validate(self, board: NetlistGraph) -> list[str]:
        comp = self.require_component(board, self.designator)
        healthy = parse_ohms(comp.value)
        if healthy is None:
            raise FaultTargetError(
                f"{self.designator} is not a resistor with a parseable value ({comp.value!r})"
            )
        nets = {
            pin: board.net_of(PinRef(self.designator, pin)) for pin in sorted(comp.pins)
        }
        if self.keep_net and self.keep_net not in {net for net in nets.values() if net}:
            raise FaultTargetError(
                f"{self.designator} is expected to touch net {self.keep_net!r}; "
                f"its pins sit on {nets}"
            )
        notes = [
            f"{self.designator} {comp.value!r} -> swapped for {self.device_name} "
            f"(x{self.tamper_factor:g})",
            f"{self.designator} pins sit on nets {nets}",
        ]
        if self.timing_node_pin:
            designator, pin = self.timing_node_pin
            node = board.net_of(PinRef(designator, pin))
            notes.append(f"timing node observed at {designator}.{pin} = net {node!r}")
            if node not in set(nets.values()):
                raise FaultTargetError(
                    f"{designator}.{pin} is on {node!r}, which {self.designator} does not touch"
                )
        return notes

    def tampered_value(self, board: NetlistGraph) -> float:
        healthy = _component_value(board, self.designator, parse_ohms, "resistance")
        return healthy * self.tamper_factor

    def tampered_value_text(self, board: NetlistGraph) -> str:
        """The value the paper reads after the swap (the real part's printed resistance)."""
        if self._tampered_text_override:
            return self._tampered_text_override
        return format_ohms(self.tampered_value(board))

    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        """Plan a genuine part replacement, not a property edit.

        Editing the ``Value`` text alone leaves the component bound to a symbol whose library
        value disagrees with it, and the editor's ERC reports that inconsistency as
        ``ATTRMATCHCODE`` (measured on 4.1.126).  Swapping the device keeps the part internally
        consistent and the ERC multiset identical to the healthy board — which is what makes
        this fault genuinely silent to the editor's own checks.
        """
        self.validate(board)
        return [
            ReplaceComponent(
                designator=self.designator,
                device_name=self.device_name,
                expected_value=self.tampered_value_text(board),
            )
        ]

    # -- impact -----------------------------------------------------------
    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        healthy = _component_value(board, self.designator, parse_ohms, "resistance")
        tampered = self.tampered_value(board)
        branch = timing_branch_metrics(board, self.designator)
        # The tampered resistor is the branch's only changed element, and a fixed RC network's
        # period is proportional to R: period x2.2, frequency /2.2 exactly.
        ratio = tampered / healthy
        tau_a = healthy * branch["capacitance_on_net_a_f"]
        tau_b = healthy * branch["capacitance_on_net_b_f"]
        faulted_tau_a = tampered * branch["capacitance_on_net_a_f"]
        faulted_tau_b = tampered * branch["capacitance_on_net_b_f"]
        payload: dict[str, Any] = {
            "kind": "component_value",
            "designator": self.designator,
            "healthy": {"value": board.components[self.designator].value, "ohms": healthy},
            "faulted": {"value": format_ohms(tampered), "ohms": tampered},
            "value_change": _relative_change(healthy, tampered),
            "branch": branch,
            "scaling_law": (
                "the resistor is the only element that changed inside a fixed RC network, so "
                "the oscillator period scales by exactly R_faulted/R_healthy and the rate by "
                "its inverse"
            ),
            "period_scale": round(ratio, 6),
            "frequency_scale": round(1.0 / ratio, 6),
            "period_change": {
                "relative_pct": round(100.0 * (ratio - 1.0), 6),
                "note": "period grows by the resistor ratio",
            },
            "frequency_change": {"relative_pct": round(100.0 * (1.0 / ratio - 1.0), 6)},
        }
        if branch["capacitance_on_net_a_f"] or branch["capacitance_on_net_b_f"]:
            payload["rc_time_constants"] = {
                "net_a": {
                    "net": branch["net_a"],
                    "healthy_s": tau_a,
                    "faulted_s": faulted_tau_a,
                    "change": _relative_change(tau_a, faulted_tau_a),
                },
                "net_b": {
                    "net": branch["net_b"],
                    "healthy_s": tau_b,
                    "faulted_s": faulted_tau_b,
                    "change": _relative_change(tau_b, faulted_tau_b),
                },
            }
            heavier = (
                ("net_a", branch["net_a"], tau_a, faulted_tau_a, branch["capacitors_on_net_a"])
                if tau_a >= tau_b
                else ("net_b", branch["net_b"], tau_b, faulted_tau_b, branch["capacitors_on_net_b"])
            )
            _, heavy_net, heavy_tau, heavy_faulted_tau, heavy_caps = heavier
            cap_names = ", ".join(cap["designator"] for cap in heavy_caps) or "(none)"
            payload["observable"] = (
                f"{self.designator}: {format_ohms(healthy)} -> {format_ohms(tampered)} "
                f"({payload['value_change']['relative_pct']:+.1f}%) stretches the "
                f"{heavy_net} RC time constant across {cap_names} from "
                f"{heavy_tau * 1e3:.1f} ms to {heavy_faulted_tau * 1e3:.1f} ms; the breathing "
                f"period scales by x{ratio:.2f} and the breathing rate by x{1.0 / ratio:.2f} "
                f"({payload['frequency_change']['relative_pct']:+.1f}%)"
            )
        else:
            payload["observable"] = (
                f"{self.designator}: {format_ohms(healthy)} -> {format_ohms(tampered)} "
                f"({payload['value_change']['relative_pct']:+.1f}%) directly limits the branch "
                f"current by x{1.0 / ratio:.2f}"
            )
        if self.timing_node_pin:
            payload["timing_node"] = {
                "designator": self.timing_node_pin[0],
                "pin": self.timing_node_pin[1],
                "net": board.net_of(PinRef(*self.timing_node_pin)),
            }
        return payload


# ---------------------------------------------------------------------------
# Fault 2 — polarised part reversed
# ---------------------------------------------------------------------------


class PolarityReversal(FaultInjector):
    """Fault 2 — a polarised LED/diode is left in the wrong orientation.

    On this board ``D2`` is the breathing indicator: anode on ``LEDN`` (which is driven through
    ``R1`` from the 555's ``OUT``), cathode on ``SYS``.  Rotating it 180° swaps those two
    connections inside the netlist — both pins stay on valid nets, so nothing floats, every
    wire stays named and the ERC rule multiset is unchanged.  Physically the LED is now
    reverse-biased, so it never conducts and the indicator is dark.

    Two independent repairs are accepted: rotate the part back, *or* swap the two net
    assignments of its pins.  Both land on the same pin→net relation, which is what the
    netlist-connectivity grader checks.
    """

    fault_id = FAULT_ID_PREFIX + "POLARITY"
    category = "polarity"
    title = "Polarised LED inserted the wrong way round"
    weight = 30.0
    symptom = (
        "the breathing indicator never lights while the 555 keeps driving the node it is "
        "wired to — the part is dark in every state"
    )
    concealment = (
        "reversing a two-pin part keeps both pins attached to valid nets, so ERC sees a "
        "perfectly wired component; only the pin-to-net assignment inside the symbol changes"
    )

    #: Nominal forward voltage for the LED current proof (datasheet band 1.6–2.6 V for the
    #: NCD0805R1 on this board; 2.0 V is the documented midpoint).
    DEFAULT_FORWARD_VOLTAGE = 2.0
    #: Series resistor that limits the indicator current on this board.
    DEFAULT_LIMIT_RESISTOR = "R1"

    def __init__(
        self,
        *,
        designator: str = "D2",
        healthy_rotation: float = 0.0,
        faulted_rotation: float = 180.0,
        current_limit_resistor: str | None = DEFAULT_LIMIT_RESISTOR,
        forward_voltage_v: float | None = None,
        supply_voltage_v: float = 5.0,
        supply_assumed_from: str = "USB VBUS nominal 5 V (board has no voltage metadata)",
    ) -> None:
        self.designator = designator
        self.healthy_rotation = float(healthy_rotation)
        self.faulted_rotation = float(faulted_rotation)
        self.current_limit_resistor = current_limit_resistor
        self.forward_voltage_v = float(
            self.DEFAULT_FORWARD_VOLTAGE if forward_voltage_v is None else forward_voltage_v
        )
        self.supply_voltage_v = float(supply_voltage_v)
        self.supply_assumed_from = supply_assumed_from
        super().__init__(
            designator=designator,
            healthy_rotation=self.healthy_rotation,
            faulted_rotation=self.faulted_rotation,
            current_limit_resistor=current_limit_resistor,
            forward_voltage_v=self.forward_voltage_v,
            supply_voltage_v=self.supply_voltage_v,
            supply_assumed_from=self.supply_assumed_from,
        )

    def validate(self, board: NetlistGraph) -> list[str]:
        comp = self.require_component(board, self.designator)
        if len(comp.pins) != 2:
            raise FaultTargetError(
                f"{self.designator} has {len(comp.pins)} pins; polarity reversal needs a "
                f"two-pin part"
            )
        nets = {pin: board.net_of(PinRef(self.designator, pin)) for pin in sorted(comp.pins)}
        if not all(nets.values()):
            raise FaultTargetError(f"{self.designator} is not fully wired: {nets}")
        if len(set(nets.values())) != 2:
            raise FaultTargetError(
                f"{self.designator} has both pins on one net ({nets}); reversing it would be a "
                f"no-op"
            )
        return [
            f"{self.designator} healthy rotation {self.healthy_rotation:g}°, pins on "
            f"{', '.join(f'{pin}->{net}' for pin, net in nets.items())}"
        ]

    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        self.validate(board)
        return [SetComponentRotation(designator=self.designator, rotation=self.faulted_rotation)]

    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        comp = self.require_component(board, self.designator)
        pins = sorted(comp.pins)
        before = {pin: board.net_of(PinRef(self.designator, pin)) for pin in pins}
        after = {pins[0]: before[pins[1]], pins[1]: before[pins[0]]}
        payload: dict[str, Any] = {
            "kind": "pin_swap",
            "designator": self.designator,
            "pin_net_healthy": before,
            "pin_net_faulted": after,
            "netlist_change_proof": [
                f"{self.designator}.{pin}: {before[pin]} -> {after[pin]}" for pin in pins
            ],
        }
        if self.current_limit_resistor:
            resistor = board.components.get(self.current_limit_resistor.upper())
            limit_ohms = parse_ohms(resistor.value) if resistor else None
            if limit_ohms:
                forward_a = resistor_current(
                    limit_ohms,
                    voltage_across_v=self.supply_voltage_v,
                    forward_voltage_v=self.forward_voltage_v,
                )
                payload["current"] = {
                    "limit_resistor": self.current_limit_resistor,
                    "limit_ohms": limit_ohms,
                    "series_loop": (
                        f"{self.current_limit_resistor} {format_ohms(limit_ohms)} in series "
                        f"with {self.designator}"
                    ),
                    "assumed_supply_v": self.supply_voltage_v,
                    "assumption": self.supply_assumed_from,
                    "assumed_forward_v": self.forward_voltage_v,
                    "healthy_forward_current_ma": round(1000.0 * forward_a, 6),
                    "formula": "I_F = (V_supply - V_F) / R_limit",
                    "faulted_forward_current_ma": 0.0,
                    "faulted_state": "reverse-biased: diode blocks, I_F ~ 0 (leakage only)",
                    "current_change_pct": -100.0,
                }
                payload["observable"] = (
                    f"forward current drops from {1000.0 * forward_a:.2f} mA to ~0 mA: the "
                    f"indicator goes dark while the rest of the circuit keeps working"
                )
        payload.setdefault("observable", "the part is reverse-biased and never conducts")
        return payload


# ---------------------------------------------------------------------------
# Fault 3 — hidden split of a critical timing node
# ---------------------------------------------------------------------------


class HiddenNodeSplit(FaultInjector):
    """Fault 3 — a critical node is silently split into two look-alike sub-nets.

    Two wire groups of one net are renamed to a plausible sibling name (``THR`` →
    ``THR_SPLIT``).  The original net keeps its name and most of its members, and the new
    sub-net is still a valid multi-pin net, therefore:

    * no pin is left floating, so ``CHECKFLOATPIN`` stays silent;
    * every wire still belongs to a named net, so ``NETOBJECTONGRID``/``SHOWDANDLING``
      counts do not move;
    * the ERC violation multiset is **identical to the healthy board** (measured by the
      builder, recorded in the answer key).

    What actually breaks is connectivity: the timer's TRIG pin stops sharing a node with the
    timing capacitor, so the oscillator stops and the breathing function dies.  The fault is
    provable only from the netlist — which is exactly the skill the gym trains.
    """

    fault_id = FAULT_ID_PREFIX + "OPEN-NODE"
    category = "open"
    title = "Hidden break in a critical timing node"
    weight = 40.0
    symptom = (
        "the board powers up and charging works, but the breathing function is dead — the "
        "LED is fully on or fully off and never oscillates"
    )
    concealment = (
        "the split sub-net keeps a valid name and multiple pins, so no pin floats: the ERC "
        "rule multiset is identical to the healthy board"
    )

    #: Pin stubs that carry the split.  Each must be the only wire leaving that pin, so the
    #: rename moves exactly one stub per op.
    DEFAULT_SPLITTERS: tuple[tuple[str, str], ...] = (("U2", "2"), ("R3", "1"))

    def __init__(
        self,
        *,
        node: str = "THR",
        split_name: str = "THR_SPLIT",
        splitters: Sequence[Sequence[str]] | None = None,
    ) -> None:
        self.node = node
        self.split_name = split_name
        self.splitters = tuple(
            (str(item[0]), str(item[1]))
            for item in (splitters if splitters is not None else self.DEFAULT_SPLITTERS)
        )
        super().__init__(node=node, split_name=split_name, splitters=self.splitters)

    def validate(self, board: NetlistGraph) -> list[str]:
        if self.node not in board.nets:
            raise FaultTargetError(
                f"net {self.node!r} is not on this board (have: {sorted(board.nets)})"
            )
        if self.split_name == self.node:
            raise FaultTargetError("split name must differ from the original net name")
        for designator, pin in self.splitters:
            net = board.net_of(PinRef(designator, pin))
            if net != self.node:
                raise FaultTargetError(
                    f"{designator}.{pin} is on net {net!r}, expected {self.node!r}"
                )
        moved = {PinRef(*item) for item in self.splitters}
        remaining = set(board.pins_of_net(self.node)) - moved
        if not remaining:
            raise FaultTargetError(f"every member of {self.node!r} is a splitter; nothing stays")
        members = ", ".join(str(pin) for pin in _sorted_pins(board.pins_of_net(self.node)))
        return [
            f"net {self.node} has {len(board.pins_of_net(self.node))} pins: {members}",
            f"split carried out on stubs {[f'{d}.{p}' for d, p in self.splitters]}",
        ]

    def split_net(self, board: NetlistGraph) -> str:
        """The sub-net name that will exist after injection (documented in the key)."""
        return self.split_name

    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        self.validate(board)
        return [
            SetPinNet(designator=designator, pin=pin, net=self.split_name)
            for designator, pin in self.splitters
        ]

    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        moved = [PinRef(designator, pin) for designator, pin in self.splitters]
        stay = _sorted_pins(board.pins_of_net(self.node) - set(moved))
        lost_pairs = [f"{str(mover)} <-> {str(other)}" for mover in moved for other in stay]
        return {
            "kind": "net_split",
            "node": self.node,
            "split_name": self.split_name,
            "moved_pins": [str(pin) for pin in moved],
            "healthy_net_members": [str(pin) for pin in _sorted_pins(board.pins_of_net(self.node))],
            "faulted_net_members": {
                self.node: [str(pin) for pin in stay],
                self.split_name: [str(pin) for pin in _sorted_pins(moved)],
            },
            "connections_lost": len(lost_pairs),
            "netlist_missing_connection_proof": lost_pairs,
            "observable": (
                f"{len(moved)} pin(s) silently leave {self.node} for {self.split_name}: "
                f"{len(lost_pairs)} pin-to-pin connections disappear while ERC stays silent "
                f"(no floating pin, every wire still on a named net)"
            ),
        }


def _sorted_pins(pins: Iterable[PinRef]) -> list[PinRef]:
    """Stable, human-sensible ordering used throughout the evidence JSON."""
    return sorted(pins, key=lambda pin: (pin.designator, pin.pin))


# ---------------------------------------------------------------------------
# Registry + extension hooks
# ---------------------------------------------------------------------------

FAULT_REGISTRY: dict[str, FaultInjector] = {}


def register_fault(injector_cls: type[FaultInjector]) -> type[FaultInjector]:
    """Register an injector class under its ``fault_id`` (usable as a decorator)."""
    if not injector_cls.fault_id:
        raise ValueError(f"{injector_cls.__name__} must declare a fault_id")
    if not injector_cls.fault_id.startswith(FAULT_ID_PREFIX):
        raise ValueError(
            f"fault ids must start with {FAULT_ID_PREFIX!r} to stay greppable: "
            f"{injector_cls.fault_id!r}"
        )
    existing = FAULT_REGISTRY.get(injector_cls.fault_id)
    if existing is not None and type(existing) is not injector_cls:
        raise ValueError(
            f"fault id {injector_cls.fault_id!r} is already owned by {type(existing).__name__}"
        )
    if existing is not None and type(existing) is injector_cls:
        # Re-registering the same class is a no-op (module reloads and imports do it), but an
        # id silently changing hands would be a real bug.
        FAULT_REGISTRY[injector_cls.fault_id] = injector_cls()
        return injector_cls
    FAULT_REGISTRY[injector_cls.fault_id] = injector_cls()
    return injector_cls


def load_plugin_modules(modules: Iterable[str]) -> None:
    """Import extra fault modules so their ``register_fault`` decorators run.

    This is the extension point for growing the library past the first three faults: a later
    batch can live in its own package and be loaded by module path, with no change to the
    builder, the grader or the CLI.
    """
    for module in modules:
        importlib.import_module(module)


def get_injector(fault_id: str, **params: Any) -> FaultInjector:
    """Look up a registered fault by id and return a configured instance."""
    registered = FAULT_REGISTRY.get(fault_id)
    if registered is None:
        raise KeyError(f"unknown fault {fault_id!r}; registered: {sorted(FAULT_REGISTRY)}")
    if not params:
        return registered
    return type(registered)(**params)


def list_faults() -> list[dict[str, Any]]:
    """Describe every registered fault, sorted by id (stable for JSON output)."""
    return [FAULT_REGISTRY[fault_id].to_dict() for fault_id in sorted(FAULT_REGISTRY)]


#: The default three-fault paper.  Kept as data (not registry order) so a caller can spell out
#: which faults a paper contains, and in which order.
PLAYBOOK: tuple[str, ...] = (
    TimingResistorTamper.fault_id,
    PolarityReversal.fault_id,
    HiddenNodeSplit.fault_id,
)

#: Which op kinds only relabel the paper.  These are score-neutral by construction and are the
#: only ops the anti-copy hook may emit.
LABEL_ONLY_OP_KINDS: frozenset[str] = frozenset({"renameDesignator", "renameNet"})


# ---------------------------------------------------------------------------
# Anti-copy perturbation hook
# ---------------------------------------------------------------------------

# Anti-copy perturbation hook
# ---------------------------------------------------------------------------

#: Designator renumbering pool for anti-copy variants.
_PERTURB_DES_PREFIXES = ("A", "B", "C", "D", "E", "F", "G", "H")

#: Net renaming is deliberately *not* offered as an anti-copy perturbation.
#:
#: JLCEDA tracks connectivity per canvas **wire group**, and a group's name is the only thing that
#: joins it to another group. Renaming *every* group that carries a net is not a label operation
#: on a graph: groups that used to share a name keep sharing it (fine), but a wire group whose name
#: was the sole bridge between two halves of a net renames independently and the net fragments
#: (measured: relabelling ``THR``/``THR_C``/``SYS``/``LEDN`` on the 555 board changed 21
#: pin-pairs of connectivity). A perturbation that alters the circuit would change scores, which
#: defeats the purpose. The builder therefore only renumbers designators, which is provably
#: score-neutral (a pure bijection of component names) and was verified to leave ERC identical.


def build_perturbation_ops(
    board: NetlistGraph,
    *,
    seed: int = 0,
    designator_count: int = 2,
    exclude_designators: Sequence[str] = (),
) -> list[SchematicOp]:
    """Return anti-copy edits that change the paper's *labels* without changing its circuit.

    The gym needs one paper per student, and a student must not be able to recover the answer by
    diffing their paper against the upstream open-source project.  Renumbering a couple of
    unrelated parts makes such a diff useless, and a connectivity-based grader scores the paper
    identically — the perturbation is deliberately **score-neutral**, and the builder proves it by
    replaying the ops in memory and demanding topological equivalence.

    Selection is deterministic for a seed, so any paper can be regenerated from its seed alone.
    """
    import random

    rng = random.Random(seed)
    excluded = {str(item).upper() for item in exclude_designators}
    candidates = [
        designator
        for designator in sorted(board.components)
        if designator.upper() not in excluded
    ]
    picked = (
        rng.sample(candidates, min(designator_count, len(candidates))) if candidates else []
    )

    ops: list[SchematicOp] = []
    taken = set(board.components)
    for designator in picked:
        for offset in range(len(_PERTURB_DES_PREFIXES) * 20):
            prefix = _PERTURB_DES_PREFIXES[offset % len(_PERTURB_DES_PREFIXES)]
            candidate = f"{prefix}{seed % 90 + 100 + offset}"
            if candidate not in taken:
                taken.add(candidate)
                ops.append(RenameDesignator(source=designator, target=candidate))
                break
    return ops


# Register the shipped faults (bottom of module so the names resolve).
register_fault(TimingResistorTamper)
register_fault(PolarityReversal)
register_fault(HiddenNodeSplit)
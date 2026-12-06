"""Faults 4-12: the covert-fault batch that takes the library from 3 classes to 12.

Kept in its own module on purpose.  :mod:`pcb_fault_gym.faults` owns the op vocabulary, the base
class and the first three faults; this module is the *extension* the plugin hook was built for —
:func:`pcb_fault_gym.faults.load_plugin_modules` imports it and its ``register_fault`` decorators
populate the same registry, so neither the builder, the grader nor the CLI changes at all.

Each class here follows the same contract as the original three:

* ``fault_id`` / ``category`` / ``title`` / ``weight`` / ``symptom`` / ``concealment`` identity;
* ``DEFAULT_*`` targets that make it applicable to the reference 555 board, overridable;
* ``validate`` raising :class:`~pcb_fault_gym.faults.FaultTargetError` when a board lacks the
  structure the fault needs — that is the *applicability probe*;
* ``plan`` returning declarative ops only (never touching the editor);
* ``impact`` computing a **quantitative** statement from the board's own component values.

The quantitative statements are derived, not copied from a textbook: every formula below reads the
values out of the netlist that will actually be examined (for example the LED current model uses the
real series resistance found on the board, not an assumed one), and each records its assumption when
the board carries no supply-voltage metadata.

Concealment claims are *measured* by the exam builder, never trusted: it snapshots the ERC violation
multiset before and after injection and refuses a paper whose signature moved.  Every fault in this
module is a value / rotation / relabelling change, which is why none of them can surface as a new ERC
rule.
"""

from __future__ import annotations

from typing import Any, Sequence

from eda_core.netlist import NetlistGraph, PinRef

from .faults import (
    FAULT_ID_PREFIX,
    FaultInjector,
    FaultTargetError,
    ReplaceComponent,
    SchematicOp,
    SetPinNet,
    _sorted_pins,
    format_farads,
    format_ohms,
    parse_farads,
    parse_ohms,
    register_fault,
    resistor_current,
)

__all__ = [
    "TimingCapacitorTamper",
    "LedCurrentResistorTamper",
    "SignalPairSwap",
    "BiasResistorOpen",
    "PolarisedPartPinSwap",
    "ReferenceNetMiswire",
    "DecouplingCapMiswire",
    "TimingNetworkMismatch",
    "HiddenSignalShort",
    "COVERT_FAULTS",
    "PLAYBOOK_FULL",
    "CovertFaultLibraryError",
]


class CovertFaultLibraryError(ValueError):
    """Raised when the covert batch cannot be described consistently (a development guard)."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _net_of(board: NetlistGraph, designator: str, pin: str) -> str | None:
    return board.net_of(PinRef(designator, pin))


def _require_net(board: NetlistGraph, designator: str, pin: str, *, role: str = "pin") -> str:
    net = _net_of(board, designator, pin)
    if not net:
        raise FaultTargetError(f"{designator}.{pin} ({role}) sits on no net")
    return net


def _two_pin_nets(
    board: NetlistGraph, designator: str, *, kind: str
) -> tuple[str, str, str, str]:
    """``(pin_a, net_a, pin_b, net_b)`` for a two-pin part, or a target error."""
    comp = board.components.get(designator.upper())
    if comp is None:
        raise FaultTargetError(
            f"component {designator} is not on this board (have: {sorted(board.components)})"
        )
    pins = sorted(comp.pins)
    if len(pins) != 2:
        raise FaultTargetError(
            f"{designator} has {len(pins)} pins; {kind} needs a two-pin part"
        )
    net_a = _net_of(board, designator, pins[0])
    net_b = _net_of(board, designator, pins[1])
    if not net_a or not net_b:
        raise FaultTargetError(f"{designator} is not fully wired: {net_a!r} / {net_b!r}")
    return pins[0], net_a, pins[1], net_b


def _pct(before: float, after: float) -> float:
    if before == 0:
        return 0.0
    return round(100.0 * (after - before) / before, 6)


def _components_on_net(board: NetlistGraph, net: str, *, value_suffix: str) -> list[dict[str, Any]]:
    """Every part carrying ``value_suffix`` (``F`` for capacitors, ``Ω`` for resistors) on a net."""
    out: list[dict[str, Any]] = []
    for designator in sorted(board.components):
        part = board.components[designator]
        value = (part.value or "").strip()
        if value_suffix == "F":
            if not value.upper().endswith("F") or parse_farads(value) is None:
                continue
            magnitude = parse_farads(value)
        else:
            if parse_ohms(value) is None:
                continue
            magnitude = parse_ohms(value)
        if any(_net_of(board, designator, pin) == net for pin in part.pins):
            out.append({"designator": designator, "value": value, "magnitude": magnitude})
    return out


def _series_resistance_on_net(
    board: NetlistGraph, net: str, *, exclude: str = ""
) -> list[dict[str, Any]]:
    """Every resistor with **one** terminal on ``net``.

    A capacitor's timing constant is set by the resistance joining *its own node* to anywhere
    else — not by a resistor that happens to bridge the capacitor's two terminals (which would be
    a parallel, not a series, path).  On the 555 board ``C1`` sits across ``THR``/``THR_C`` and the
    charging resistors ``R2``/``R3`` leave ``THR`` towards ``SYS``/``DIS``; those are the parts the
    RC model must use.  Requiring a resistor to touch both of the capacitor's nets would find
    nothing at all.
    """
    out: list[dict[str, Any]] = []
    for designator in sorted(board.components):
        if designator.upper() == exclude.upper():
            continue
        part = board.components[designator]
        ohms = parse_ohms(part.value)
        if ohms is None:
            continue
        nets = {_net_of(board, designator, pin) for pin in part.pins}
        if net in nets:
            other = next(iter(nets - {net, None}), None)
            out.append(
                {
                    "designator": designator,
                    "ohms": ohms,
                    "value": part.value,
                    "other_net": other,
                }
            )
    return out


#: Supply-rail names the gym recognises when it has to assume a rail voltage.
RAIL_NAMES_VBUS = ("VBUS", "VCC", "VDD", "SYS", "PWR")


# ---------------------------------------------------------------------------
# Fault 4 — timing / filter capacitor value tampered
# ---------------------------------------------------------------------------


class TimingCapacitorTamper(FaultInjector):
    """Fault 4 — a timing capacitor is swapped for one a decade smaller.

    On the 555 board ``C1`` (1 µF) is the timing capacitor on the ``THR`` node and ``C2`` (10 nF)
    is its AC-coupled counterpart.  Replacing ``C1`` with a 0.1 µF part divides the RC time
    constant by exactly ten: the breathing period collapses to a tenth and the LED blinks instead
    of breathing.  Nothing changes electrically in the netlist, so the ERC multiset is identical.

    Repair: restore the original capacitance (or any value inside the answer key's tolerance band).
    """

    fault_id = FAULT_ID_PREFIX + "C-VALUE"
    category = "value-tamper"
    title = "Timing capacitor value replaced with a decade-smaller part"
    weight = 30.0
    symptom = (
        "the board still powers up and the LED still lights, but the breathing becomes a fast "
        "flicker (or stops entirely on boards where the timer needs the larger charge)"
    )
    concealment = (
        "ERC/DRC never inspect component values; the netlist topology is untouched, so the fault "
        "is invisible to every automated check the editor runs"
    )

    #: Timing capacitor on the reference board, and the decade shift applied to it.
    DEFAULT_DESIGNATOR = "C1"
    DEFAULT_TAMPER_FACTOR = 0.1
    #: Library device the injected capacitance is expected to resolve to.
    #:
    #: Must be the **same package** as the healthy part.  Measured: the editor rejects a replacement
    #: whose symbol outline differs by more than 5% (``REPLACE_REJECTED``, "符号外框宽度偏差超过 5%
    #: 当前 21，目标 11"), and ``C1`` is a 0402 (``C0402``) while the 0201 part first chosen for this
    #: fault was not.  ``CL05B104KO5NNNC`` is the 0402 100 nF device already on this board (``C5`` /
    #: ``C6``), so the swap is package- and symbol-compatible.
    DEFAULT_DEVICE_NAME = "CL05B104KO5NNNC"

    def __init__(
        self,
        *,
        designator: str = DEFAULT_DESIGNATOR,
        tamper_factor: float | None = None,
        device_name: str | None = None,
        tampered_value_text: str | None = None,
    ) -> None:
        self.designator = designator
        self.tamper_factor = float(
            self.DEFAULT_TAMPER_FACTOR if tamper_factor is None else tamper_factor
        )
        if self.tamper_factor <= 0:
            raise FaultTargetError("a capacitor tamper factor must be positive")
        self.device_name = device_name or self.DEFAULT_DEVICE_NAME
        self._tampered_text_override = tampered_value_text
        super().__init__(
            designator=designator,
            tamper_factor=self.tamper_factor,
            device_name=self.device_name,
            tampered_value_text=tampered_value_text,
        )

    # -- applicability ----------------------------------------------------
    def validate(self, board: NetlistGraph) -> list[str]:
        comp = self.require_component(board, self.designator)
        healthy = parse_farads(comp.value)
        if healthy is None:
            raise FaultTargetError(
                f"{self.designator} is not a capacitor with a parseable value ({comp.value!r})"
            )
        pins = sorted(comp.pins)
        if len(pins) != 2:
            raise FaultTargetError(f"{self.designator} is not a two-pin capacitor")
        nets = {pin: _net_of(board, self.designator, pin) for pin in pins}
        if not all(nets.values()):
            raise FaultTargetError(f"{self.designator} is not fully wired: {nets}")
        if len(set(nets.values())) != 2:
            raise FaultTargetError(
                f"{self.designator} has both pins on one net ({nets}); a value swap there is a "
                f"no-op"
            )
        return [
            f"{self.designator} {comp.value!r} -> {self.device_name} (x{self.tamper_factor:g})",
            f"{self.designator} pins sit on nets {nets}",
        ]

    def tampered_value(self, board: NetlistGraph) -> float:
        healthy = parse_farads(self.require_component(board, self.designator).value)
        assert healthy is not None
        return healthy * self.tamper_factor

    def tampered_value_text(self, board: NetlistGraph) -> str:
        if self._tampered_text_override:
            return self._tampered_text_override
        return format_farads(self.tampered_value(board))

    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        """Swap the device, not the text: a text-only edit leaves the symbol binding inconsistent
        and the editor reports it as ``ATTRMATCHCODE`` (measured), which would break concealment."""
        self.validate(board)
        return [
            ReplaceComponent(
                designator=self.designator,
                device_name=self.device_name,
                expected_value=self.tampered_value_text(board),
            )
        ]

    # -- quantitative impact ----------------------------------------------
    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        self.validate(board)
        healthy = parse_farads(self.require_component(board, self.designator).value)
        assert healthy is not None
        tampered = self.tampered_value(board)
        ratio = tampered / healthy
        pin_a, net_a, pin_b, net_b = _two_pin_nets(
            board, self.designator, kind="capacitor tamper"
        )
        # The timing constant is set by the resistance leaving the capacitor's own node, so the
        # relevant parts are the resistors with one terminal on either of its nets.
        resistors: list[dict[str, Any]] = []
        for net in (net_a, net_b):
            for item in _series_resistance_on_net(board, net, exclude=self.designator):
                if item["designator"] not in {entry["designator"] for entry in resistors}:
                    item["from_net"] = net
                    resistors.append(item)

        payload: dict[str, Any] = {
            "kind": "component_value",
            "component": self.designator,
            "healthy": {"value": board.components[self.designator].value, "farads": healthy},
            "faulted": {"value": format_farads(tampered), "farads": tampered},
            "value_change": {
                "absolute": tampered - healthy,
                "relative_pct": _pct(healthy, tampered),
            },
            "scaling_law": (
                "the capacitor is the only element that changed in the RC network, so the time "
                "constant tau = R*C scales by exactly C_faulted/C_healthy, the oscillator period "
                "by the same ratio, and the frequency by its inverse"
            ),
            "tau_scale": round(ratio, 6),
            "period_scale": round(ratio, 6),
            "frequency_scale": round(1.0 / ratio, 6),
            "nets": {pin_a: net_a, pin_b: net_b},
            "rc_resistors": resistors,
        }
        if resistors:
            primary = max(resistors, key=lambda item: item["ohms"])
            healthy_tau = primary["ohms"] * healthy
            faulted_tau = primary["ohms"] * tampered
            payload["rc_time_constant"] = {
                "resistor": primary["designator"],
                "resistance_ohms": primary["ohms"],
                "resistor_value": primary["value"],
                "from_net": primary.get("from_net"),
                "healthy_s": healthy_tau,
                "faulted_s": faulted_tau,
                "change_pct": _pct(healthy_tau, faulted_tau),
            }
            payload["observable"] = (
                f"{self.designator}: {board.components[self.designator].value} -> "
                f"{format_farads(tampered)} ({payload['value_change']['relative_pct']:+.1f}%); "
                f"with {primary['designator']} {primary['value']} the RC time constant across "
                f"{net_a}/{net_b} falls from {healthy_tau * 1e3:.2f} ms to "
                f"{faulted_tau * 1e3:.2f} ms, so the breathing period shrinks to "
                f"x{ratio:.2f} of its healthy value and the rate rises x{1.0 / ratio:.1f}"
            )
        else:
            payload["observable"] = (
                f"{self.designator}: {board.components[self.designator].value} -> "
                f"{format_farads(tampered)} ({payload['value_change']['relative_pct']:+.1f}%); "
                f"every RC time constant using it scales by x{ratio:.2f}"
            )
        return payload


# ---------------------------------------------------------------------------
# Fault 5 — LED current-limit resistor far too small (over-current) or far too large
# ---------------------------------------------------------------------------


class LedCurrentResistorTamper(FaultInjector):
    """Fault 5 — the indicator's current-limit resistor is replaced by a far larger part.

    ``R1`` (1 kΩ) limits the breathing LED ``D2`` from the 555's ``OUT``.  With an assumed 5 V rail
    and the LED's 2.0 V forward drop the healthy current is ``(5-2)/1000 = 3.0 mA``.  Swapping in a
    5.1 kΩ part drops it to 0.59 mA — the LED still lights, just visibly dim, which is exactly the
    kind of defect a student has to *measure* rather than spot.

    The direction is deliberate.  The over-current variant (a 100 Ω part) is more dramatic, but the
    editor rejects it: measured on 4.1.126, replacing this part with ``0402WGF1000TCE`` adds
    ``ATTRMATCHCODE`` to the ERC multiset because that device's attribute table disagrees with the
    symbol it lands on (the healthy ``0402WGF1001TCE`` carries the same latent mismatch, so the
    replacement is what surfaces it).  Every device this fault ships with is already present on the
    reference board — ``0402WGF5101TCE`` is ``R7`` — which is what keeps the ERC signature identical.

    ``tamper_factor`` still accepts a value below 1 for a caller whose board carries a part the
    editor will accept in that direction; the class does not forbid it.
    """

    fault_id = FAULT_ID_PREFIX + "LED-CURRENT"
    category = "value-tamper"
    title = "LED current-limit resistor far from its design value"
    weight = 30.0
    symptom = (
        "the indicator glows far dimmer than it should (or, in the over-current variant, far "
        "brighter and hot); the board still functions, so nothing looks broken"
    )
    concealment = (
        "a resistance change keeps every net and every wire name intact, so ERC stays silent; "
        "the wrong current is only visible as brightness and heat"
    )

    DEFAULT_DESIGNATOR = "R1"
    #: A 5.1 kΩ 0402 part: the same family as the healthy ``0402WGF1001TCE``, so the swap keeps the
    #: attribute table consistent (measured — the 100 Ω sibling does not).
    DEFAULT_TAMPER_FACTOR = 5.1
    DEFAULT_DEVICE_NAME = "0402WGF5101TCE"
    #: The LED this resistor feeds, and the supply its loop runs from.
    DEFAULT_LED = "D2"
    DEFAULT_FORWARD_VOLTAGE = 2.0
    DEFAULT_SUPPLY_VOLTAGE = 5.0
    #: 0805 chip-LED continuous rating used for the "at risk" verdict.
    DEFAULT_LED_RATING_MA = 20.0

    def __init__(
        self,
        *,
        designator: str = DEFAULT_DESIGNATOR,
        tamper_factor: float | None = None,
        device_name: str | None = None,
        led: str | None = DEFAULT_LED,
        forward_voltage_v: float | None = None,
        supply_voltage_v: float | None = None,
        led_rating_ma: float | None = None,
    ) -> None:
        self.designator = designator
        self.tamper_factor = float(
            self.DEFAULT_TAMPER_FACTOR if tamper_factor is None else tamper_factor
        )
        if self.tamper_factor <= 0:
            raise FaultTargetError("a resistor tamper factor must be positive")
        self.device_name = device_name or self.DEFAULT_DEVICE_NAME
        self.led = led
        self.forward_voltage_v = float(
            self.DEFAULT_FORWARD_VOLTAGE if forward_voltage_v is None else forward_voltage_v
        )
        self.supply_voltage_v = float(
            self.DEFAULT_SUPPLY_VOLTAGE if supply_voltage_v is None else supply_voltage_v
        )
        self.led_rating_ma = float(
            self.DEFAULT_LED_RATING_MA if led_rating_ma is None else led_rating_ma
        )
        super().__init__(
            designator=designator,
            tamper_factor=self.tamper_factor,
            device_name=self.device_name,
            led=self.led,
            forward_voltage_v=self.forward_voltage_v,
            supply_voltage_v=self.supply_voltage_v,
            led_rating_ma=self.led_rating_ma,
        )

    def validate(self, board: NetlistGraph) -> list[str]:
        comp = self.require_component(board, self.designator)
        healthy = parse_ohms(comp.value)
        if healthy is None:
            raise FaultTargetError(
                f"{self.designator} is not a resistor with a parseable value ({comp.value!r})"
            )
        _two_pin_nets(board, self.designator, kind="current-limit tamper")
        if self.led:
            self.require_component(board, self.led)
        return [
            f"{self.designator} {comp.value!r} -> {self.device_name} (x{self.tamper_factor:g})",
            f"series loop assumed: {self.supply_voltage_v:g} V rail -> {self.designator} -> "
            f"{self.led or '(LED)'} ({self.forward_voltage_v:g} V forward)",
        ]

    def tampered_value(self, board: NetlistGraph) -> float:
        healthy = parse_ohms(self.require_component(board, self.designator).value)
        assert healthy is not None
        return healthy * self.tamper_factor

    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        self.validate(board)
        return [
            ReplaceComponent(
                designator=self.designator,
                device_name=self.device_name,
                expected_value=format_ohms(self.tampered_value(board)),
            )
        ]

    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        self.validate(board)
        healthy_ohms = parse_ohms(self.require_component(board, self.designator).value)
        assert healthy_ohms is not None
        faulted_ohms = self.tampered_value(board)
        healthy_ma = 1000.0 * resistor_current(
            healthy_ohms,
            voltage_across_v=self.supply_voltage_v,
            forward_voltage_v=self.forward_voltage_v,
        )
        faulted_ma = 1000.0 * resistor_current(
            faulted_ohms,
            voltage_across_v=self.supply_voltage_v,
            forward_voltage_v=self.forward_voltage_v,
        )
        payload: dict[str, Any] = {
            "kind": "component_value",
            "component": self.designator,
            "healthy": {"value": board.components[self.designator].value, "ohms": healthy_ohms},
            "faulted": {"value": format_ohms(faulted_ohms), "ohms": faulted_ohms},
            "value_change": {
                "absolute": faulted_ohms - healthy_ohms,
                "relative_pct": _pct(healthy_ohms, faulted_ohms),
            },
            "series_loop": {
                "led": self.led,
                "assumed_supply_v": self.supply_voltage_v,
                "assumed_forward_v": self.forward_voltage_v,
                "assumption": "the board carries no rail metadata; 5 V USB VBUS nominal",
            },
            "formula": "I_F = (V_supply - V_F) / R_limit",
            "healthy_forward_current_ma": round(healthy_ma, 6),
            "faulted_forward_current_ma": round(faulted_ma, 6),
            "current_change_pct": _pct(healthy_ma, faulted_ma),
            "led_rating_ma": self.led_rating_ma,
            "over_rating": faulted_ma > self.led_rating_ma,
        }
        verdict = (
            f"{faulted_ma:.1f} mA exceeds the {self.led_rating_ma:g} mA rating — the LED is "
            f"driven past its datasheet maximum and will degrade or fail"
            if faulted_ma > self.led_rating_ma
            else f"{faulted_ma:.2f} mA is within the {self.led_rating_ma:g} mA rating but far "
            f"from the designed {healthy_ma:.2f} mA"
        )
        payload["observable"] = (
            f"{self.designator}: {format_ohms(healthy_ohms)} -> {format_ohms(faulted_ohms)} "
            f"({payload['value_change']['relative_pct']:+.1f}%) moves the LED current from "
            f"{healthy_ma:.2f} mA to {faulted_ma:.2f} mA "
            f"({payload['current_change_pct']:+.1f}%); {verdict}"
        )
        return payload


# ---------------------------------------------------------------------------
# Fault 6 — two critical signal pins swapped
# ---------------------------------------------------------------------------


class SignalPairSwap(FaultInjector):
    """Fault 6 — two critical signals are silently cross-wired.

    On the 555 board ``U2.2`` (TRIG) and ``U2.6`` (THRES) both sit on the timing node ``THR``,
    while ``U2.7`` (DIScharge) sits on ``DIS``.  Swapping the nets of two pins that the design
    intends to keep apart — here ``U2.7`` (DIS) with ``U2.3`` (OUT) — leaves every pin attached to
    a valid, named, multi-pin net.  ERC sees nothing; the oscillator's discharge path and its
    output are now cross-coupled, so it latches or stops.

    Repair: put both pins back on their original nets (the two swap ops in reverse, or any edit
    that restores the pin→net relation).
    """

    fault_id = FAULT_ID_PREFIX + "SIGNAL-SWAP"
    category = "miswire"
    title = "Two critical signal pins cross-wired"
    weight = 35.0
    symptom = (
        "the circuit powers up but the function latches into a fixed state instead of "
        "oscillating — the output no longer follows the timer's internal discharge"
    )
    concealment = (
        "both pins end up on valid named nets shared with other pins, so no ERC rule fires: "
        "CHECKFLOATPIN sees nothing floating and no wire is left unnamed"
    )

    #: ``(designator, pin)`` of the two pins whose nets are exchanged.
    DEFAULT_PAIR: tuple[tuple[str, str], tuple[str, str]] = (("U2", "7"), ("U2", "3"))

    def __init__(self, *, pair: Sequence[Sequence[str]] | None = None) -> None:
        self.pair = tuple(
            (str(item[0]), str(item[1]))
            for item in (pair if pair is not None else self.DEFAULT_PAIR)
        )
        if len(self.pair) != 2:
            raise FaultTargetError("a signal swap needs exactly two (designator, pin) targets")
        super().__init__(pair=self.pair)

    def validate(self, board: NetlistGraph) -> list[str]:
        nets = []
        for designator, pin in self.pair:
            self.require_component(board, designator)
            nets.append(_require_net(board, designator, pin, role="swapped signal"))
        if nets[0] == nets[1]:
            raise FaultTargetError(
                f"{self.pair[0]} and {self.pair[1]} are already on the same net {nets[0]!r}; "
                f"swapping them would be a no-op"
            )
        return [
            f"{self.pair[0][0]}.{self.pair[0][1]} on {nets[0]!r}, "
            f"{self.pair[1][0]}.{self.pair[1][1]} on {nets[1]!r}",
            "after the swap they are exchanged: ERC sees two valid nets either way",
        ]

    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        self.validate(board)
        (da, pa), (db, pb) = self.pair
        net_a = _require_net(board, da, pa)
        net_b = _require_net(board, db, pb)
        return [
            SetPinNet(designator=da, pin=pa, net=net_b),
            SetPinNet(designator=db, pin=pb, net=net_a),
        ]

    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        self.validate(board)
        (da, pa), (db, pb) = self.pair
        net_a = _require_net(board, da, pa)
        net_b = _require_net(board, db, pb)
        moved_a = [str(pin) for pin in board.pins_of_net(net_a) if str(pin) != f"{da}.{pa}"]
        moved_b = [str(pin) for pin in board.pins_of_net(net_b) if str(pin) != f"{db}.{pb}"]
        lost = [f"{da}.{pa} <-> {other}" for other in moved_a]
        lost += [f"{db}.{pb} <-> {other}" for other in moved_b]
        return {
            "kind": "pin_swap",
            "swapped": [f"{da}.{pa}", f"{db}.{pb}"],
            "pin_net_healthy": {f"{da}.{pa}": net_a, f"{db}.{pb}": net_b},
            "pin_net_faulted": {f"{da}.{pa}": net_b, f"{db}.{pb}": net_a},
            "healthy_net_members": {
                net_a: [str(pin) for pin in board.pins_of_net(net_a)],
                net_b: [str(pin) for pin in board.pins_of_net(net_b)],
            },
            "connections_lost": len(lost),
            "netlist_missing_connection_proof": lost,
            "observable": (
                f"{da}.{pa} ({net_a}) and {db}.{pb} ({net_b}) trade nets: {len(lost)} intended "
                f"pin-to-pin connections disappear and equal number of unintended ones appear, "
                f"while every pin stays on a valid named net so ERC reports nothing"
            ),
        }


# ---------------------------------------------------------------------------
# Fault 7 — a bias / pull resistor is silently disconnected
# ---------------------------------------------------------------------------


class BiasResistorOpen(FaultInjector):
    """Fault 7 — a bias resistor's stub is quietly detached, but the pin still looks wired.

    ``R2`` (100 kΩ) ties the timing node ``THR`` to the supply node ``SYS``.  Renaming *one* end's
    wire stub to a plausible sibling name (``THR_BIAS``) leaves both pins on valid, multi-member
    nets — so ``CHECKFLOATPIN`` never fires and the ERC multiset is unchanged — yet the bias path is
    gone: the timing node now has no path to the rail, so the oscillator cannot charge.

    This is the "hidden open" of a passive rather than of a node, which is why it is a separate
    class from ``PFG-OPEN-NODE``: the evidence names a *component's* two ends and the repaired state
    is a two-pin relation, so the grader's equivalent-repair detection has a different shape.
    """

    fault_id = FAULT_ID_PREFIX + "BIAS-OPEN"
    category = "open"
    title = "Bias resistor silently disconnected from its supply node"
    weight = 30.0
    symptom = (
        "the timing node never reaches its bias level, so the function is dead or stuck at one "
        "end of its range while every component still looks connected"
    )
    concealment = (
        "the renamed stub keeps a valid name and the moved side still carries several pins, so "
        "nothing floats and the ERC rule multiset is identical to the healthy board"
    )

    DEFAULT_DESIGNATOR = "R2"
    DEFAULT_KEEP_NET = "SYS"
    DEFAULT_SPLIT_NAME = "THR_BIAS"

    def __init__(
        self,
        *,
        designator: str = DEFAULT_DESIGNATOR,
        keep_net: str = DEFAULT_KEEP_NET,
        split_name: str = DEFAULT_SPLIT_NAME,
        detached_pin: str | None = None,
    ) -> None:
        self.designator = designator
        self.keep_net = keep_net
        self.split_name = split_name
        self.detached_pin = detached_pin
        super().__init__(
            designator=designator,
            keep_net=keep_net,
            split_name=split_name,
            detached_pin=detached_pin,
        )

    def _pins(self, board: NetlistGraph) -> tuple[str, str, str, str]:
        return _two_pin_nets(board, self.designator, kind="bias-open")

    def _detached_pin(self, board: NetlistGraph) -> tuple[str, str]:
        """``(pin, net)`` of the end to cut: the one that is **not** on ``keep_net``.

        Detaching the kept-rail end would merely re-label the supply stub and leave the bias path
        intact, so the pin to cut is the other one.
        """
        pin_a, net_a, pin_b, net_b = self._pins(board)
        if net_a == self.keep_net and net_b == self.keep_net:
            raise FaultTargetError(
                f"{self.designator} has both pins on {self.keep_net!r}; nothing to detach"
            )
        if self.detached_pin:
            if self.detached_pin not in (pin_a, pin_b):
                raise FaultTargetError(
                    f"{self.designator} has no pin {self.detached_pin!r} (pins: {pin_a}, {pin_b})"
                )
            return self.detached_pin, (net_a if self.detached_pin == pin_a else net_b)
        return (pin_b, net_b) if net_a == self.keep_net else (pin_a, net_a)

    def validate(self, board: NetlistGraph) -> list[str]:
        pin_a, net_a, pin_b, net_b = self._pins(board)
        nets = {net_a, net_b}
        if self.keep_net not in nets:
            raise FaultTargetError(
                f"{self.designator} does not touch {self.keep_net!r}; its pins sit on {nets}"
            )
        target_pin, moved_net = self._detached_pin(board)
        if moved_net == self.keep_net:  # pragma: no cover - guarded by _detached_pin
            raise FaultTargetError(
                f"detaching {self.designator}.{target_pin} would keep it on {self.keep_net!r}"
            )
        if self.split_name == self.keep_net:
            raise FaultTargetError("the detached stub needs a name distinct from the kept net")
        return [
            f"{self.designator} bridges {net_a!r} and {net_b!r}",
            f"detaching {self.designator}.{target_pin} (from {moved_net!r}) to "
            f"{self.split_name!r} breaks the bias path",
        ]

    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        """Move the resistor's **both** ends onto ``split_name``, isolating it as a two-pin island.

        Two approaches were measured and rejected:

        * renaming only the resistor's own far stub raised ``SHOWDANDLING`` from 1 to 2 — the stub
          hangs alone on the new net, which the editor's ERC *does* report;
        * renaming the whole far-side net left the ERC multiset identical but produced **zero**
          pin-pair differences, i.e. the paper was a pure relabelling and the fault was not
          detectable from the netlist at all.

        Isolating the part is the smallest edit that is both ERC-silent and topologically real: both
        of its stubs keep a partner (each other), so nothing dangles, while the two nets it used to
        join lose a member each and the bias path is genuinely open.
        """
        self.validate(board)
        return [
            SetPinNet(designator=self.designator, pin=pin, net=self.split_name)
            for pin in sorted(self.require_component(board, self.designator).pins)
        ]

    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        self.validate(board)
        pin_a, net_a, pin_b, net_b = self._pins(board)
        target_pin, moved_net = self._detached_pin(board)
        kept_net = self.keep_net
        # The part is isolated, so every connection it used to make disappears.
        cross = [
            f"{self.designator}.{pin} <-> {other}"
            for pin, other_net in ((pin_a, net_a), (pin_b, net_b))
            for other in (str(item) for item in board.pins_of_net(other_net))
            if not other.startswith(f"{self.designator}.")
        ]
        ohms = parse_ohms(self.require_component(board, self.designator).value)
        return {
            "kind": "island",
            "component": self.designator,
            "isolated_pins": [f"{self.designator}.{pin_a}", f"{self.designator}.{pin_b}"],
            "new_net": self.split_name,
            "healthy_bridge": {
                "net_a": net_a,
                "net_b": net_b,
                "role": f"{self.designator} {board.components[self.designator].value} biases "
                f"{moved_net} from {kept_net}",
            },
            "resistance_ohms": ohms,
            "connections_lost": len(cross),
            "netlist_missing_connection_proof": cross,
            "observable": (
                f"{self.designator} ({board.components[self.designator].value}) is isolated on "
                f"{self.split_name!r}: its {len(cross)} crossing connection(s) vanish, so "
                f"{moved_net!r} loses its bias to {kept_net!r}.  Both of the part's own stubs stay "
                f"paired with each other, so no wire dangles and ERC stays silent — the defect is "
                f"only visible by reading the netlist."
            ),
        }


# ---------------------------------------------------------------------------
# Fault 8 — polarised part pin swap (diode / transistor / electrolytic)
# ---------------------------------------------------------------------------


class PolarisedPartPinSwap(FaultInjector):
    """Fault 8 — a polarised part's pins are cross-wired without rotating the symbol.

    Distinct from ``PFG-POLARITY`` (which rotates the symbol, so the *part* is visibly reversed).
    Here the symbol keeps its orientation and only the net assignment behind it changes, so a
    visual inspection that trusts the silkscreen sees nothing wrong: the diode appears correctly
    oriented but is electrically reverse-biased.

    On the 555 board ``D1`` (SS34) carries the charge current from ``VBUS`` into ``VBAT``; swapping
    its two pin nets blocks that path, so the battery never charges.
    """

    fault_id = FAULT_ID_PREFIX + "PIN-SWAP"
    category = "polarity"
    title = "Polarised part pins cross-wired while the symbol stays upright"
    weight = 35.0
    symptom = (
        "a polarised part that should conduct is reverse-biased in circuit: the charging or "
        "clamping path is blocked although the part looks correctly oriented on the schematic"
    )
    concealment = (
        "the symbol is not rotated, so any check that trusts orientation passes; both pins sit on "
        "valid nets, so ERC is silent"
    )

    DEFAULT_DESIGNATOR = "D1"

    def __init__(self, *, designator: str = DEFAULT_DESIGNATOR) -> None:
        self.designator = designator
        super().__init__(designator=designator)

    def _ends(self, board: NetlistGraph) -> tuple[str, str, str, str]:
        return _two_pin_nets(board, self.designator, kind="pin swap")

    def validate(self, board: NetlistGraph) -> list[str]:
        pin_a, net_a, pin_b, net_b = self._ends(board)
        if net_a == net_b:
            raise FaultTargetError(
                f"{self.designator} has both pins on {net_a!r}; a pin swap there is a no-op"
            )
        return [
            f"{self.designator} healthy: {pin_a}->{net_a}, {pin_b}->{net_b}",
            "the symbol orientation is untouched; only the pin-to-net relation changes",
        ]

    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        self.validate(board)
        pin_a, net_a, pin_b, net_b = self._ends(board)
        return [
            SetPinNet(designator=self.designator, pin=pin_a, net=net_b),
            SetPinNet(designator=self.designator, pin=pin_b, net=net_a),
        ]

    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        self.validate(board)
        pin_a, net_a, pin_b, net_b = self._ends(board)
        return {
            "kind": "pin_swap",
            "component": self.designator,
            "part": board.components[self.designator].name,
            "pin_net_healthy": {pin_a: net_a, pin_b: net_b},
            "pin_net_faulted": {pin_a: net_b, pin_b: net_a},
            "symbol_rotation_unchanged": True,
            "observable": (
                f"{self.designator} ({board.components[self.designator].name}) now presents its "
                f"cathode side to {net_a} and anode side to {net_b}: the intended {net_a}->{net_b} "
                f"conduction path is blocked while the silkscreen still looks correct"
            ),
        }


# ---------------------------------------------------------------------------
# Fault 9 — reference / supply net miswired
# ---------------------------------------------------------------------------


class ReferenceNetMiswire(FaultInjector):
    """Fault 9 — a reference or supply node is tied to the wrong rail.

    ``R10`` (1 kΩ) is the charge-status LED's series part from ``VBUS``; ``R11`` (1 kΩ) bridges the
    protection output ``UVOUT``.  Moving a whole peripheral's supply pin onto a neighbouring rail
    is the classic "5 V net wired to the 3.3 V rail" defect: the sub-circuit still has power, every
    net is valid, ERC is silent, and only the operating point is wrong.

    On the reference board the fault re-points ``U3.7`` (the TP4056 ``STAT`` output, which sinks the
    status LED) from ``STAT`` onto the always-on ``SYS`` rail.  That defeats the status indication
    and back-feeds the LED from the battery node: quantitatively the status current now flows
    between two supply rails instead of switching.

    Repair: restore the pin to its intended net.
    """

    fault_id = FAULT_ID_PREFIX + "NET-MISWIRE"
    category = "miswire"
    title = "A reference/supply pin is tied to the wrong rail"
    weight = 35.0
    symptom = (
        "a sub-circuit is powered or referenced from the wrong rail: a status indicator stays "
        "permanently wrong, or a rail reads a different voltage than the design intends"
    )
    concealment = (
        "moving a pin between two supply rails keeps both nets valid and well-populated, so no "
        "ERC rule fires; the defect is a wrong operating point, not a broken connection"
    )

    DEFAULT_PIN: tuple[str, str] = ("U3", "7")
    DEFAULT_TARGET_NET = "SYS"

    def __init__(
        self, *, pin: Sequence[str] | None = None, target_net: str = DEFAULT_TARGET_NET
    ) -> None:
        target = tuple(pin) if pin is not None else self.DEFAULT_PIN
        if len(target) != 2:
            raise FaultTargetError("a net-miswire target is (designator, pin)")
        self.pin: tuple[str, str] = (str(target[0]), str(target[1]))
        self.target_net = target_net
        super().__init__(pin=self.pin, target_net=target_net)

    def validate(self, board: NetlistGraph) -> list[str]:
        designator, pin = self.pin
        self.require_component(board, designator)
        source = _require_net(board, designator, pin, role="miswired reference")
        if self.target_net not in board.nets:
            raise FaultTargetError(
                f"target net {self.target_net!r} is not on this board "
                f"(have: {sorted(board.nets)})"
            )
        if source == self.target_net:
            raise FaultTargetError(
                f"{designator}.{pin} is already on {self.target_net!r}; nothing to miswire"
            )
        return [
            f"{designator}.{pin} sits on {source!r}; the fault ties it to {self.target_net!r}",
            "both nets stay valid multi-pin nets, so ERC is unchanged",
        ]

    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        self.validate(board)
        designator, pin = self.pin
        return [SetPinNet(designator=designator, pin=pin, net=self.target_net)]

    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        self.validate(board)
        designator, pin = self.pin
        source = _require_net(board, designator, pin)
        comp = board.components[designator]
        return {
            "kind": "net_reassign",
            "component": designator,
            "pin": pin,
            "part": comp.name,
            "healthy_net": source,
            "faulted_net": self.target_net,
            "healthy_net_members": [str(item) for item in board.pins_of_net(source)],
            "faulted_net_members": [str(item) for item in board.pins_of_net(self.target_net)],
            "observable": (
                f"{designator}.{pin} ({comp.name}) moves from {source} to {self.target_net}: the "
                f"sub-circuit is now referenced from a different rail, so its operating point is "
                f"wrong while every connection stays valid and ERC silent"
            ),
        }


# ---------------------------------------------------------------------------
# Fault 10 — decoupling capacitor bridged onto the wrong net / missing its ground
# ---------------------------------------------------------------------------


class DecouplingCapMiswire(FaultInjector):
    """Fault 10 — a decoupling capacitor's ground side is moved onto a signal net.

    ``C5`` / ``C6`` (100 nF each) are the supply decoupling on ``VBUS``.  Moving one terminal from
    ``GND`` onto a quiet signal net leaves the capacitor in circuit — every pin on a valid net, ERC
    silent — but it no longer returns current to ground.  The supply's high-frequency return path is
    broken and the capacitor instead couples switching noise into the signal net it now shares.

    Quantitatively the decoupling impedance at a given frequency is ``1/(2*pi*f*C)``: with 100 nF at
    1 MHz the part should present 1.59 Ω to ground.  After the miswire that path is gone, and the
    same 100 nF appears as an AC load *between the rail and the signal net*.
    """

    fault_id = FAULT_ID_PREFIX + "DECOUP-MISWIRE"
    category = "miswire"
    title = "Decoupling capacitor's return path moved off ground onto a signal net"
    weight = 30.0
    symptom = (
        "the rail looks correct at DC but the board is noisy or resets intermittently under "
        "switching load; the capacitor is present and connected, just not to ground"
    )
    concealment = (
        "the capacitor keeps both terminals on valid named nets, so ERC sees a fine part; only the "
        "return path is wrong, which no ERC rule inspects"
    )

    DEFAULT_DESIGNATOR = "C5"
    DEFAULT_GROUND_NET = "GND"
    #: Where the ground terminal lands instead.  Any existing quiet signal net works.
    DEFAULT_WRONG_NET = "THR"

    def __init__(
        self,
        *,
        designator: str = DEFAULT_DESIGNATOR,
        ground_net: str = DEFAULT_GROUND_NET,
        wrong_net: str = DEFAULT_WRONG_NET,
    ) -> None:
        self.designator = designator
        self.ground_net = ground_net
        self.wrong_net = wrong_net
        super().__init__(
            designator=designator, ground_net=ground_net, wrong_net=wrong_net
        )

    def _ground_pin(self, board: NetlistGraph) -> str:
        comp = self.require_component(board, self.designator)
        for pin in sorted(comp.pins):
            if _net_of(board, self.designator, pin) == self.ground_net:
                return pin
        raise FaultTargetError(
            f"{self.designator} has no pin on {self.ground_net!r}; "
            f"pins sit on {[_net_of(board, self.designator, p) for p in sorted(comp.pins)]}"
        )

    def validate(self, board: NetlistGraph) -> list[str]:
        comp = self.require_component(board, self.designator)
        if parse_farads(comp.value) is None:
            raise FaultTargetError(
                f"{self.designator} is not a capacitor with a parseable value ({comp.value!r})"
            )
        ground_pin = self._ground_pin(board)
        if self.wrong_net not in board.nets:
            raise FaultTargetError(
                f"wrong net {self.wrong_net!r} is not on this board "
                f"(have: {sorted(board.nets)})"
            )
        if self.wrong_net == self.ground_net:
            raise FaultTargetError("the wrong net must differ from the ground net")
        return [
            f"{self.designator} {comp.value!r}: pin {ground_pin} on {self.ground_net!r}",
            f"the fault moves that terminal to {self.wrong_net!r}",
        ]

    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        self.validate(board)
        return [
            SetPinNet(
                designator=self.designator,
                pin=self._ground_pin(board),
                net=self.wrong_net,
            )
        ]

    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        self.validate(board)
        farads = parse_farads(self.require_component(board, self.designator).value)
        assert farads is not None
        ground_pin = self._ground_pin(board)
        comp = board.components[self.designator]
        supply_net = next(
            (
                _net_of(board, self.designator, pin)
                for pin in sorted(comp.pins)
                if _net_of(board, self.designator, pin) != self.ground_net
            ),
            None,
        )
        payload: dict[str, Any] = {
            "kind": "net_reassign",
            "component": self.designator,
            "pin": ground_pin,
            "part": comp.name,
            "value": comp.value,
            "farads": farads,
            "healthy_return_net": self.ground_net,
            "faulted_return_net": self.wrong_net,
            "rail_side_net": supply_net,
            "formula": "X_C = 1 / (2*pi*f*C)",
            "impedance_to_ground_ohm": {},
            "observable": (
                f"{self.designator} ({comp.value}) no longer returns to {self.ground_net}: its "
                f"{self.ground_net} terminal now sits on {self.wrong_net}, so the rail's "
                f"high-frequency return path is broken and the part couples rail noise into "
                f"{self.wrong_net} instead"
            ),
        }
        for frequency in (1e3, 1e5, 1e6, 1e7):
            payload["impedance_to_ground_ohm"][f"{frequency:g}Hz"] = round(
                1.0 / (2.0 * 3.141592653589793 * frequency * farads), 6
            )
        return payload


# ---------------------------------------------------------------------------
# Fault 11 — RC timing network series/shunt mismatch
# ---------------------------------------------------------------------------


class TimingNetworkMismatch(FaultInjector):
    """Fault 11 — the timing network's topology is mis-strapped, not its value.

    ``R3`` (22 kΩ) is the discharge resistor from ``THR`` to ``DIS`` and ``R4`` (1.2 kΩ) bridges
    ``DIS`` to ``THR_C``.  The 555's duty cycle is set by the *ratio* of the two charge/discharge
    paths, so re-strapping the network — here, tying ``R4``'s ``DIS``-side terminal onto ``THR``
    instead, shorting the discharge branch around the timing node — collapses the topology into
    something that is still fully connected but has the wrong divider.

    This is the class that catches students who only check whether the timing resistor's *value* is
    right: the value is untouched, the topology is wrong.
    """

    fault_id = FAULT_ID_PREFIX + "RC-MISMATCH"
    category = "miswire"
    title = "RC timing network mis-strapped (right values, wrong topology)"
    weight = 35.0
    symptom = (
        "the rhythm is wrong in a way no single value explains — the duty cycle or the "
        "charge/discharge balance is off, yet every resistor measures its printed value"
    )
    concealment = (
        "re-strapping keeps every component on valid named nets with all values unchanged, so "
        "ERC stays silent and a value-only audit finds nothing"
    )

    DEFAULT_DESIGNATOR = "R4"
    DEFAULT_KEEP_NET = "THR_C"
    DEFAULT_MOVED_PIN_NET = "DIS"
    DEFAULT_TARGET_NET = "THR"

    def __init__(
        self,
        *,
        designator: str = DEFAULT_DESIGNATOR,
        keep_net: str = DEFAULT_KEEP_NET,
        moved_pin_net: str = DEFAULT_MOVED_PIN_NET,
        target_net: str = DEFAULT_TARGET_NET,
    ) -> None:
        self.designator = designator
        self.keep_net = keep_net
        self.moved_pin_net = moved_pin_net
        self.target_net = target_net
        super().__init__(
            designator=designator,
            keep_net=keep_net,
            moved_pin_net=moved_pin_net,
            target_net=target_net,
        )

    def _pins(self, board: NetlistGraph) -> tuple[str, str, str, str]:
        pin_a, net_a, pin_b, net_b = _two_pin_nets(board, self.designator, kind="RC mismatch")
        if {net_a, net_b} != {self.keep_net, self.moved_pin_net}:
            raise FaultTargetError(
                f"{self.designator} bridges {net_a!r}/{net_b!r}, expected "
                f"{self.keep_net!r}/{self.moved_pin_net!r}"
            )
        return pin_a, net_a, pin_b, net_b

    def validate(self, board: NetlistGraph) -> list[str]:
        pin_a, net_a, pin_b, net_b = self._pins(board)
        if self.target_net not in board.nets:
            raise FaultTargetError(
                f"target net {self.target_net!r} is not on this board "
                f"(have: {sorted(board.nets)})"
            )
        if self.target_net in {net_a, net_b}:
            raise FaultTargetError(
                f"target net {self.target_net!r} already touches {self.designator}"
            )
        return [
            f"{self.designator} {board.components[self.designator].value} bridges "
            f"{net_a!r} and {net_b!r}",
            f"re-strapping its {self.moved_pin_net!r} end to {self.target_net!r} rewires the "
            f"timing divider",
        ]

    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        self.validate(board)
        pin_a, net_a, pin_b, net_b = self._pins(board)
        moved_pin = pin_a if net_a == self.moved_pin_net else pin_b
        return [
            SetPinNet(designator=self.designator, pin=moved_pin, net=self.target_net)
        ]

    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        self.validate(board)
        pin_a, net_a, pin_b, net_b = self._pins(board)
        moved_pin = pin_a if net_a == self.moved_pin_net else pin_b
        ohms = parse_ohms(self.require_component(board, self.designator).value)
        loss = [
            f"{self.designator}.{moved_pin} <-> {other}"
            for other in (str(item) for item in board.pins_of_net(self.moved_pin_net))
            if not other.startswith(f"{self.designator}.")
        ]
        return {
            "kind": "net_reassign",
            "component": self.designator,
            "pin": moved_pin,
            "resistance_ohms": ohms,
            "healthy_bridge": {pin_a: net_a, pin_b: net_b},
            "faulted_bridge": {
                pin_a: (self.target_net if pin_a == moved_pin else net_a),
                pin_b: (self.target_net if pin_b == moved_pin else net_b),
            },
            "connections_lost": len(loss),
            "netlist_missing_connection_proof": loss,
            "observable": (
                f"{self.designator} ({board.components[self.designator].value}) now straps "
                f"{self.target_net} where it used to bridge {self.moved_pin_net}: the timing "
                f"divider topology is wrong although every part keeps its printed value, so a "
                f"value-only audit passes and ERC stays silent"
            ),
        }


# ---------------------------------------------------------------------------
# Fault 12 — hidden short between two adjacent critical signals
# ---------------------------------------------------------------------------


class HiddenSignalShort(FaultInjector):
    """Fault 12 — two adjacent critical signals are merged onto one net.

    ``CC1`` and ``CC2`` are the USB Type-C configuration-channel nets: ``CC1`` ties ``R6`` to
    ``U1.A5``, ``CC2`` ties ``R7`` to ``U1.B5``.  They are physically adjacent, functionally
    symmetric, and each holds only two pins — a two-member net can be swallowed whole, which is
    what makes this the nastiest class in the library: the board gets *more* connected, not less,
    so

    * nothing floats, so ``CHECKFLOATPIN`` stays silent;
    * every wire carries a valid name, so no naming rule fires;
    * the ERC violation multiset is identical to the healthy board;
    * the net count actually *drops* by one, because the swallowed net loses its last member.

    What changes is the circuit: the two configuration-channel pull-downs now share one node, so a
    Type-C source sees the channels shorted and can refuse to negotiate.  This is the fault a
    continuity-only debugger can never find, which is precisely why the gym trains netlist-level
    reasoning.

    The default pair is chosen so the merge is **topologically visible** (one net disappears).
    Merging two large nets merely adds pins to one of them, leaves the net count unchanged, and the
    evidence could not prove a short from the graph alone.
    """

    fault_id = FAULT_ID_PREFIX + "HIDDEN-SHORT"
    category = "short"
    title = "Two critical signals silently merged into one net"
    weight = 40.0
    symptom = (
        "the function stops even though the board is *more* connected than the healthy design — "
        "every pin has a net, so continuity checks and ERC both look clean"
    )
    concealment = (
        "shorting two nets removes connections rather than adding a floating pin: no ERC rule "
        "for floating pins or unnamed nets can fire, so the multiset is unchanged"
    )

    #: ``(designator, pin)`` targets whose stubs are merged onto one net.  Chosen so the swallowed
    #: pin's net loses its last member and disappears from the graph, making the short provable.
    DEFAULT_PAIR: tuple[tuple[str, str], tuple[str, str]] = (("R6", "1"), ("R7", "1"))
    DEFAULT_MERGED_NAME = "CC2"

    def __init__(
        self,
        *,
        pair: Sequence[Sequence[str]] | None = None,
        merged_name: str = DEFAULT_MERGED_NAME,
    ) -> None:
        self.pair = tuple(
            (str(item[0]), str(item[1]))
            for item in (pair if pair is not None else self.DEFAULT_PAIR)
        )
        if len(self.pair) != 2:
            raise FaultTargetError("a hidden short needs exactly two (designator, pin) targets")
        self.merged_name = merged_name
        super().__init__(pair=self.pair, merged_name=merged_name)

    def validate(self, board: NetlistGraph) -> list[str]:
        nets = []
        for designator, pin in self.pair:
            self.require_component(board, designator)
            nets.append(_require_net(board, designator, pin, role="shorted signal"))
        if nets[0] == nets[1]:
            raise FaultTargetError(
                f"{self.pair[0]} and {self.pair[1]} are already on {nets[0]!r}; not a short"
            )
        if self.merged_name not in nets:
            raise FaultTargetError(
                f"merged name {self.merged_name!r} must be one of the two nets being joined "
                f"({nets}); otherwise the short is visible as a third name"
            )
        return [
            f"{self.pair[0][0]}.{self.pair[0][1]} on {nets[0]!r}, "
            f"{self.pair[1][0]}.{self.pair[1][1]} on {nets[1]!r}",
            f"merging both onto {self.merged_name!r} adds connections and leaves ERC unchanged",
        ]

    def plan(self, board: NetlistGraph) -> list[SchematicOp]:
        """Move **every** member of the non-surviving net onto ``merged_name``.

        Moving only the named pin would leave the swallowed net with its other members still on it,
        so the graph would keep the net and the short would not be provable from the netlist (only
        visible as one pin having changed name).  A short is, by definition, the whole of one
        conductor joining another — so the plan renames every stub of the net being swallowed.
        """
        self.validate(board)
        nets = [_require_net(board, designator, pin) for designator, pin in self.pair]
        swallowed = next(net for net in set(nets) if net != self.merged_name)
        ops: list[SchematicOp] = [
            SetPinNet(designator=ref.designator, pin=ref.pin, net=self.merged_name)
            for ref in _sorted_pins(board.pins_of_net(swallowed))
        ]
        return ops

    def impact(self, board: NetlistGraph) -> dict[str, Any]:
        self.validate(board)
        nets = [_require_net(board, designator, pin) for designator, pin in self.pair]
        before = {
            net: [str(item) for item in board.pins_of_net(net)] for net in sorted(set(nets))
        }
        merged = sorted(
            {str(item) for net in set(nets) for item in board.pins_of_net(net)}
        )
        added = len(merged) - sum(len(members) for members in before.values())
        return {
            "kind": "net_merge",
            "shorted_pins": [f"{designator}.{pin}" for designator, pin in self.pair],
            "merged_net": self.merged_name,
            "healthy_nets": before,
            "faulted_net_members": merged,
            # Two nets collapse into one, so the net count drops by exactly one.
            "net_count_change": 1 - len(set(nets)),
            "connections_added": max(added, 0),
            "observable": (
                f"{' and '.join(sorted(set(nets)))} become one net {self.merged_name!r}: the "
                f"circuit is now *more* connected ({len(set(nets))} nets collapse to 1), every pin "
                f"still has a valid net name, so ERC reports nothing while the timing function "
                f"is shorted out"
            ),
        }


# ---------------------------------------------------------------------------
# Library metadata
# ---------------------------------------------------------------------------


#: Every fault class this module contributes, in teaching order.
COVERT_FAULTS: tuple[type[FaultInjector], ...] = (
    TimingCapacitorTamper,
    LedCurrentResistorTamper,
    SignalPairSwap,
    BiasResistorOpen,
    PolarisedPartPinSwap,
    ReferenceNetMiswire,
    DecouplingCapMiswire,
    TimingNetworkMismatch,
    HiddenSignalShort,
)

#: The full 12-class paper: the original three plus this batch, ordered by category so an exam
#: reads power -> timing -> signal -> indication.
PLAYBOOK_FULL: tuple[str, ...] = (
    "PFG-R-VALUE",
    "PFG-C-VALUE",
    "PFG-LED-CURRENT",
    "PFG-POLARITY",
    "PFG-PIN-SWAP",
    "PFG-OPEN-NODE",
    "PFG-BIAS-OPEN",
    "PFG-NET-MISWIRE",
    "PFG-DECOUP-MISWIRE",
    "PFG-RC-MISMATCH",
    "PFG-SIGNAL-SWAP",
    "PFG-HIDDEN-SHORT",
)


def _register_all() -> None:
    for fault_cls in COVERT_FAULTS:
        register_fault(fault_cls)


_register_all()
del _register_all
"""Exam builder: copy the healthy board, inject a fault paper, verify it, write the answer key.

The builder is the only module that touches the EDA editor.  Everything it knows about the
editor was measured against JLCEDA Pro 4.1.126 rather than assumed:

* ``open --path`` returns before the project data layer is up, so every session polls
  ``dmt_Project.getReadyState()`` and then ``waitForReady`` before touching a document (the
  same pattern ``eda_core.netlist.parser`` uses).
* Source writes are queued, not committed.  After writing, the builder awaits
  ``sch_SourceDocument.waitForPersistReady`` (disk freshness) *and*
  ``sch_Document.waitForAllDocsConsistent`` (canvas/read-model freshness), because the netlist
  and ERC both come from the canvas model.
* ``sch_SourcePrimitiveComponent.update`` takes the **whole** business-property table, so the
  builder re-reads the component, strips the editor's internally maintained keys, and writes
  the result back with the fault's mutation applied.
* A two-pin part's pin→net relation changes by **rotating** the part.  Verified: rotating
  ``D2`` 0°→180° swaps ``D2.1``/``D2.2`` between ``SYS`` and ``LEDN`` while ERC is unchanged.
* A net is split by renaming the canvas **wire group** at the affected pins
  (``sch_PrimitiveWire.modify({net})``), which is how the editor stores connectivity.

Build pipeline
--------------
1. **Copy** the healthy ``.eprj3`` folder project into a writable directory under the editor's
   own project root.  The original is hashed before and after; the build fails if a byte moved.
2. **Snapshot** the healthy copy in a headless session: identity, netlist, ERC, components.
3. **Plan** the faults in pure Python against that netlist (no editor involved).
4. **Perturb** (optional, anti-copy): rename a few unrelated nets/designators, then *measure*
   the paper's healthy baseline.  The neutrality gate replays the perturbation in memory and
   requires topological equivalence, so a label-only change can never move a score.
5. **Inject** the fault ops in a second session and measure the faulty state.
6. **Close and reopen** the paper from disk and re-export everything.  The paper must open
   cleanly, reproduce the injected netlist exactly, and differ from its own healthy baseline
   *only* in the planned faults.  ERC concealment is measured here, against the measured
   healthy baseline.
7. **Write the answer key**: exam metadata, measured evidence per fault, the standard-answer
   netlist, the repair recipe, the perturbation record and the grading configuration.

Every session is destroyed in ``finally`` via ``EdaCliClient.close_all_opened``, which only
closes sessions this process opened — a window the user opened is never touched.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from eda_core.cli import EdaCliClient
from eda_core.netlist import (
    ComponentInfo,
    NetlistGraph,
    PinRef,
    compare_pin_net_pairs,
    is_topologically_equivalent,
    parse_jlceda_netlist,
)

from . import __version__
from .faults import (
    FAULT_REGISTRY,
    FaultEvidence,
    FaultInjector,
    FaultTargetError,
    HiddenNodeSplit,
    PolarityReversal,
    TimingResistorTamper,
    build_perturbation_ops,
    parse_ohms,
)

__all__ = [
    "DEFAULT_BASE_BOARD",
    "DEFAULT_PROJECT_ROOT",
    "DEFAULT_WORK_SUBDIR",
    "ANSWER_KEY_SCHEMA",
    "SEMANTIC_DEFAULTS",
    "BuilderError",
    "FaultPlan",
    "ExamSpec",
    "StandAnswer",
    "ExamPackage",
    "build_exam",
    "apply_schematic_ops",
    "copy_board",
    "strip_pcb_documents",
    "resolve_project_folder",
    "project_tree_hash",
    "tree_diff",
    "erc_signature",
    "erc_summary",
    "replay_ops",
    "plan_faults",
]

#: The real 555 breathing-light board the gym ships with by default.
DEFAULT_BASE_BOARD = (
    "C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3"
)
#: The editor only writes inside its own project roots.
DEFAULT_PROJECT_ROOT = "C:/Users/Admin/Documents/LCEDA-Pro/projects"
#: Fault papers live in their own subdirectory so user projects stay untouched and identifiable.
DEFAULT_WORK_SUBDIR = "pcb-fault-gym-work"

#: Answer-key schema id, bumped whenever a downstream consumer must re-read the format.
ANSWER_KEY_SCHEMA = "pcb-fault-gym/exam-key@1"

#: The nominal-tolerance band a value repair may land in (see ``StandAnswer.value_tolerance``).
DEFAULT_VALUE_TOLERANCE = 0.10

#: Per-fault semantic defaults for the shipped 555 paper.  Kept as data so a different base
#: board can be described without subclassing anything.
SEMANTIC_DEFAULTS: dict[str, dict[str, Any]] = {
    "TimingResistorTamper": {
        "designator": "R2",
        "keep_net": "SYS",
        "timing_node_pin": ["U2", "2"],
    },
    "PolarityReversal": {"designator": "D2"},
    "HiddenNodeSplit": {"node": "THR", "split_name": "THR_FB"},
}


class BuilderError(RuntimeError):
    """Raised when a paper cannot be built or fails one of its own integrity gates."""


def _log(verbose: bool, message: str) -> None:
    if verbose:
        print(message, file=sys.stderr)


def _uri(path: str | Path) -> str:
    return str(Path(path).resolve()).replace("\\", "/")


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------


def project_tree_hash(root: str | Path) -> dict[str, str]:
    """SHA-256 of every file in a folder project, keyed by POSIX-relative path.

    Used to prove the user's original board was not modified and to compare the healthy copy
    with the injected paper.
    """
    root_path = Path(root)
    out: dict[str, str] = {}
    for path in sorted(root_path.rglob("*")):
        if not path.is_file():
            continue
        out[path.relative_to(root_path).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return out


def tree_diff(before: Mapping[str, str], after: Mapping[str, str]) -> dict[str, list[str]]:
    """Which files were added, removed or changed between two tree hashes."""
    return {
        "added": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "changed": sorted(name for name in set(before) & set(after) if before[name] != after[name]),
    }


def tree_fingerprint(hashes: Mapping[str, str]) -> str:
    """One SHA-256 over the sorted ``path:hash`` list, for a compact integrity claim."""
    digest = hashlib.sha256()
    for name in sorted(hashes):
        digest.update(name.encode("utf-8"))
        digest.update(b":")
        digest.update(hashes[name].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def resolve_project_folder(source: str | Path) -> Path:
    """Resolve the folder of a folder ``.eprj3`` project.

    Accepts either the project directory or the ``<name>.eprj3`` manifest inside it — both are
    natural ways to spell "this project", and a caller pointing at the manifest must not be
    punished for it.  ``.eprj2`` single files are not folder projects and are rejected here.
    """
    src = Path(source)
    if src.is_dir():
        return src
    if src.is_file() and src.suffix.lower() == ".eprj3":
        return src.parent
    if src.suffix.lower() == ".eprj2":
        raise BuilderError(
            f"unsupported base board {src}: the gym works on folder .eprj3 projects "
            f"(.eprj2 is a single-file project with a different write model)"
        )
    raise BuilderError(f"{src} is not a folder .eprj3 project")


def copy_board(
    source: str | Path, destination: str | Path, *, overwrite: bool = True
) -> Path:
    """Copy a folder ``.eprj3`` project to ``destination`` and return its manifest path.

    A folder project is a directory named after the project, containing a manifest of the same
    name; the editor resolves a project by that manifest path, so the manifest is renamed to
    match the destination folder and its ``name`` field is kept in sync.  ``source`` (directory
    or its manifest) is only ever read.
    """
    src = resolve_project_folder(source)
    if not src.exists():  # pragma: no cover - resolve already checked existence
        raise BuilderError(f"base board does not exist: {src}")
    manifest = src / f"{src.name}.eprj3"
    if not manifest.exists():
        raise BuilderError(f"{src} has no {src.name}.eprj3 manifest")

    dest = Path(destination)
    if dest.exists():
        if not overwrite:
            raise BuilderError(f"{dest} already exists")
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest)

    copied = dest / f"{src.name}.eprj3"
    target = dest / f"{dest.name}.eprj3"
    if copied.exists() and copied != target:
        copied.rename(target)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:  # pragma: no cover - corrupt manifest
        raise BuilderError(f"copied manifest is unreadable: {exc}") from exc
    payload["name"] = dest.name
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def strip_pcb_documents(project_dir: str | Path) -> dict[str, Any]:
    """Remove PCB/panel/export artefacts from a copied schematic-only exam project.

    When faults are injected only into the schematic, keeping the original healthy PCB inside the
    same ``.eprj3`` folder lets a student click "Update PCB from Schematic" and read the exact
    fault list from the editor's diff dialog.  Stripping ``pcb/``, ``panel/`` and ``export/`` plus
    clearing ``profile.pcbs`` / ``profile.panels`` keeps the schematic 100% intact (reopens cleanly
    with identical netlist and ERC) while closing that diff side-channel.
    """
    folder = resolve_project_folder(project_dir)
    manifest = folder / f"{folder.name}.eprj3"
    if not manifest.exists():
        raise BuilderError(f"{folder} has no {folder.name}.eprj3 manifest")

    removed_dirs: list[str] = []
    for subdir in ("pcb", "panel", "export"):
        target_sub = folder / subdir
        if target_sub.exists():
            shutil.rmtree(target_sub)
            removed_dirs.append(subdir)

    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:  # pragma: no cover - corrupt manifest
        raise BuilderError(f"manifest is unreadable: {exc}") from exc

    profile = payload.get("profile")
    cleared_pcbs = 0
    cleared_panels = 0
    if isinstance(profile, dict):
        if isinstance(profile.get("pcbs"), dict):
            cleared_pcbs = len(profile["pcbs"])
            profile["pcbs"] = {}
        if isinstance(profile.get("panels"), dict):
            cleared_panels = len(profile["panels"])
            profile["panels"] = {}
    if "pcb_count" in payload:
        payload["pcb_count"] = 0
    manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "stripped": True,
        "removed_dirs": removed_dirs,
        "cleared_pcbs": cleared_pcbs,
        "cleared_panels": cleared_panels,
    }


# ---------------------------------------------------------------------------
# Editor-side JavaScript
# ---------------------------------------------------------------------------

#: Session prelude: readiness polling, identity resolution, both write barriers and the
#: read-only accessors the rest of the builder composes.  Kept in one place so a future editor
#: version only has to be reconciled here.
_JS_PRELUDE = r"""
const out = { warnings: [], errors: [], timeline: [] };
const t0 = Date.now();
const step = (label, extra) => { out.timeline.push([label, Date.now() - t0, extra === undefined ? null : extra]); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const OPS = (__CLI__.args && __CLI__.args.ops) || [];

const pollState = async () => { try { return await eda.dmt_Project.getReadyState(); } catch (e) { return 'error'; } };
let state = await pollState();
for (let i = 0; i < 120 && state !== 'ready'; i++) { await sleep(300); state = await pollState(); }
out.state = state;
step('readyState', state);
let treeReady = false;
for (let attempt = 0; attempt < 3 && !treeReady; attempt++) {
  try { treeReady = await eda.dmt_Project.waitForReady(undefined, 60000); }
  catch (e) { out.warnings.push('waitForReady: ' + String(e)); }
}
out.treeReady = treeReady;
step('treeReady', treeReady);
const info = await eda.dmt_Project.getCurrentProjectInfo();
if (!info || !info.uuid) throw new Error('no current project after open (state=' + state + ')');
out.project = { uuid: info.uuid, friendlyName: info.friendlyName };

let allPages = [];
for (let i = 0; i < 100; i++) {
  try { allPages = (await eda.dmt_Schematic.getAllSchematicPagesInfo()) || []; }
  catch (e) { out.warnings.push('pages: ' + String(e)); allPages = []; }
  if (allPages.length > 0) break;
  await sleep(300);
}
if (!allPages.length) throw new Error('project opened but no readable schematic page appeared');
const schematics = (await eda.dmt_Schematic.getAllSchematicsInfo()) || [];
const page = allPages[0];
const schematic = schematics.find((s) => s.uuid === page.parentSchematicUuid) || schematics[0];
out.pages = allPages.map((p) => ({ uuid: p.uuid, name: p.name, schematicUuid: p.parentSchematicUuid }));
out.identity = { projectId: info.uuid, schematicName: schematic.name, pageName: page.name };
step('identity');

// The canvas model (netlist, ERC, wire groups) only refreshes while the page is actually open.
const tabId = await eda.dmt_EditorControl.openDocument(page.uuid);
if (tabId) await eda.dmt_EditorControl.waitForDocumentReady(tabId, 60000);
step('documentReady');

const barrier = async () => {
  const persist = await eda.sch_SourceDocument.waitForPersistReady({ projectId: info.uuid, timeoutMs: 90000 });
  const consistent = await eda.sch_Document.waitForAllDocsConsistent({ timeoutMs: 90000 });
  return {
    persistOk: Boolean(persist && persist.ok),
    consistentOk: Boolean(consistent && consistent.ok),
    persist: persist,
    consistency: consistent,
  };
};

const readNetlist = async () => {
  const raw = await eda.sch_Netlist.getNetlist('JLCEDA');
  const text = typeof raw === 'string' ? raw : JSON.stringify(raw);
  return { text, json: JSON.parse(text) };
};
const readErc = async () => {
  try { return await eda.sch_Drc.check(true, false, true); }
  catch (e) { out.warnings.push('ERC: ' + String(e)); return { __unavailable: String(e) }; }
};
const readComponents = async () => {
  const all = await eda.sch_PrimitiveComponent.getAll();
  return (all || []).filter((c) => c.getState_ComponentType() === 'part').map((c) => ({
    primitiveId: c.getState_PrimitiveId(),
    designator: c.getState_Designator(),
    rotation: c.getState_Rotation(),
    mirror: Boolean(c.getState_Mirror()),
    x: c.getState_X(),
    y: c.getState_Y(),
    value: (c.getState_OtherProperty() || {}).Value || null,
  }));
};
const readWires = async () => {
  const all = await eda.sch_PrimitiveWire.getAll();
  return (all || []).map((w) => ({
    primitiveId: w.getState_PrimitiveId(),
    net: w.getState_Net(),
    line: w.getState_Line(),
  }));
};
const snapshot = async () => ({
  netlist: (await readNetlist()).json,
  erc: await readErc(),
  components: await readComponents(),
  wires: await readWires(),
});
"""

_JS_READ_ONLY = _JS_PRELUDE + r"""
const barrierResult = await barrier();
out.barriers = barrierResult;
out.snapshot = await snapshot();
out.elapsedMs = Date.now() - t0;
return out;
"""

_JS_APPLY_OPS = _JS_PRELUDE + r"""
const idt = out.identity;
const RESERVED = ["Symbol","SymbolName","Device","DeviceName","Devices",
                  "Footprint","FootprintName","Footprints","Unique ID"];
out.before = await snapshot();
out.groups = [];

const applyOne = async (op) => {
  const record = { kind: op.kind, op, ok: false };
  try {
    if (op.kind === 'replaceComponent') {
      const comps = await readComponents();
      const comp = comps.find((c) => c.designator === op.designator);
      if (!comp) throw new Error('component ' + op.designator + ' not found on the page');
      const rawComp = (await eda.sch_PrimitiveComponent.getAll())
        .find((c) => c.getState_PrimitiveId() === comp.primitiveId);
      // Resolve the device inside the *same library the current part comes from*, so nothing is
      // hardcoded to one library uuid.
      const libUuid = (rawComp.getState_Component() || {}).libraryUuid;
      const res = await eda.sch_SourcePrimitiveComponent.replace({
        ...idt, primitiveId: comp.primitiveId, libraryUuid: libUuid, name: op.device_name,
      });
      if (!res.ok) throw new Error('component replace failed: ' + JSON.stringify(res.error));
      const p = await eda.sch_SourceDocument.waitForPersistReady({ projectId: info.uuid, timeoutMs: 90000 });
      const c = await eda.sch_Document.waitForAllDocsConsistent({ timeoutMs: 90000 });
      record.barrier = { persist: Boolean(p && p.ok), consistent: Boolean(c && c.ok) };
      const reread = (await readComponents()).find((x) => x.designator === op.designator);
      record.replacedValue = reread ? reread.value : null;
      if (record.replacedValue !== op.expected_value) {
        throw new Error('replace landed on ' + JSON.stringify(record.replacedValue) +
          ', expected ' + JSON.stringify(op.expected_value));
      }
      record.ok = true;
    } else if (op.kind === 'setComponentProperty') {
      const got = await eda.sch_SourcePrimitiveComponent.get({ ...idt, designator: op.designator });
      if (!got.ok) throw new Error('component get failed: ' + JSON.stringify(got.error));
      const props = { ...(got.value.properties || {}) };
      for (const key of Object.keys(props)) if (RESERVED.indexOf(key) >= 0) delete props[key];
      Object.assign(props, op.properties);
      const res = await eda.sch_SourcePrimitiveComponent.update(
        { ...idt, primitiveId: got.value.primitiveId, properties: props });
      if (!res.ok) throw new Error('component update failed: ' + JSON.stringify(res.error));
      record.primitiveId = got.value.primitiveId;
      record.ok = true;
    } else if (op.kind === 'setComponentRotation' || op.kind === 'renameDesignator') {
      const source = op.designator || op.source;
      const got = await eda.sch_SourcePrimitiveComponent.get({ ...idt, designator: source });
      if (!got.ok) throw new Error('component get failed for ' + source + ': ' + JSON.stringify(got.error));
      const changes = { ...idt, primitiveId: got.value.primitiveId };
      if (op.kind === 'setComponentRotation') changes.rotation = op.rotation;
      else changes.designator = op.target;
      const res = await eda.sch_SourcePrimitiveComponent.update(changes);
      if (!res.ok) throw new Error('component update failed: ' + JSON.stringify(res.error));
      record.primitiveId = got.value.primitiveId;
      record.ok = true;
    } else if (op.kind === 'setPinNet' || op.kind === 'removePinWire') {
      const comps = await readComponents();
      const comp = comps.find((c) => c.designator === op.designator);
      if (!comp) throw new Error('component ' + op.designator + ' not found on the page');
      const geo = await eda.sch_SourcePin.getGeometry({ ...idt, primitiveId: comp.primitiveId });
      if (!geo.ok) throw new Error('pin geometry failed: ' + JSON.stringify(geo.error));
      const pin = (geo.value || []).find((p) => p.pinNumber === op.pin);
      if (!pin) throw new Error('pin ' + op.pin + ' not found on ' + op.designator);
      // The stub(s) attached to a pin are the wires whose endpoint lands on the pin connection
      // point; 0.25 is the editor's own source-unit coincidence tolerance.  A pin can legitimately
      // carry more than one coincident wire group, so *every* touching wire is renamed/deleted —
      // renaming only one of two coincident groups would leave the pin on its old net.
      const wires = await readWires();
      const touching = wires.filter((w) => {
        const ends = [[w.line[0], w.line[1]], [w.line[2], w.line[3]]];
        return ends.some((p) => Math.abs(p[0] - pin.x) <= 0.25 && Math.abs(p[1] - pin.y) <= 0.25);
      });
      if (touching.length === 0) {
        throw new Error('no wire stub found at ' + op.designator + '.' + op.pin);
      }
      record.wires = touching;
      for (const stub of touching) {
        if (op.kind === 'setPinNet') {
          const res = await eda.sch_PrimitiveWire.modify(stub.primitiveId, { net: op.net });
          if (!res) throw new Error('wire modify returned nothing');
        } else {
          const res = await eda.sch_SourcePrimitiveWire.remove({ ...idt, primitiveId: stub.primitiveId });
          if (!res.ok) throw new Error('wire remove failed: ' + JSON.stringify(res.error));
        }
      }
      record.renamedStubs = touching.length;
      record.ok = true;
    } else if (op.kind === 'addWire') {
      const res = await eda.sch_SourcePrimitiveWire.add({ ...idt, line: op.line, net: op.net });
      if (!res.ok) throw new Error('wire add failed: ' + JSON.stringify(res.error));
      record.ok = true;
    } else if (op.kind === 'renameNet') {
      const wires = await readWires();
      let renamed = 0;
      for (const w of wires) {
        if (w.net === op.source) {
          const res = await eda.sch_PrimitiveWire.modify(w.primitiveId, { net: op.target });
          if (res) renamed++;
        }
      }
      if (renamed === 0) throw new Error('no wire group carried net ' + op.source);
      record.renamed = renamed;
      record.ok = true;
    } else {
      throw new Error('unsupported op kind ' + op.kind);
    }
  } catch (e) {
    record.error = String(e);
    out.errors.push(op.kind + ': ' + String(e));
  }
  return record;
};

// Ops arrive in labelled groups so the ERC effect of each fault is measured on its own: apply a
// group, settle both barriers, then snapshot.  That is what makes "this fault adds no ERC entry"
// a per-fault measurement instead of a paper-wide claim.
for (const group of OPS) {
  const groupResult = { label: group.label, ops: [], error: null };
  for (const op of group.ops) {
    const record = await applyOne(op);
    groupResult.ops.push(record);
    if (!record.ok) { groupResult.error = record.error; break; }
  }
  const groupBarrier = await barrier();
  groupResult.barrier = groupBarrier;
  const groupSnapshot = await snapshot();
  groupResult.snapshot = groupSnapshot;
  out.groups.push(groupResult);
  if (groupResult.error) break;
}

out.barriers = await barrier();
out.after = await snapshot();
out.elapsedMs = Date.now() - t0;
return out;
"""


# ---------------------------------------------------------------------------
# Plans / specs / answer-key dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FaultPlan:
    """One fault's planned edits, computed before any editor call."""

    injector: FaultInjector
    ops: list[Any] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def fault_id(self) -> str:
        return self.injector.fault_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_id": self.fault_id,
            "injector": type(self.injector).__name__,
            "params": dict(self.injector.params),
            "ops": [op.to_dict() for op in self.ops],
            "notes": list(self.notes),
            "error": self.error,
        }


@dataclass
class ExamSpec:
    """Everything needed to build one exam paper."""

    base_board: str = DEFAULT_BASE_BOARD
    paper_name: str = "pfg-paper"
    fault_ids: Sequence[str] = ()
    project_root: str = DEFAULT_PROJECT_ROOT
    work_subdir: str = DEFAULT_WORK_SUBDIR
    seed: int | None = None
    #: How many unrelated components to renumber for the anti-copy variant.
    #:
    #: Net renaming *is* offered (via ``obfuscate``), but only through
    #: :mod:`pcb_fault_gym.obfuscate`, which renames every wire group of a net in one op and verifies
    #: the result is topologically neutral.  The historical
    #: :func:`pcb_fault_gym.faults.build_perturbation_ops` deliberately stays designator-only because
    #: a *partial* net rename fragments a net.
    perturb_designators: int = 2
    #: When set, the paper is a per-student anti-copy variant of this student.
    student_id: str | None = None
    #: Whether to apply the label-obfuscation half of the variant (designators + logic net names).
    obfuscate: bool = False
    cli: EdaCliClient | None = None
    #: Per-fault constructor overrides, keyed by injector class name or fault id.
    fault_params: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    #: When True a paper whose faults move the ERC multiset fails to build.
    require_erc_stealth: bool = True
    #: Accepted relative band around a resistor's healthy value when grading a repair.
    value_tolerance: float = DEFAULT_VALUE_TOLERANCE
    #: Strip original PCB/panel files so students cannot diff Schematic vs healthy PCB.
    strip_pcb: bool = False

    def work_dir(self) -> Path:
        return Path(self.project_root) / self.work_subdir

    def paper_dir(self) -> Path:
        return self.work_dir() / self.paper_name


@dataclass
class StandAnswer:
    """The correct state of one faulted item, plus the recipe that repairs it."""

    fault_id: str
    title: str
    weight: float
    category: str
    repair_ops: list[dict[str, Any]] = field(default_factory=list)
    expected_pin_nets: dict[str, str] = field(default_factory=dict)
    expected_values: dict[str, str] = field(default_factory=dict)
    value_tolerance: dict[str, Any] = field(default_factory=dict)
    expected_rotations: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_id": self.fault_id,
            "title": self.title,
            "weight": self.weight,
            "category": self.category,
            "repair_ops": list(self.repair_ops),
            "expected_pin_nets": dict(self.expected_pin_nets),
            "expected_values": dict(self.expected_values),
            "value_tolerance": dict(self.value_tolerance),
            "expected_rotations": dict(self.expected_rotations),
            "notes": list(self.notes),
        }


@dataclass
class ExamPackage:
    """A built paper: where its files are, plus the verified answer key."""

    paper_name: str
    project_dir: Path
    manifest_path: Path
    answer_key_path: Path
    report_path: Path
    answer_key: dict[str, Any]

    @property
    def project_uri(self) -> str:
        return _uri(self.manifest_path)


# ---------------------------------------------------------------------------
# ERC comparison helpers
# ---------------------------------------------------------------------------


def erc_summary(erc: Any) -> dict[str, Any]:
    """Reduce a verbose ERC result to a comparable, id-free multiset of violations."""
    if isinstance(erc, Mapping):
        return {"unavailable": True, "detail": dict(erc)}
    if not isinstance(erc, list):
        return {"unavailable": True, "detail": str(erc)}
    counts: dict[str, int] = {}
    for item in erc:
        if not isinstance(item, Mapping):
            continue
        rule = str(item.get("rule") or "unknown")
        severity = str(item.get("type") or "unknown")
        key = f"{severity}:{rule}"
        counts[key] = counts.get(key, 0) + 1
    return {"total": len(erc), "by_rule": dict(sorted(counts.items()))}


def erc_signature(erc: Any) -> tuple[Any, ...]:
    """Order-independent ERC fingerprint: the severity+rule multiset, never primitive ids."""
    summary = erc_summary(erc)
    if summary.get("unavailable"):
        return ("unavailable",)
    return tuple(sorted((summary.get("by_rule") or {}).items()))


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def _injector_for(spec: ExamSpec, fault_id: str) -> FaultInjector:
    registered = FAULT_REGISTRY.get(fault_id)
    if registered is None:
        raise BuilderError(f"unknown fault {fault_id!r}; registered: {sorted(FAULT_REGISTRY)}")
    class_name = type(registered).__name__
    params: dict[str, Any] = dict(SEMANTIC_DEFAULTS.get(class_name, {}))
    params.update(dict(spec.fault_params.get(class_name, {})))
    params.update(dict(spec.fault_params.get(fault_id, {})))
    if not params:
        return registered
    try:
        return type(registered)(**params)
    except TypeError as exc:
        raise BuilderError(f"bad parameters for fault {fault_id}: {exc}") from exc


def plan_faults(spec: ExamSpec, board: NetlistGraph) -> list[FaultPlan]:
    """Plan every fault of the paper against the healthy netlist (no editor involved)."""
    plans: list[FaultPlan] = []
    for fault_id in spec.fault_ids:
        injector = _injector_for(spec, fault_id)
        try:
            notes = injector.validate(board)
            ops = injector.plan(board)
        except FaultTargetError as exc:
            plans.append(FaultPlan(injector=injector, error=str(exc)))
            continue
        plans.append(FaultPlan(injector=injector, ops=list(ops), notes=list(notes)))
    return plans


def _touched_names(plans: Sequence[FaultPlan]) -> tuple[set[str], set[str]]:
    """Designators and nets the faults depend on, so perturbation never moves them.

    Derived from the **ops each fault actually planned**, not from a per-class attribute whitelist.
    That matters now the library has twelve classes: a whitelist of known attributes silently misses
    any new injector that addresses its targets differently (measured: ``PFG-HIDDEN-SHORT`` names its
    parts via a ``pair`` attribute, so a whitelist left ``R6`` renamable and the injection then failed
    with "component R6 not found on the page").  Reading the ops is exhaustive by construction — every
    way a fault can touch a name is a field on an op.
    """
    designators: set[str] = set()
    nets: set[str] = set()
    for plan in plans:
        injector = plan.injector
        for op in plan.ops:
            for attr in ("designator", "source"):
                value = getattr(op, attr, None)
                if isinstance(value, str) and value and op.kind != "renameNet":
                    designators.add(value.upper())
            net = getattr(op, "net", None)
            if isinstance(net, str) and net:
                nets.add(net)
            target = getattr(op, "target", None)
            if isinstance(target, str) and target and op.kind == "renameNet":
                nets.add(target)
            # A pin-move op also depends on the net the pin currently sits on.
            if op.kind == "setPinNet" and isinstance(net, str) and net:
                nets.add(net)

        # Attributes that are meaningful even when they do not show up in an op (a fault may read a
        # part only to model its impact), plus the injector-side nets the evidence refers to.
        for attr in ("designator", "current_limit_resistor", "led"):
            value = getattr(injector, attr, None)
            if isinstance(value, str) and value:
                designators.add(value.upper())
        for attr in ("keep_net", "node", "split_name", "merged_name", "target_net", "wrong_net",
                     "ground_net", "moved_pin_net"):
            value = getattr(injector, attr, None)
            if isinstance(value, str) and value:
                nets.add(value)
        for attr in ("pair", "splitters"):
            value = getattr(injector, attr, None)
            if value:
                for item in value:
                    if isinstance(item, (tuple, list)) and item:
                        designators.add(str(item[0]).upper())
        timing_pin = getattr(injector, "timing_node_pin", None)
        if timing_pin:
            designators.add(str(timing_pin[0]).upper())
        single_pin = getattr(injector, "pin", None)
        if isinstance(single_pin, (tuple, list)) and single_pin:
            designators.add(str(single_pin[0]).upper())
        detach = getattr(injector, "detached_pin", None)
        if isinstance(detach, str) and detach:
            designators.add(detach.upper())
        if isinstance(injector, HiddenNodeSplit):
            nets.update({injector.node, injector.split_name})
            designators.update(designator for designator, _ in injector.splitters)
    designators.discard("")
    return designators, nets


# ---------------------------------------------------------------------------
# Netlist replay (the planner's own in-memory simulator)
# ---------------------------------------------------------------------------


def replay_ops(board: NetlistGraph, ops: Iterable[Any]) -> NetlistGraph:
    """Apply declarative ops to a netlist graph in memory.

    This is what makes ``plan()`` testable without the editor, and it lets the builder predict
    a plan's exact netlist delta before anything is written.  It models the *measured* editor
    semantics: a pin's net moves by renaming its wire stub, a two-pin part's pins swap nets by
    rotating it, and a property write only touches the property table.
    """
    components = dict(board.components)
    nets: dict[str, frozenset[PinRef]] = dict(board.nets)
    pin_to_net: dict[PinRef, str] = dict(board.pin_to_net)

    def move_pin(designator: str, pin: str, net: str) -> None:
        nonlocal nets, pin_to_net
        ref = PinRef(designator, pin)
        old = pin_to_net.get(ref)
        if old and old in nets:
            remaining = frozenset(item for item in nets[old] if item != ref)
            if remaining:
                nets[old] = remaining
            else:
                nets.pop(old, None)
        pin_to_net[ref] = net
        nets[net] = frozenset(set(nets.get(net, frozenset())) | {ref})

    def rename_component(source: str, target: str) -> None:
        nonlocal components, nets, pin_to_net
        component = components.pop(source, None)
        if component is None:
            return
        components[target] = ComponentInfo(
            designator=target,
            name=component.name,
            value=component.value,
            lcsc_id=component.lcsc_id,
            footprint=component.footprint,
            pins=component.pins,
            props=component.props,
        )
        nets = {
            net: frozenset(
                PinRef(target, item.pin) if item.designator == source else item
                for item in pins
            )
            for net, pins in nets.items()
        }
        pin_to_net = {
            (PinRef(target, item.pin) if item.designator == source else item): net
            for item, net in pin_to_net.items()
        }

    for op in ops:
        if op.kind == "replaceComponent":
            designator = op.designator.upper()
            component = components.get(designator)
            if component is None:
                continue
            props = dict(component.props)
            props["Value"] = op.expected_value
            props["DeviceName"] = op.device_name
            components[designator] = ComponentInfo(
                designator=component.designator,
                name=op.device_name,
                value=op.expected_value,
                lcsc_id=component.lcsc_id,
                footprint=component.footprint,
                pins=component.pins,
                props=props,
            )
        elif op.kind == "setComponentProperty":
            designator = op.designator.upper()
            component = components.get(designator)
            if component is None:
                continue
            props = dict(component.props)
            props.update(dict(op.properties))
            components[designator] = ComponentInfo(
                designator=component.designator,
                name=component.name,
                value=props.get("Value", component.value),
                lcsc_id=component.lcsc_id,
                footprint=component.footprint,
                pins=component.pins,
                props=props,
            )
        elif op.kind == "setComponentRotation":
            designator = op.designator.upper()
            component = components.get(designator)
            if component is None or len(component.pins) != 2:
                continue
            pins = sorted(component.pins)
            first = pin_to_net.get(PinRef(designator, pins[0]))
            second = pin_to_net.get(PinRef(designator, pins[1]))
            if first and second and first != second:
                move_pin(designator, pins[0], second)
                move_pin(designator, pins[1], first)
        elif op.kind == "setPinNet":
            if op.net:
                move_pin(op.designator, op.pin, op.net)
        elif op.kind == "removePinWire":
            ref = PinRef(op.designator, op.pin)
            old = pin_to_net.pop(ref, None)
            if old and old in nets:
                remaining = frozenset(item for item in nets[old] if item != ref)
                if remaining:
                    nets[old] = remaining
                else:
                    nets.pop(old, None)
        elif op.kind == "addWire":
            # A drawn wire only attaches to geometry it touches; an in-memory model does not know
            # the canvas, so it is treated as a net-existence assertion only.
            continue
        elif op.kind == "renameNet":
            source, target = op.source, op.target
            if source in nets:
                nets[target] = nets.pop(source)
            pin_to_net = {
                item: (target if net == source else net) for item, net in pin_to_net.items()
            }
        elif op.kind == "renameDesignator":
            rename_component(op.source.upper(), op.target.upper())

    return NetlistGraph(
        components=components,
        nets=nets,
        pin_to_net=pin_to_net,
        metadata=dict(board.metadata),
    )


# ---------------------------------------------------------------------------
# Evidence and standard answers
# ---------------------------------------------------------------------------


def _evidence_for(
    plan: FaultPlan,
    paper_healthy: NetlistGraph,
    faulty: NetlistGraph,
    *,
    erc_healthy: Any,
    erc_faulty: Any,
) -> FaultEvidence:
    """Per-fault evidence: the delta that *this fault's ops alone* produce.

    Comparing the whole faulty paper against the healthy baseline would attribute every fault's
    damage to every fault (each one would list all of them).  Attribution has to isolate: replay
    just this plan's ops on the healthy baseline and diff that against the baseline.  The replayed
    snapshot is a plan-level projection, while the measured paper supplies the ERC facts and the
    proof that all planned deltas are actually present in the real paper.
    """
    projected = replay_ops(paper_healthy, plan.ops)
    report = compare_pin_net_pairs(projected, paper_healthy)
    evidence = FaultEvidence(
        fault_id=plan.injector.fault_id,
        category=plan.injector.category,
        title=plan.injector.title,
        weight=plan.injector.weight,
        symptom=plan.injector.symptom,
        concealment=plan.injector.concealment,
        ops=[op.to_dict() for op in plan.ops],
        missing_connections=[
            {"a": str(conn.a), "b": str(conn.b), "net": conn.net}
            for conn in report.missing_connections
        ],
        extra_connections=[
            {"a": str(conn.a), "b": str(conn.b), "net": conn.net}
            for conn in report.extra_connections
        ],
        value_changes=[item.to_dict() for item in report.component_diffs if item.kind == "value"],
        component_changes=[
            item.to_dict() for item in report.component_diffs if item.kind != "value"
        ],
        impact=plan.injector.impact(paper_healthy),
        notes=list(plan.notes),
    )
    # The projection must be realised by the real paper: every projected difference has to show
    # up in the measured faulty paper, otherwise the evidence would describe a fault that the
    # exam does not actually contain.
    measured = compare_pin_net_pairs(faulty, paper_healthy)
    measured_missing = {(str(c.a), str(c.b)) for c in measured.missing_connections}
    measured_extra = {(str(c.a), str(c.b)) for c in measured.extra_connections}
    projected_missing = {(str(c.a), str(c.b)) for c in report.missing_connections}
    projected_extra = {(str(c.a), str(c.b)) for c in report.extra_connections}
    unrealised = sorted(
        (projected_missing - measured_missing) | (projected_extra - measured_extra)
    )
    measured_values = {d.designator for d in measured.component_diffs if d.kind == "value"}
    projected_values = {d.designator for d in report.component_diffs if d.kind == "value"}
    unrealised_values = sorted(projected_values - measured_values)
    evidence.stealth = {
        "visible_to_erc": erc_signature(erc_healthy) != erc_signature(erc_faulty),
        "erc_identical": erc_signature(erc_healthy) == erc_signature(erc_faulty),
        "erc_healthy": erc_summary(erc_healthy),
        "erc_faulty": erc_summary(erc_faulty),
        "realised_in_paper": not unrealised and not unrealised_values,
        "unrealised_projected_differences": unrealised,
        "unrealised_projected_values": unrealised_values,
    }
    return evidence


def _stand_answer(
    plan: FaultPlan, paper_healthy: NetlistGraph, tolerance: float = DEFAULT_VALUE_TOLERANCE
) -> StandAnswer:
    """Derive the standard answer (expected state + repair recipe) for one fault."""
    injector = plan.injector
    touched: set[str] = set()
    for op in plan.ops:
        designator = getattr(op, "designator", None)
        if designator:
            touched.add(str(designator).upper())
    if isinstance(injector, HiddenNodeSplit):
        touched.update(designator for designator, _ in injector.splitters)
    timing_pin = getattr(injector, "timing_node_pin", None)
    if timing_pin:
        touched.add(str(timing_pin[0]).upper())

    expected_pin_nets: dict[str, str] = {}
    for designator in sorted(touched):
        component = paper_healthy.components.get(designator)
        if component is None:
            continue
        for pin in sorted(component.pins):
            net = paper_healthy.net_of(PinRef(designator, pin))
            if net:
                expected_pin_nets[f"{designator}.{pin}"] = net

    expected_values = {
        designator: paper_healthy.components[designator].value
        for designator in sorted(touched)
        if designator in paper_healthy.components
        and paper_healthy.components[designator].value
    }
    expected_rotations = {
        designator: injector.healthy_rotation
        for designator in [getattr(injector, "designator", None)]
        if isinstance(injector, PolarityReversal) and designator
    }

    value_tolerance: dict[str, Any] = {}
    repair_ops: list[dict[str, Any]] = []
    notes: list[str] = list(plan.notes)

    if isinstance(injector, TimingResistorTamper):
        designator = injector.designator
        healthy_text = paper_healthy.components[designator].value
        healthy_ohms = parse_ohms(healthy_text)
        injected_text = (
            plan.ops[0].to_dict().get("expected_value")
            if plan.ops and plan.ops[0].kind == "replaceComponent"
            else None
        )
        value_tolerance = {
            designator: {
                "kind": "resistance",
                "nominal_ohms": healthy_ohms,
                "nominal_text": healthy_text,
                # An equivalent-value repair lands on the same E24 position: ±10 % covers a
                # genuine "same value, other vendor" swap and rejects the ×2.2 tamper, which is
                # a +120 % error.
                "accepted_relative_band": tolerance,
                "injected_text": injected_text,
                "injected_device": (
                    plan.ops[0].to_dict().get("device_name")
                    if plan.ops and plan.ops[0].kind == "replaceComponent"
                    else None
                ),
                "why": (
                    f"the paper carries a real ×~{injector.tamper_factor:g} part "
                    f"(a {100.0 * (injector.tamper_factor - 1.0):.0f} % error); an equivalent "
                    f"part stays inside {100.0 * tolerance:.0f} %"
                ),
            }
        }
        repair_ops = [
            {
                "kind": "setComponentProperty",
                "designator": designator,
                "properties": {"Value": healthy_text},
                "accepts_equivalent": (
                    "any resistance within accepted_relative_band of the nominal value"
                ),
            }
        ]
    elif isinstance(injector, PolarityReversal):
        designator = injector.designator
        pins = sorted(paper_healthy.components[designator].pins)
        repair_ops = [
            {
                "kind": "setComponentRotation",
                "designator": designator,
                "rotation": injector.healthy_rotation,
            },
            {
                "kind": "setPinNet",
                "designator": designator,
                "pin": pins[0],
                "net": expected_pin_nets.get(f"{designator}.{pins[0]}"),
                "description": "equivalent repair: swap the two pin nets back",
            },
            {
                "kind": "setPinNet",
                "designator": designator,
                "pin": pins[1],
                "net": expected_pin_nets.get(f"{designator}.{pins[1]}"),
                "description": "equivalent repair: swap the two pin nets back",
            },
        ]
        tolerance = tolerance  # keep signature symmetric; polarity has no value rule
        notes.append(
            "equivalent repair accepted: rotating the part back and swapping its two pin nets "
            "both restore the same pin-to-net relation, which is what the grader scores"
        )
    elif isinstance(injector, HiddenNodeSplit):
        repair_ops = [
            {
                "kind": "setPinNet",
                "designator": designator,
                "pin": pin,
                "net": injector.node,
                "description": "rejoin the split stub onto the original node",
            }
            for designator, pin in injector.splitters
        ]
        notes.append(
            "equivalent repair accepted: draw a wire joining the two sub-nets, or place a net "
            "label with the original name on both"
        )

    return StandAnswer(
        fault_id=injector.fault_id,
        title=injector.title,
        weight=injector.weight,
        category=injector.category,
        repair_ops=repair_ops,
        expected_pin_nets=expected_pin_nets,
        expected_values=expected_values,
        value_tolerance=value_tolerance,
        expected_rotations=expected_rotations,
        notes=notes,
    )


def normalize_labels(
    graph: NetlistGraph,
    *,
    designator_aliases: Mapping[str, str] | None = None,
    net_aliases: Mapping[str, str] | None = None,
) -> NetlistGraph:
    """Undo a label-only perturbation so two papers can be compared by their circuit.

    The anti-copy hook renames components and nets, which changes identity without changing the
    circuit.  Normalising the aliases back before comparing is what lets the neutrality gate
    assert "labels only" without weakening into "same number of things".
    """
    des_map = {
        str(target).upper(): str(source).upper()
        for source, target in (designator_aliases or {}).items()
    }
    net_map = {
        str(target): str(source) for source, target in (net_aliases or {}).items()
    }
    if not des_map and not net_map:
        return graph

    components: dict[str, ComponentInfo] = {}
    for designator, component in graph.components.items():
        name = des_map.get(designator, designator)
        components[name] = ComponentInfo(
            designator=name,
            name=component.name,
            value=component.value,
            lcsc_id=component.lcsc_id,
            footprint=component.footprint,
            pins=component.pins,
            props=component.props,
        )
    pin_to_net: dict[PinRef, str] = {}
    for pin, net in graph.pin_to_net.items():
        renamed = PinRef(des_map.get(pin.designator, pin.designator), pin.pin)
        pin_to_net[renamed] = net_map.get(net, net)
    grouped: dict[str, set[PinRef]] = {}
    for pin, net in pin_to_net.items():
        grouped.setdefault(net, set()).add(pin)
    return NetlistGraph(
        components=components,
        nets={net: frozenset(pins) for net, pins in grouped.items()},
        pin_to_net=pin_to_net,
        metadata=dict(graph.metadata),
    )


def _perturbation_aliases(perturb_ops: Sequence[Any]) -> tuple[dict[str, str], dict[str, str]]:
    designator_aliases = {
        op.source: op.target for op in perturb_ops if op.kind == "renameDesignator"
    }
    net_aliases = {op.source: op.target for op in perturb_ops if op.kind == "renameNet"}
    return designator_aliases, net_aliases


# ---------------------------------------------------------------------------
# Build gates
# ---------------------------------------------------------------------------


def netlist_diff(a: NetlistGraph, b: NetlistGraph) -> dict[str, Any]:
    """Diff ``a`` (prediction) against ``b`` (truth) in JSON form, for gates and reports."""
    report = compare_pin_net_pairs(a, b)
    return {
        "f1": round(report.f1, 6),
        "precision": round(report.precision, 6),
        "recall": round(report.recall, 6),
        "missing_connections": [
            {"a": str(conn.a), "b": str(conn.b), "net": conn.net}
            for conn in report.missing_connections
        ],
        "extra_connections": [
            {"a": str(conn.a), "b": str(conn.b), "net": conn.net}
            for conn in report.extra_connections
        ],
        "value_changes": [item.to_dict() for item in report.component_diffs if item.kind == "value"],
        "component_changes": [
            item.to_dict() for item in report.component_diffs if item.kind != "value"
        ],
        "component_count": {"a": len(a.components), "b": len(b.components)},
        "net_count": {"a": len(a.nets), "b": len(b.nets)},
    }


def _only_expected_delta(
    baseline: NetlistGraph, actual: NetlistGraph, expected: Mapping[str, Any]
) -> list[str]:
    """Return *unexpected* differences between ``actual`` and ``baseline`` (empty list is good)."""
    diff = netlist_diff(actual, baseline)
    problems: list[str] = []
    if diff["component_count"]["a"] != diff["component_count"]["b"]:
        problems.append(f"component count drifted: {diff['component_count']}")

    def pairs(items: Iterable[Mapping[str, str]]) -> set[tuple[str, str]]:
        return {(item["a"], item["b"]) for item in items}

    expected_missing = pairs(expected.get("missing_connections", []))
    expected_extra = pairs(expected.get("extra_connections", []))
    actual_missing = pairs(diff["missing_connections"])
    actual_extra = pairs(diff["extra_connections"])
    if actual_missing != expected_missing:
        problems.append(
            f"missing-connection delta differs: expected {sorted(expected_missing)}, "
            f"got {sorted(actual_missing)}"
        )
    if actual_extra != expected_extra:
        problems.append(
            f"extra-connection delta differs: expected {sorted(expected_extra)}, "
            f"got {sorted(actual_extra)}"
        )
    expected_values = {
        item["designator"]: item["truth"] for item in expected.get("value_changes", [])
    }
    actual_values = {item["designator"]: item["truth"] for item in diff["value_changes"]}
    if actual_values != expected_values:
        problems.append(f"value delta differs: expected {expected_values}, got {actual_values}")
    return problems


def _expected_delta(
    plans: Sequence[FaultPlan], paper_healthy: NetlistGraph
) -> dict[str, Any]:
    """Predict the baseline→faulty diff by replaying the planned ops in memory."""
    replayed = replay_ops(paper_healthy, [op for plan in plans for op in plan.ops])
    diff = netlist_diff(replayed, paper_healthy)
    return {
        "missing_connections": diff["missing_connections"],
        "extra_connections": diff["extra_connections"],
        "value_changes": diff["value_changes"],
        "component_changes": diff["component_changes"],
        "replayed_netlist": replayed.to_dict(),
    }


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def _open_and_read(
    cli: EdaCliClient, manifest: Path, *, timeout_ms: int = 300000
) -> dict[str, Any]:
    """Open a session, run the read-only probe, and always destroy the session."""
    session = cli.open_session(path=_uri(manifest), headless=True)
    try:
        return cli.invoke(session["sessionId"], _JS_READ_ONLY, timeout_ms=timeout_ms)
    finally:
        cli.close_all_opened()


def _apply_ops(
    cli: EdaCliClient,
    manifest: Path,
    groups: Sequence[Mapping[str, Any]],
    *,
    timeout_ms: int = 900000,
) -> dict[str, Any]:
    """Open a session, apply the ops group by group, and always destroy the session.

    A "group" is a labelled list of ops plus a snapshot taken after it settles.  The builder uses
    one group per fault so each fault's ERC footprint is measured in isolation.
    """
    session = cli.open_session(path=_uri(manifest), headless=True)
    try:
        return cli.invoke(
            session["sessionId"],
            _JS_APPLY_OPS,
            args={"ops": [dict(group) for group in groups]},
            timeout_ms=timeout_ms,
        )
    finally:
        cli.close_all_opened()


def apply_schematic_ops(
    cli: EdaCliClient,
    manifest: str | Path,
    groups: Sequence[Mapping[str, Any]],
    *,
    timeout_ms: int = 900000,
) -> dict[str, Any]:
    """Apply labelled groups of declarative ops to a paper and return the measured result.

    This is the public entry point for *repairing* a paper — the reference answer sheets and any
    external tool use it.  It is the same executor the builder uses for injection, so a repair is
    exercised against exactly the semantics the injection was verified with.  Each group is
    settled and snapshotted, so a caller can attribute an effect to a group.  The session is always
    destroyed.
    """
    return _apply_ops(cli, Path(manifest), groups, timeout_ms=timeout_ms)


def build_exam(
    spec: ExamSpec,
    *,
    out_dir: str | Path | None = None,
    verbose: bool = True,
) -> ExamPackage:
    """Build one exam paper end to end and return its package with the verified answer key."""
    if not spec.fault_ids:
        raise BuilderError("an exam needs at least one fault id")
    started = time.time()
    cli = spec.cli or EdaCliClient.detect()
    paper_dir = spec.paper_dir()
    out_path = Path(out_dir) if out_dir else paper_dir
    out_path.mkdir(parents=True, exist_ok=True)

    base_dir = resolve_project_folder(spec.base_board)
    _log(verbose, f"[1/7] hashing the original board {base_dir}")
    original_before = project_tree_hash(base_dir)

    _log(verbose, f"[2/7] copying the board to {paper_dir}")
    manifest = copy_board(base_dir, paper_dir)
    pcb_strip_info = strip_pcb_documents(paper_dir) if spec.strip_pcb else None

    report: dict[str, Any] = {
        "schema": ANSWER_KEY_SCHEMA,
        "gym_version": __version__,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "paper_name": spec.paper_name,
        "base_board": {
            "path": _uri(base_dir),
            "file_count": len(original_before),
            "sha256_all_files": tree_fingerprint(original_before),
        },
        "paper_project": {
            "dir": _uri(paper_dir),
            "manifest": _uri(manifest),
            "pcb_stripped": pcb_strip_info,
        },
        "faults_requested": list(spec.fault_ids),
        "gates": {},
        "warnings": [],
        "timings": {},
    }

    # --- pass 1: healthy snapshot + planning -------------------------------------------
    _log(verbose, "[3/7] opening the healthy copy and snapshotting it")
    healthy = _open_and_read(cli, manifest)
    if healthy.get("state") != "ready":
        raise BuilderError(f"the healthy copy did not open: state={healthy.get('state')!r}")
    healthy_graph = parse_jlceda_netlist(healthy["snapshot"]["netlist"])
    report["timings"]["healthy_read_s"] = round(time.time() - started, 2)
    report["warnings"].extend(healthy.get("warnings") or [])
    report["healthy"] = {
        "identity": healthy.get("identity"),
        "components": len(healthy_graph.components),
        "nets": len(healthy_graph.nets),
        "connected_pins": len(healthy_graph.pins()),
        "erc": erc_summary(healthy["snapshot"]["erc"]),
        "wire_count": len(healthy["snapshot"].get("wires") or []),
        "netlist": healthy_graph.to_dict(),
    }

    _log(verbose, "[4/7] planning faults against the healthy netlist")
    plans = plan_faults(spec, healthy_graph)
    failed = [plan for plan in plans if plan.error]
    if failed:
        raise BuilderError(
            "fault planning failed on this board: "
            + "; ".join(f"{plan.fault_id}: {plan.error}" for plan in failed)
        )
    report["plans"] = [plan.to_dict() for plan in plans]
    touched_designators, touched_nets = _touched_names(plans)
    # Perturbation must not renumber any component that a fault's evaluation depends on, and it
    # must not touch the members of a faulted net either (their designators appear in the fault's
    # evidence and in the standard answer's expected pin map).
    touched_net_members = {
        pin.designator for net in touched_nets for pin in healthy_graph.pins_of_net(net)
    }
    touched_net_members |= {
        pin.designator
        for pin in healthy_graph.pins()
        if pin.designator in touched_designators
    }

    # --- pass 2: perturbation only (labels), measured on the editor --------------------
    #
    # Two sources of label changes, and they are deliberately separate:
    #
    # * the historical ``build_perturbation_ops`` (designator-only, a couple of parts), kept for
    #   callers that only pass ``seed``;
    # * the full per-student variant from :mod:`pcb_fault_gym.obfuscate`, which renumbers every
    #   non-fault part *and* remaps every non-rail logic net.  Switching it on requires
    #   ``student_id`` so the paper is reproducible from the student alone.
    #
    # Both are label-only, and the neutrality gate below measures that rather than trusting it.
    perturb_ops: list[Any] = []
    obfuscation_plan = None
    if spec.obfuscate:
        from .obfuscate import ObfuscationError, build_obfuscation_plan

        if not spec.student_id:
            raise BuilderError("--obfuscate requires a student id so the variant is reproducible")
        try:
            obfuscation_plan = build_obfuscation_plan(
                healthy_graph,
                student_id=spec.student_id,
                seed=spec.seed if spec.seed is not None else 0,
                exclude_designators=sorted(touched_designators | touched_net_members),
                exclude_nets=sorted(touched_nets),
            )
        except ObfuscationError as exc:
            raise BuilderError(f"anti-copy variant could not be built: {exc}") from exc
        perturb_ops = list(obfuscation_plan.ops)
    if not perturb_ops and spec.seed is not None:
        perturb_ops = build_perturbation_ops(
            healthy_graph,
            seed=spec.seed,
            designator_count=spec.perturb_designators,
            exclude_designators=sorted(touched_designators | touched_net_members),
        )

    if perturb_ops:
        _log(verbose, f"[5/7] applying {len(perturb_ops)} anti-copy label change(s)")
        perturbed = _apply_ops(
            cli, manifest, [{"label": "perturbation", "ops": [op.to_dict() for op in perturb_ops]}]
        )
        if perturbed.get("errors"):
            raise BuilderError(
                "anti-copy perturbation failed: " + "; ".join(perturbed["errors"][:4])
            )
        report["warnings"].extend(perturbed.get("warnings") or [])
        paper_healthy_graph = parse_jlceda_netlist(perturbed["after"]["netlist"])
        paper_healthy_erc = perturbed["after"]["erc"]
        if perturbed.get("before") is not None:
            pre_perturbation = parse_jlceda_netlist(perturbed["before"]["netlist"])
        else:  # pragma: no cover - the session always snapshots before applying ops
            pre_perturbation = healthy_graph
        des_aliases, net_aliases = _perturbation_aliases(perturb_ops)
        normalized = normalize_labels(
            paper_healthy_graph,
            designator_aliases=des_aliases,
            net_aliases=net_aliases,
        )
        if not is_topologically_equivalent(normalized, pre_perturbation):
            raise BuilderError(
                "anti-copy perturbation changed connectivity; it must be label-only"
            )
        perturbation_diffs = compare_pin_net_pairs(normalized, pre_perturbation)
        # ``Designator`` is part of the component's property table and is exactly what this
        # perturbation changes, so a diff that reports "Designator changed" is reporting the
        # normalisation itself, not a circuit change.  Every other component diff is a failure.
        real_diffs = [
            item
            for item in perturbation_diffs.component_diffs
            if not (item.kind == "attribute" and set(item.predicted or {}) == {"Designator"})
        ]
        if real_diffs:
            raise BuilderError(
                "anti-copy perturbation changed component data: "
                + json.dumps([d.to_dict() for d in real_diffs][:3], ensure_ascii=False)
            )
        report["gates"]["perturbation_neutral"] = {
            "ops": [op.to_dict() for op in perturb_ops],
            "topologically_equivalent": True,
            "component_diffs": 0,
            "ignored_label_diffs": len(
                [
                    item
                    for item in perturbation_diffs.component_diffs
                    if item.kind == "attribute"
                    and set(item.predicted or {}) == {"Designator"}
                ]
            ),
            "normalisation": {
                "designator_aliases": des_aliases,
                "net_aliases": net_aliases,
            },
            "note": "labels only; a connectivity-based score cannot move",
        }
        report["perturbation"] = {
            "seed": spec.seed,
            "ops": [op.to_dict() for op in perturb_ops],
            "designator_aliases": des_aliases,
            "net_aliases": net_aliases,
        }
    else:
        paper_healthy_graph = healthy_graph
        paper_healthy_erc = healthy["snapshot"]["erc"]
        report["perturbation"] = None

    # --- pass 3: fault injection -------------------------------------------------------
    fault_ops = [op for plan in plans for op in plan.ops]
    _log(verbose, f"[6/7] injecting {len(fault_ops)} fault op(s) in {len(plans)} group(s)")
    injected = _apply_ops(
        cli,
        manifest,
        [
            {"label": plan.fault_id, "ops": [op.to_dict() for op in plan.ops]}
            for plan in plans
        ],
    )
    report["timings"]["injection_s"] = round(time.time() - started, 2)
    report["warnings"].extend(injected.get("warnings") or [])
    if injected.get("errors"):
        raise BuilderError("fault injection failed: " + "; ".join(injected["errors"][:4]))
    barriers = injected.get("barriers") or {}
    if not (barriers.get("persistOk") and barriers.get("consistentOk")):
        raise BuilderError(
            "write barriers did not settle: " + json.dumps(barriers, ensure_ascii=False)[:400]
        )
    report["gates"]["write_barriers"] = {
        "persist_ok": bool(barriers.get("persistOk")),
        "consistent_ok": bool(barriers.get("consistentOk")),
        "ops": [
            {"group": group.get("label"), "kind": rec.get("kind"), "ok": rec.get("ok")}
            for group in injected.get("groups", [])
            for rec in group.get("ops", [])
        ],
        "per_group_barriers": [
            {
                "group": group.get("label"),
                "persist_ok": bool((group.get("barrier") or {}).get("persistOk")),
                "consistent_ok": bool((group.get("barrier") or {}).get("consistentOk")),
            }
            for group in injected.get("groups", [])
        ],
    }
    # Per-fault ERC measurements: each group's snapshot is taken right after that fault's ops
    # settle, so concealment is a measurement of that fault, not of the whole paper.
    group_erc: dict[str, Any] = {}
    group_netlists: dict[str, Any] = {}
    for group in injected.get("groups", []):
        label = str(group.get("label") or "")
        snapshot = group.get("snapshot") or {}
        if label:
            group_erc[label] = snapshot.get("erc")
            group_netlists[label] = snapshot.get("netlist")
    injected_graph = parse_jlceda_netlist(injected["after"]["netlist"])
    injected_graph = _align_perturbation(injected_graph, perturb_ops)
    in_session_delta = netlist_diff(injected_graph, paper_healthy_graph)

    # --- pass 4: reopen from disk and verify -------------------------------------------
    _log(verbose, "[7/7] reopening the paper from disk to prove the file is not corrupt")
    reopen_started = time.time()
    reopened = _open_and_read(cli, manifest)
    report["timings"]["reopen_s"] = round(time.time() - reopen_started, 2)
    report["warnings"].extend(reopened.get("warnings") or [])
    if reopened.get("state") != "ready":
        raise BuilderError(f"the paper did not reopen cleanly: state={reopened.get('state')!r}")
    reopened_graph = parse_jlceda_netlist(reopened["snapshot"]["netlist"])
    erc_reopened = reopened["snapshot"]["erc"]

    reopen_identity = reopened.get("identity") or {}
    healthy_identity = healthy.get("identity") or {}
    if reopen_identity.get("projectId") != healthy_identity.get("projectId"):
        raise BuilderError(
            "reopened project identity does not match the copy: "
            f"{reopen_identity} vs {healthy_identity}"
        )
    missing_components = sorted(set(injected_graph.components) - set(reopened_graph.components))
    extra_components = sorted(set(reopened_graph.components) - set(injected_graph.components))
    if missing_components or extra_components:
        raise BuilderError(
            f"reopened component set differs from the injected state: "
            f"missing={missing_components} extra={extra_components}"
        )
    session_vs_reopen = netlist_diff(reopened_graph, injected_graph)
    if session_vs_reopen["f1"] != 1.0:
        raise BuilderError(
            "the reopened paper does not reproduce the injected netlist: "
            + json.dumps(session_vs_reopen, ensure_ascii=False)[:600]
        )

    expected = _expected_delta(plans, paper_healthy_graph)
    unexpected = _only_expected_delta(paper_healthy_graph, reopened_graph, expected)
    if unexpected:
        raise BuilderError(
            "the paper contains differences beyond the planned faults: " + "; ".join(unexpected)
        )

    original_gate = _original_untouched(base_dir, original_before)
    if not original_gate["untouched"]:
        raise BuilderError(
            "the user's original board changed during the build: "
            + json.dumps(original_gate, ensure_ascii=False)
        )
    report["gates"]["paper_reopens"] = {
        "state": reopened.get("state"),
        "tree_ready": reopened.get("treeReady"),
        "component_count": len(reopened_graph.components),
        "net_count": len(reopened_graph.nets),
        "netlist_identical_to_injected": True,
        "only_expected_faults": True,
        "session_vs_reopen": session_vs_reopen,
        "in_session_delta": in_session_delta,
        "expected_delta": {
            "missing_connections": expected["missing_connections"],
            "extra_connections": expected["extra_connections"],
            "value_changes": expected["value_changes"],
        },
    }
    report["gates"]["original_untouched"] = original_gate

    # --- evidence + answers ------------------------------------------------------------
    evidence: list[FaultEvidence] = []
    stand_answers: list[StandAnswer] = []
    # Walk the per-fault ERC snapshots in injection order so each fault is compared against the
    # state immediately *before* it was injected.  That is the only honest way to say "this fault
    # added no ERC entry": comparing against the paper baseline would mask a later fault behind an
    # earlier one's damage, and comparing against the final paper attributes everything to one.
    erc_cursor = paper_healthy_erc
    for plan in plans:
        group_erc_value = group_erc.get(plan.fault_id)
        evidence.append(
            _evidence_for(
                plan,
                paper_healthy_graph,
                reopened_graph,
                erc_healthy=erc_cursor,
                erc_faulty=group_erc_value if group_erc_value is not None else erc_cursor,
            )
        )
        stand_answers.append(_stand_answer(plan, paper_healthy_graph, spec.value_tolerance))
        if group_erc_value is not None:
            erc_cursor = group_erc_value

    unrealised = [
        item
        for item in evidence
        if not item.stealth.get("realised_in_paper", True)
    ]
    if unrealised:
        raise BuilderError(
            "planned fault deltas were not realised in the built paper: "
            + "; ".join(
                f"{item.fault_id} "
                f"(missing={item.stealth.get('unrealised_projected_differences')}, "
                f"values={item.stealth.get('unrealised_projected_values')})"
                for item in unrealised
            )
        )

    erc_visible = [item for item in evidence if item.visible_to_erc]
    # "Silent" for the gym means: the editor's checks produce no *new* violation at all.  Every
    # shipped fault achieves that by construction (a real part swap, a rotation, a wire-group
    # rename), so the build gate is strict.
    severity_of_new_rules: dict[str, str] = {}
    for item in evidence:
        before = (item.stealth.get("erc_healthy") or {}).get("by_rule") or {}
        after = (item.stealth.get("erc_faulty") or {}).get("by_rule") or {}
        for rule, count in after.items():
            if count > (before.get(rule) or 0):
                severity_of_new_rules[rule] = item.fault_id
    concealment = {
        "faults_total": len(evidence),
        "faults_invisible_to_erc": len(evidence) - len(erc_visible),
        "concealment_rate": (
            round((len(evidence) - len(erc_visible)) / len(evidence), 6) if evidence else 0.0
        ),
        "visible_fault_ids": [item.fault_id for item in erc_visible],
        "new_erc_rules": dict(sorted(severity_of_new_rules.items())),
        "erc_baseline": erc_summary(paper_healthy_erc),
        "erc_reopened_paper": erc_summary(erc_reopened),
        "method": (
            "per fault: the ERC violation multiset (severity:rule counts, primitive ids ignored) "
            "is snapshotted immediately before and immediately after that fault's ops settle in "
            "the injection session; a fault counts as hidden only when it adds no new "
            "severity:rule entry"
        ),
        "distinction": (
            "the gym's stealth criterion is stricter than an error-only gate: these faults add "
            "no ERC entry at all, not merely no error"
        ),
    }
    report["stealth"] = concealment
    if spec.require_erc_stealth and erc_visible:
        raise BuilderError(
            "faults visible to ERC on a stealth paper: "
            + ", ".join(item.fault_id for item in erc_visible)
        )

    total_weight = sum(item.weight for item in evidence)
    report["acceptance"] = {
        "paper_opens_after_injection": True,
        "only_expected_faults": True,
        "original_untouched": bool(original_gate["untouched"]),
        "concealment_rate": concealment["concealment_rate"],
        "faults": len(evidence),
        "total_weight": total_weight,
        "ok": True,
    }

    answer_key = {
        "schema": ANSWER_KEY_SCHEMA,
        "gym_version": __version__,
        "built_at": report["built_at"],
        "paper_name": spec.paper_name,
        "project_dir": _uri(paper_dir),
        "manifest": _uri(manifest),
        "total_weight": total_weight,
        "grading": {
            "pass_score": 100.0,
            "connectivity_metric": "unordered same-net pin pairs; net names are ignored",
            "value_tolerance_relative": spec.value_tolerance,
            "checks": [
                "netlist connectivity against the standard-answer netlist",
                "component value rules with an accepted tolerance band",
                "per-fault attribution, so a partially repaired paper scores partially",
                "extra/missing connection and wrong-value diagnostics for feedback",
            ],
        },
        "healthy_netlist": paper_healthy_graph.to_dict(),
        # For an obfuscated paper the baseline above is the *variant's* namespace (the paper the
        # student received).  Recording that explicitly is what tells the grader not to translate an
        # already-variant submission; without it the grader would shift every designator to an
        # upstream name the baseline does not carry and call the paper structurally broken.
        "obfuscated_netlist": (
            paper_healthy_graph.to_dict() if obfuscation_plan is not None else None
        ),
        "perturbation": report.get("perturbation"),
        # The per-student variant's label translation tables.  Absent (``None``) for a plain paper,
        # which is what keeps the un-obfuscated grading path byte-identical.
        "obfuscation_map": (
            obfuscation_plan.answer_key_record() if obfuscation_plan is not None else None
        ),
        "student": (
            {
                "student_id": spec.student_id,
                "seed": spec.seed,
                "obfuscated": bool(obfuscation_plan),
                "variant_neutral": (obfuscation_plan.neutral if obfuscation_plan else None),
            }
            if spec.student_id
            else None
        ),
        "faults": [item.to_dict() for item in evidence],
        "standard_answers": [item.to_dict() for item in stand_answers],
        "stealth": concealment,
        "verification": {
            "paper_reopens": report["gates"].get("paper_reopens"),
            "original_untouched": original_gate,
            "write_barriers": report["gates"].get("write_barriers"),
            "perturbation_neutral": report["gates"].get("perturbation_neutral"),
        },
        "base_board": report["base_board"],
    }

    key_path = out_path / "answer_key.json"
    report_path = out_path / "build_report.json"
    key_path.write_text(json.dumps(answer_key, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["timings"]["total_s"] = round(time.time() - started, 2)
    return ExamPackage(
        paper_name=spec.paper_name,
        project_dir=paper_dir,
        manifest_path=manifest,
        answer_key_path=key_path,
        report_path=report_path,
        answer_key=answer_key,
    )


def _align_perturbation(graph: NetlistGraph, perturb_ops: Sequence[Any]) -> NetlistGraph:
    """The injection pass reads the paper *after* the label changes, so nothing to align.

    Kept as an explicit hook: if a future editor version ever re-materialises designators on
    reopen, this is the single place to map the paper's aliases back onto the plan's namespace.
    """
    return graph


def _original_untouched(base_dir: Path, before: Mapping[str, str]) -> dict[str, Any]:
    after = project_tree_hash(base_dir)
    diff = tree_diff(before, after)
    untouched = not (diff["added"] or diff["removed"] or diff["changed"])
    return {
        "path": _uri(base_dir),
        "untouched": untouched,
        "file_count": len(after),
        "diff": diff,
        "sha256_before": tree_fingerprint(before),
        "sha256_after": tree_fingerprint(after),
    }
"""
env/masking.py

Policy table (sensitivity class x threat posture -> tier floor) and
structural action masking (PLAN.md §4 architecture diagram, Hard Rule
2). Owned by Person B (split.md §1).

Hard Rule 2: floors are enforced by action masking in the environment,
not by reward penalties. Threat signals may only *raise* floors --
this module must never accept a signal path that could lower one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from env.contracts import (
    N_ACTIONS,
    Action,
    ActionMask,
    KeyType,
    Request,
    SensitivityClass,
    ThreatPosture,
)


def load_key_lifetime_config(path: str | Path | None = None) -> dict[str, float]:
    """Read the `key_lifetime:` block out of `configs/default.yaml`.

    `max_key_age_steps` (the SP 800-57-derived cap `L`) belongs in
    config, not as a literal in `env/environment.py` or test code --
    mirrors `env.pool_sim.load_pool_config`.
    """
    if path is None:
        path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)
    return config["key_lifetime"]


# ---------------------------------------------------------------------------
# (class x posture) -> floor table.
#
# RECALIBRATED 2026-09-14 (prior placeholder values replaced with values
# grounded in real, citable standards -- a capstone review had flagged
# the previous cell values as arbitrary/hardcoded with no justification).
# The table's STRUCTURE (this dict shape, the lookup mechanism in
# `PolicyTable.floor` below, and the monotonicity guarantee) is
# unchanged by this recalibration -- only the 12 cell values and their
# documentation changed. Full per-cell reasoning lives in
# `_FLOOR_TABLE_CALIBRATION` immediately below this dict (one entry per
# cell, each explicitly labeled "citation_with_judgment", "citation", or
# "judgment" -- see that dict's own docstring) and in PROGRESS.md's
# 2026-09-14 session entry (before/after table + full writeup).
#
# Honesty note, load-bearing for how to read `_FLOOR_TABLE_CALIBRATION`:
# none of the four standards cited anywhere in this module (NIST FIPS
# 203; NIST SP 800-57 Part 1 Rev. 5; NSA/CNSA 2.0; ETSI GS QKD 014
# V1.1.1) literally defines a 4-sensitivity-class x 3-posture -> tier
# grid -- that structure is this project's own design. A citation
# attached to a cell means "this standard directly dictates or strongly
# implies this cell's specific value"; most cells instead carry a
# "judgment" label, meaning "a defensible engineering choice informed
# by, but not required by, the cited standard(s)." Both labels are
# honest outcomes here -- do not read a "judgment" label as a defect.
#
# Only ONE cell's VALUE actually changed in this recalibration:
# (S3, CALM): SERVE_PQC -> SERVE_HYBRID (see that cell's
# "citation_with_judgment" entry below for the full CNSA 2.0-grounded
# reasoning). Every other cell's value is unchanged from the prior
# placeholder -- re-examined against the four standards and found to
# already be a defensible engineering judgment, not in need of a
# numeric change, just honest labeling.
_PLACEHOLDER_FLOOR_TABLE: dict[tuple[SensitivityClass, ThreatPosture], Action] = {
    (SensitivityClass.S0, ThreatPosture.CALM): Action.SERVE_CLASSICAL,
    (SensitivityClass.S0, ThreatPosture.ELEVATED): Action.SERVE_CLASSICAL,
    (SensitivityClass.S0, ThreatPosture.HIGH): Action.SERVE_PQC,
    (SensitivityClass.S1, ThreatPosture.CALM): Action.SERVE_CLASSICAL,
    (SensitivityClass.S1, ThreatPosture.ELEVATED): Action.SERVE_PQC,
    (SensitivityClass.S1, ThreatPosture.HIGH): Action.SERVE_PQC,
    (SensitivityClass.S2, ThreatPosture.CALM): Action.SERVE_PQC,
    (SensitivityClass.S2, ThreatPosture.ELEVATED): Action.SERVE_PQC,
    (SensitivityClass.S2, ThreatPosture.HIGH): Action.SERVE_HYBRID,
    (SensitivityClass.S3, ThreatPosture.CALM): Action.SERVE_HYBRID,
    (SensitivityClass.S3, ThreatPosture.ELEVATED): Action.SERVE_HYBRID,
    (SensitivityClass.S3, ThreatPosture.HIGH): Action.SERVE_HYBRID,
}


@dataclass(frozen=True)
class FloorCalibrationBasis:
    """One `_PLACEHOLDER_FLOOR_TABLE` cell's calibration justification.

    `kind` is one of:
      - `"citation"`: a named standard directly dictates or strongly
        implies this exact cell value.
      - `"judgment"`: a defensible engineering choice informed by, but
        not required by, any of the four standards this module cites
        -- labeled as such plainly rather than forcing a citation that
        wouldn't hold up if someone read the source.
      - `"citation_with_judgment"`: part of the value traces directly
        to a cited standard and part is an additional engineering
        choice layered on top -- `reasoning` spells out exactly where
        the citation's support ends, so the two aren't blurred
        together as if the standard mandated the whole value.

    `reasoning` must name the specific standard(s) precisely (title +
    date, no loose paraphrasing) whenever `kind != "judgment"`.
    """

    kind: str
    reasoning: str


# Per-cell calibration record (2026-09-14 recalibration session). Every
# one of the 12 real `_PLACEHOLDER_FLOOR_TABLE` keys must appear here
# exactly once -- enforced directly by
# tests/test_masking.py::test_floor_table_calibration_covers_every_real_cell_exactly,
# so a future edit to either dict without updating the other fails
# loudly instead of silently drifting out of sync.
_FLOOR_TABLE_CALIBRATION: dict[tuple[SensitivityClass, ThreatPosture], FloorCalibrationBasis] = {
    (SensitivityClass.S0, ThreatPosture.CALM): FloorCalibrationBasis(
        kind="judgment",
        reasoning=(
            "S0 is public/non-sensitive telemetry (env/contracts.py::SensitivityClass) with no "
            "Harvest-Now-Decrypt-Later-relevant confidentiality exposure. None of the four standards "
            "this module cites (NIST FIPS 203; NIST SP 800-57 Part 1 Rev. 5; NSA/CNSA 2.0; ETSI GS "
            "QKD 014 V1.1.1) impose a protection floor on data with no confidentiality value to "
            "protect -- SERVE_CLASSICAL absent any detected threat is a design default, not "
            "something any of them require."
        ),
    ),
    (SensitivityClass.S0, ThreatPosture.ELEVATED): FloorCalibrationBasis(
        kind="judgment",
        reasoning=(
            "Same reasoning as (S0, CALM): an ELEVATED-but-not-HIGH signal doesn't create "
            "confidentiality exposure S0 didn't already lack. Held at SERVE_CLASSICAL by the same "
            "design choice, not escalated a step early."
        ),
    ),
    (SensitivityClass.S0, ThreatPosture.HIGH): FloorCalibrationBasis(
        kind="judgment",
        reasoning=(
            "Explicitly NOT standards-required -- S0 has no confidentiality exposure for any of the "
            "four cited standards to protect, at any posture. Stepping to SERVE_PQC only at the "
            "highest discrete threat posture is a deliberate, low-cost engineering choice (SERVE_PQC "
            "is this codebase's 'free' workhorse tier -- no pool draw, no legacy-interop cost beyond "
            "what request-generator-level `pqc_capable` already handles) to reduce the diversity of "
            "still-classical-only crypto pathways while the system-wide threat signal is at its worst "
            "-- operational defense-in-depth, not a confidentiality requirement."
        ),
    ),
    (SensitivityClass.S1, ThreatPosture.CALM): FloorCalibrationBasis(
        kind="judgment",
        reasoning=(
            "S1 is routine business data (env/contracts.py::SensitivityClass) with no acute HNDL "
            "exposure. NIST SP 800-57 Part 1 Rev. 5's general graduated-protection posture (protection "
            "intensity should track data sensitivity and expected lifetime) is consistent with leaving "
            "S1 at SERVE_CLASSICAL absent any detected threat, but SP 800-57 does not name this "
            "project's sensitivity classes or dictate this specific boundary -- informed by, not "
            "required by, that standard."
        ),
    ),
    (SensitivityClass.S1, ThreatPosture.ELEVATED): FloorCalibrationBasis(
        kind="judgment",
        reasoning=(
            "Informed by NIST FIPS 203, \"Module-Lattice-Based Key-Encapsulation Mechanism Standard\" "
            "(Aug 2024): FIPS 203 standardizes ML-KEM as a no-extra-cost quantum-resistant option "
            "(this codebase's SERVE_PQC tier), so once any elevated threat signal is detected there is "
            "no reason to keep serving S1 on a classically-secure-only scheme. FIPS 203 defines the "
            "algorithm and its security categories; it does not itself say *when* a system should "
            "invoke it -- the escalation trigger (posture >= ELEVATED) is this project's judgment."
        ),
    ),
    (SensitivityClass.S1, ThreatPosture.HIGH): FloorCalibrationBasis(
        kind="judgment",
        reasoning=(
            "Capped at SERVE_PQC even at HIGH: S1 does not carry the long-lived/regulated exposure "
            "that NIST SP 800-57 Part 1 Rev. 5's cryptoperiod-by-sensitivity framing associates with "
            "needing the strongest available tier. Escalating S1 all the way to SERVE_HYBRID at any "
            "posture is not grounded in any of the four cited standards, so it deliberately isn't done "
            "here -- an engineering judgment about where to cap this class, not a citation."
        ),
    ),
    (SensitivityClass.S2, ThreatPosture.CALM): FloorCalibrationBasis(
        kind="judgment",
        reasoning=(
            "S2 is regulated/financial data (env/contracts.py::SensitivityClass). NIST SP 800-57 Part "
            "1 Rev. 5's general risk-graduated protection posture (higher-impact data warrants "
            "stronger controls) supports defaulting S2 to SERVE_PQC even absent a detected threat -- "
            "but SP 800-57 does not name 'regulated/financial data' as a class or mandate SERVE_PQC "
            "specifically for it, so this is engineering judgment informed by, not dictated by, that "
            "standard."
        ),
    ),
    (SensitivityClass.S2, ThreatPosture.ELEVATED): FloorCalibrationBasis(
        kind="judgment",
        reasoning="Same basis as (S2, CALM); already at the SERVE_PQC floor, so ELEVATED changes nothing.",
    ),
    (SensitivityClass.S2, ThreatPosture.HIGH): FloorCalibrationBasis(
        kind="judgment",
        reasoning=(
            "Informed by NIST SP 800-57 Part 1 Rev. 5's graduated-response posture and ETSI GS QKD "
            "014 V1.1.1 (Feb 2019, the QKD key-delivery API spec -- establishes what a 'QKD-backed' "
            "SERVE_HYBRID tier assumes technically). Under a confirmed HIGH threat signal, the "
            "second-most-sensitive class escalates to this system's strongest tier -- consistent with "
            "SP 800-57's escalation philosophy, not a literal requirement of it or of ETSI GS QKD 014."
        ),
    ),
    (SensitivityClass.S3, ThreatPosture.CALM): FloorCalibrationBasis(
        kind="citation_with_judgment",
        reasoning=(
            "CHANGED this recalibration (was SERVE_PQC). Direct, strong basis: NSA/CNSA 2.0 "
            "(\"Commercial National Security Algorithm Suite 2.0\", Sept 2022, updated Dec 2024) sets "
            "a 2030 deadline for National Security Systems to be FULLY quantum-resistant. S3 is "
            "patient-record-grade data with a decades-long confidentiality lifetime "
            "(env/contracts.py::SensitivityClass) -- exactly the long-lived, high-value data that "
            "CNSA 2.0's harvest-now-decrypt-later-driven urgency targets. That gives a strong, direct "
            "basis for making S3's floor NOT depend on the currently observed threat posture at all: "
            "gating the single highest-sensitivity class behind reactive threat detection would defeat "
            "the entire preemptive point of a hard transition deadline, so the floor is set the same at "
            "CALM as at HIGH rather than escalating gradually. Explicit judgment layered on top, "
            "stated to avoid overclaiming: CNSA 2.0 itself only mandates quantum-resistance, which "
            "SERVE_PQC alone already satisfies -- it does not mandate the additional QKD-derived "
            "SERVE_HYBRID layer. That the unconditional floor is specifically SERVE_HYBRID (not "
            "'merely' SERVE_PQC) is this project's own engineering judgment about how much margin the "
            "top-sensitivity class deserves, not something CNSA 2.0 itself requires."
        ),
    ),
    (SensitivityClass.S3, ThreatPosture.ELEVATED): FloorCalibrationBasis(
        kind="citation_with_judgment",
        reasoning=(
            "Same value as before this recalibration. Same CNSA 2.0-grounded basis as (S3, CALM) -- "
            "see that entry for the full reasoning and its explicit scope limit; S3 is already at its "
            "unconditional SERVE_HYBRID floor, so ELEVATED changes nothing."
        ),
    ),
    (SensitivityClass.S3, ThreatPosture.HIGH): FloorCalibrationBasis(
        kind="citation_with_judgment",
        reasoning=(
            "Same value as before this recalibration. Same CNSA 2.0-grounded basis as (S3, CALM) -- "
            "already at the unconditional SERVE_HYBRID floor, the system's strongest tier, so there is "
            "no further cell to escalate to."
        ),
    ),
}


# ---------------------------------------------------------------------------
# Optional YAML floor table (post-submission fix 1c, 2026-12-08).
#
# `_PLACEHOLDER_FLOOR_TABLE` above remains the built-in default and is
# untouched. A caller (via the optional `floor_table_path` config key, see
# `env/environment.py`) may instead supply a table as a YAML file; it is
# loaded by `load_floor_table` and checked by `validate_floor_table` before
# `PolicyTable` will use it. With no table supplied, nothing here runs.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_FLOOR_TABLE_TIERS: tuple[Action, ...] = (Action.SERVE_CLASSICAL, Action.SERVE_PQC, Action.SERVE_HYBRID)
_FLOOR_TABLE_KINDS: tuple[str, ...] = ("citation", "judgment", "citation_with_judgment")
_FLOOR_TABLE_CELLS: frozenset[tuple[SensitivityClass, ThreatPosture]] = frozenset(
    (sc, p) for sc in SensitivityClass for p in ThreatPosture
)


def _cell_label(cell: Any) -> str:
    if isinstance(cell, tuple) and len(cell) == 2:
        return "(" + ", ".join(getattr(c, "name", str(c)) for c in cell) + ")"
    return str(cell)


def validate_floor_table(
    table: dict[Any, Any],
    basis: dict[Any, Any] | None = None,
) -> None:
    """Raise `ValueError` unless `table` (and `basis`, if given) is a legal floor table.

    Checks: (a) exactly the 12 (class, posture) cells, no missing, no
    extra; (b) every value is SERVE_CLASSICAL, SERVE_PQC or SERVE_HYBRID;
    (c) every class row is non-decreasing in posture (report Eq. 5.1 /
    paper Eq. 3 -- what Proposition 1 needs). If `basis` is given it must
    cover exactly the same 12 cells and every `kind` must be one of
    "citation", "judgment", "citation_with_judgment".
    """
    keys = set(table.keys())
    missing = sorted(_cell_label(c) for c in _FLOOR_TABLE_CELLS - keys)
    extra = sorted(_cell_label(c) for c in keys - _FLOOR_TABLE_CELLS)
    if missing:
        raise ValueError(f"floor table is missing cell(s): {', '.join(missing)}")
    if extra:
        raise ValueError(f"floor table has unexpected extra cell(s): {', '.join(extra)}")

    for cell in sorted(_FLOOR_TABLE_CELLS):
        value = table[cell]
        if value not in _FLOOR_TABLE_TIERS or not isinstance(value, Action):
            raise ValueError(
                f"floor table cell {_cell_label(cell)} has illegal tier {value!r}; "
                f"must be one of {[a.name for a in _FLOOR_TABLE_TIERS]}"
            )

    for sc in SensitivityClass:
        row = [int(table[(sc, p)]) for p in ThreatPosture]
        if any(b < a for a, b in zip(row, row[1:])):
            raise ValueError(
                f"floor table row {sc.name} is not non-decreasing in posture "
                f"(CALM, ELEVATED, HIGH -> {[Action(v).name for v in row]}); "
                "a higher threat posture may never lower the floor (Eq. 5.1)"
            )

    if basis is not None:
        bkeys = set(basis.keys())
        bmissing = sorted(_cell_label(c) for c in _FLOOR_TABLE_CELLS - bkeys)
        bextra = sorted(_cell_label(c) for c in bkeys - _FLOOR_TABLE_CELLS)
        if bmissing:
            raise ValueError(f"floor table basis is missing cell(s): {', '.join(bmissing)}")
        if bextra:
            raise ValueError(f"floor table basis has unexpected extra cell(s): {', '.join(bextra)}")
        for cell in sorted(_FLOOR_TABLE_CELLS):
            kind = basis[cell].kind
            if kind not in _FLOOR_TABLE_KINDS:
                raise ValueError(
                    f"floor table basis cell {_cell_label(cell)} has unknown kind {kind!r}; "
                    f"must be one of {list(_FLOOR_TABLE_KINDS)}"
                )


def load_floor_table(
    path: str | Path,
) -> tuple[
    dict[tuple[SensitivityClass, ThreatPosture], Action],
    dict[tuple[SensitivityClass, ThreatPosture], FloorCalibrationBasis],
]:
    """Read a floor-table YAML file and return `(table, basis)`, validated.

    A relative `path` is resolved against the repository root (not the
    current directory). Raises `ValueError` on any malformed or illegal
    content (see `validate_floor_table`).
    """
    p = Path(path)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    if not isinstance(doc, dict) or "cells" not in doc or "basis" not in doc:
        raise ValueError(f"floor table file {p} must be a mapping with 'cells' and 'basis' keys")

    def _enum(enum_cls: Any, name: Any, what: str) -> Any:
        if not isinstance(name, str) or name not in enum_cls.__members__:
            raise ValueError(f"floor table file {p}: unknown {what} {name!r}")
        return enum_cls[name]

    table: dict[tuple[SensitivityClass, ThreatPosture], Action] = {}
    for sc_name, row in doc["cells"].items():
        sc = _enum(SensitivityClass, sc_name, "sensitivity class")
        for p_name, tier_name in row.items():
            table[(sc, _enum(ThreatPosture, p_name, "posture"))] = _enum(Action, tier_name, "tier")

    basis: dict[tuple[SensitivityClass, ThreatPosture], FloorCalibrationBasis] = {}
    for sc_name, row in doc["basis"].items():
        sc = _enum(SensitivityClass, sc_name, "sensitivity class")
        for p_name, entry in row.items():
            if not isinstance(entry, dict) or set(entry) != {"kind", "reasoning"}:
                raise ValueError(
                    f"floor table file {p}: basis for {sc_name}/{p_name} must have exactly "
                    "the fields 'kind' and 'reasoning'"
                )
            basis[(sc, _enum(ThreatPosture, p_name, "posture"))] = FloorCalibrationBasis(
                kind=entry["kind"], reasoning=entry["reasoning"]
            )

    validate_floor_table(table, basis)
    return table, basis


class PolicyTable:
    """Maps (sensitivity_class, threat_posture) -> minimum tier (`Action` floor).

    Recalibrated 2026-09-14 against four citable standards (NIST FIPS
    203; NIST SP 800-57 Part 1 Rev. 5; NSA/CNSA 2.0; ETSI GS QKD 014
    V1.1.1) -- see `_FLOOR_TABLE_CALIBRATION` above for the per-cell
    citation-or-judgment reasoning and PROGRESS.md's 2026-09-14 entry
    for the full before/after writeup. The lookup table itself is
    `_PLACEHOLDER_FLOOR_TABLE` above; Q-OPSEC's `synthetic_context_dataset`
    (PLAN.md "Datasets & Provenance" -> "Policy-table calibration" row)
    still hasn't been folded in -- this recalibration is against public
    standards, not that dataset, so the name is kept but this is no
    longer an unjustified/arbitrary placeholder.

    `ratchet_up` interpretation (flagged in SESSION_LOG -- the stub's
    docstring establishes *that* threat signals may only raise floors,
    not *how* that interacts with `floor()`'s own `threat_posture`
    argument): this class keeps a sticky "ratcheted posture" floor, on
    top of whichever `threat_posture` is passed into `floor()` each
    call. `floor()` always resolves against
    `max(passed_in_posture, ratcheted_posture)`. This means once
    `ratchet_up(HIGH)` has been called, a *later* `floor()` call with
    `threat_posture=CALM` (e.g. the raw forecaster reading has since
    dropped back down) still returns at least the HIGH-posture floor
    -- a transient threat signal can raise the floor permanently for
    the life of this `PolicyTable` instance, never silently relax it
    back down when the raw signal drops (there is deliberately no
    `ratchet_down`; PLAN.md Hard Rule 2: "Threat signals may only
    *raise* floors"). Callers that want the ratchet reset (e.g. a new
    episode) should construct a new `PolicyTable`.
    """

    def __init__(self, table: dict[tuple[SensitivityClass, ThreatPosture], Action] | None = None) -> None:
        """`table=None` (the default) uses `_PLACEHOLDER_FLOOR_TABLE`
        exactly as before. A given table is validated
        (`validate_floor_table`) and then used."""
        if table is None:
            self._table = _PLACEHOLDER_FLOOR_TABLE
        else:
            validate_floor_table(table)
            self._table = table
        self._ratcheted_posture: ThreatPosture = ThreatPosture.CALM

    def floor(self, sensitivity_class: SensitivityClass, threat_posture: ThreatPosture) -> Action:
        """Return the minimum legal tier (as an `Action`) for this
        (class, posture) pair.

        Resolved against `max(threat_posture, ratcheted_posture)` --
        see the class docstring's `ratchet_up` interpretation.
        """
        effective_class = SensitivityClass(int(sensitivity_class))
        effective_posture = ThreatPosture(max(int(threat_posture), int(self._ratcheted_posture)))
        return self._table[(effective_class, effective_posture)]

    @property
    def ratcheted_posture(self) -> ThreatPosture:
        """The sticky ratcheted posture (read-only; T16, display only). `floor()` resolves
        against `max(passed-in posture, ratcheted_posture)`."""
        return self._ratcheted_posture

    def ratchet_up(self, threat_posture: ThreatPosture) -> None:
        """Apply a threat-driven floor increase.

        Never call this to lower a floor (Hard Rule 2) -- there is
        deliberately no symmetric `ratchet_down`. A no-op if
        `threat_posture` isn't higher than the current ratchet level.
        """
        if int(threat_posture) > int(self._ratcheted_posture):
            self._ratcheted_posture = ThreatPosture(int(threat_posture))


def compute_mask(
    request: Request,
    floor: Action,
    key_age: float,
    max_key_age: float,
    pool_can_draw: bool,
    current_key_type: KeyType | None = None,
) -> ActionMask:
    """Build the boolean action mask for one request (Hard Rules 2, 5, 9).

    Legality rules (PLAN.md Hard Rules):
      - Actions below `floor` are illegal.
      - `SERVE_HYBRID` is illegal if `not pool_can_draw` -- pool
        exhaustion routes the request to `env/deferral_queue.py`
        instead of masking in a downgrade (Hard Rule 9).
      - `REUSE` is illegal if `key_age >= max_key_age` (the SP
        800-57-derived cap `L`); this triggers a forced rekey instead,
        logged via `contracts.ForcedRekey` (Addition C).
      - `REUSE` is illegal if `current_key_type` is given and the tier
        it actually delivers is below `floor` (added 2026-08-19 --
        closes a real Hard Rule 2 gap, see below).
      - Key-type changes only happen at rekey boundaries (Hard Rule
        5); this function only encodes *this step's* legality, not
        mid-session switching.

    2026-08-19 fix -- what the gap was and why it was invisible until
    now: the original three rules gated REUSE on *age* only, never on
    whether the session's *already-established* key material still
    meets the floor now in effect. Because `PolicyTable`'s ratchet is
    deliberately one-way (Hard Rule 2: "threat signals may only raise
    floors"), a session that established e.g. a PQC key under CALM
    posture could keep legally REUSE-ing that same PQC key forever
    after the floor later ratcheted up to SERVE_HYBRID mid-episode --
    Hard Rule 2's floor was being enforced at key *establishment* time
    only, not for the life of the session. This was invisible under S1
    (posture barely moves past what the first few decisions already
    see) and only became empirically observable once S2's scripted,
    mid-episode ratchet existed (2026-08-19) -- a real S2 episode under
    `RandomPolicy` measured **64 of 279 REUSE/REKEY_NOW decisions
    (22.9%) delivering key material below the request's current
    floor** before this fix (32 via each action) -- see
    `tests/test_environment.py`'s and `tests/test_masking.py`'s
    reproductions.

    `current_key_type=None` (the default) preserves every pre-existing
    call shape exactly -- this rule is a no-op unless a caller supplies
    the session's actual key type. `KeyType` and `Action`'s tier
    members share the same ordinal values by construction
    (CLASSICAL/SERVE_CLASSICAL=0, PQC/SERVE_PQC=1,
    HYBRID/SERVE_HYBRID=2 -- see env/contracts.py), so
    `Action(int(current_key_type))` is exactly the tier that key
    material actually delivers; no separate mapping table is
    introduced here.

    REKEY_NOW is deliberately NOT masked by this or any rule here: a
    stale existing tier doesn't make REKEY_NOW illegal, it changes what
    REKEY_NOW *resolves to* -- see
    `env/environment.py::SmartKeyNetEnv._resulting_key_type`'s matching
    2026-08-19 fix, which guarantees REKEY_NOW's resolved tier is
    always `>= floor` (while never downgrading a session that's already
    above floor). Masking REKEY_NOW here instead would remove the
    guaranteed escape hatch `tests/test_masking.py::
    test_at_least_one_action_always_legal` relies on; fixing what it
    resolves to, rather than masking it, is what lets Hard Rule 2 and
    the "REKEY_NOW never downgrades an existing higher tier" design
    decision both hold at the same time.

    Returns an `ActionMask` of shape (N_ACTIONS,), aligned to `Action`.

    `request` is accepted for signature completeness (masking is
    always computed per-request) but isn't consulted by any of the
    rules below -- only `floor`, `key_age`/`max_key_age`,
    `pool_can_draw`, and (optionally) `current_key_type` are. (`floor`
    is expected to already be the output of
    `PolicyTable.floor(request['sensitivity_class'], ...)`.)
    """
    mask = np.zeros(N_ACTIONS, dtype=bool)
    for action in Action:
        legal = int(action) >= int(floor)
        if action is Action.SERVE_HYBRID and not pool_can_draw:
            legal = False
        if action is Action.REUSE and key_age >= max_key_age:
            legal = False
        if action is Action.REUSE and current_key_type is not None and int(Action(int(current_key_type))) < int(floor):
            legal = False
        mask[action] = legal
    return mask


# ---------------------------------------------------------------------------
# Optional posture rule (post-submission fix 6c, 2026-12-08).
#
# Single place that turns a threat forecast into an instantaneous
# `ThreatPosture`. With no `posture_rule` config the published behaviour is
# kept exactly: `argmax(posture_probs)` (= nearest of the anchors 0, 0.5, 1;
# boundaries 0.25 / 0.75). With a rule configured, the posture comes from
# explicit thresholds on `threat_score` plus an optional rise trigger. The
# sticky ratchet (`PolicyTable.ratchet_up`) is applied by the caller exactly as
# before; this class never lowers anything and never touches the floor table.
# ---------------------------------------------------------------------------

_POSTURE_RULE_KEYS = frozenset({"elevated_threshold", "high_threshold", "rise_trigger"})
_RISE_TRIGGER_KEYS = frozenset({"min_score", "delta", "lookback", "escalate_to"})
_ESCALATE_TO = {"ELEVATED": ThreatPosture.ELEVATED, "HIGH": ThreatPosture.HIGH}


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(float(value)):
        raise ValueError(f"posture_rule: {name} must be a finite number, got {value!r}")
    return float(value)


class PostureRule:
    """Maps one threat forecast to an instantaneous `ThreatPosture`.

    `config=None` (key absent) -> `argmax(posture_probs)`, byte-for-byte the pre-existing behaviour.

    `config` set (the `posture_rule` mapping):
        elevated_threshold, high_threshold  -- required, 0 <= elevated <= high <= 1.
            score >= high -> HIGH; else score >= elevated -> ELEVATED; else CALM.
        rise_trigger (optional; None/absent disables it):
            min_score, delta (> 0), lookback (int >= 1), escalate_to (ELEVATED | HIGH).
            Fires when score >= min_score and score - (score `lookback` decisions earlier) >= delta
            (needs at least `lookback` earlier decisions). When it fires the posture is raised to
            `escalate_to` if that is higher than the threshold posture; it never lowers it.

    The rise trigger keeps a per-episode score history, one entry per call; `reset()` clears it (the
    environment calls it in `reset()`). Unknown keys and bad values raise `ValueError`.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self._enabled = config is not None
        self._elevated = 0.0
        self._high = 0.0
        self._rise: dict[str, Any] | None = None
        self._history: list[float] = []
        self._config = None if config is None else _validated_posture_rule(config)
        if self._config is not None:
            self._elevated = self._config["elevated_threshold"]
            self._high = self._config["high_threshold"]
            self._rise = self._config["rise_trigger"]

    @property
    def config(self) -> dict[str, Any] | None:
        """The validated, normalised configuration (None when the rule is disabled)."""
        return self._config

    def reset(self) -> None:
        self._history = []

    def posture(self, threat_score: float, posture_probs: Any) -> ThreatPosture:
        if not self._enabled:
            return ThreatPosture(int(np.argmax(posture_probs)))
        score = float(threat_score)
        if score >= self._high:
            result = ThreatPosture.HIGH
        elif score >= self._elevated:
            result = ThreatPosture.ELEVATED
        else:
            result = ThreatPosture.CALM
        rise = self._rise
        if rise is not None:
            history = self._history
            lookback = rise["lookback"]
            if len(history) >= lookback and score >= rise["min_score"] and score - history[-lookback] >= rise["delta"]:
                result = ThreatPosture(max(int(result), int(rise["escalate_to"])))
            history.append(score)
        return result


def _validated_posture_rule(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError(f"posture_rule must be a mapping, got {type(config).__name__}")
    unknown = set(config) - _POSTURE_RULE_KEYS
    if unknown:
        raise ValueError(f"posture_rule: unknown keys {sorted(unknown)}; allowed: {sorted(_POSTURE_RULE_KEYS)}")
    for required in ("elevated_threshold", "high_threshold"):
        if required not in config:
            raise ValueError(f"posture_rule: missing required key {required!r}")
    elevated = _finite_number(config["elevated_threshold"], "elevated_threshold")
    high = _finite_number(config["high_threshold"], "high_threshold")
    if not (0.0 <= elevated <= high <= 1.0):
        raise ValueError(
            f"posture_rule: need 0 <= elevated_threshold <= high_threshold <= 1, got {elevated} and {high}"
        )
    rise_raw = config.get("rise_trigger")
    rise: dict[str, Any] | None = None
    if rise_raw is not None:
        if not isinstance(rise_raw, dict):
            raise ValueError(f"posture_rule.rise_trigger must be a mapping, got {type(rise_raw).__name__}")
        unknown = set(rise_raw) - _RISE_TRIGGER_KEYS
        if unknown:
            raise ValueError(
                f"posture_rule.rise_trigger: unknown keys {sorted(unknown)}; allowed: {sorted(_RISE_TRIGGER_KEYS)}"
            )
        for required in sorted(_RISE_TRIGGER_KEYS):
            if required not in rise_raw:
                raise ValueError(f"posture_rule.rise_trigger: missing required key {required!r}")
        min_score = _finite_number(rise_raw["min_score"], "rise_trigger.min_score")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError(f"posture_rule.rise_trigger.min_score must be in [0, 1], got {min_score}")
        delta = _finite_number(rise_raw["delta"], "rise_trigger.delta")
        if not delta > 0.0:
            raise ValueError(f"posture_rule.rise_trigger.delta must be > 0, got {delta}")
        lookback = rise_raw["lookback"]
        if isinstance(lookback, bool) or not isinstance(lookback, (int, np.integer)) or int(lookback) < 1:
            raise ValueError(f"posture_rule.rise_trigger.lookback must be an int >= 1, got {lookback!r}")
        escalate_to = rise_raw["escalate_to"]
        if not isinstance(escalate_to, str) or escalate_to not in _ESCALATE_TO:
            raise ValueError(f"posture_rule.rise_trigger.escalate_to must be one of {sorted(_ESCALATE_TO)}, got {escalate_to!r}")
        rise = {
            "min_score": min_score,
            "delta": delta,
            "lookback": int(lookback),
            "escalate_to": _ESCALATE_TO[escalate_to],
        }
    return {"elevated_threshold": elevated, "high_threshold": high, "rise_trigger": rise}

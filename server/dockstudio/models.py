"""Core domain models shared across engines, API and frontend."""

from __future__ import annotations

import math
import os
import re
from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .seeds import generate_seed, generate_seeds


def _default_cpu() -> int:
    return max(2, min(os.cpu_count() or 4, 8))


class Box(BaseModel):
    """Docking search box in angstroms."""

    center: tuple[float, float, float]
    size: tuple[float, float, float]


class DockParams(BaseModel):
    """Engine-agnostic docking parameters (subset honored per engine manifest)."""

    exhaustiveness: int = Field(default=8, ge=1, le=64)
    num_modes: int = Field(default=9, ge=1, le=100)
    energy_range: float = Field(default=3.0, gt=0)
    cpu: int = Field(default_factory=_default_cpu, ge=1)
    #: Docking seed. Defaults to a fresh 32-bit positive integer drawn from the
    #: OS CSPRNG (``os_csprng:python.secrets``) so every run is recorded with an
    #: explicit seed for /verify T1 replay, even when ``seed`` is omitted or
    #: ``None`` (e.g. from Web UI blank input). Pass an explicit integer to replay.
    seed: int | None = Field(default_factory=generate_seed)
    scoring: str = "vina"  # must be in engine manifest scoring_functions

    @field_validator("seed", mode="before")
    @classmethod
    def _default_csprng_seed(cls, value: int | None) -> int:
        if value is None:
            return generate_seed()
        return value

    # --- Orthogonal rescoring / in-place refinement (GNINA --minimize / --score_only) ---
    # When `minimize` is True the engine must locally minimize the *supplied* pose
    # in place instead of running a fresh global search; `score_only` evaluates the
    # supplied pose without any coordinate change.
    minimize: bool = False
    score_only: bool = False


class Pose(BaseModel):
    """One docked binding mode."""

    index: int
    affinity: float  # kcal/mol, lower is better
    rmsd_lb: float | None = None
    rmsd_ub: float | None = None
    file: str | None = None  # path to this pose's SDF/PDBQT (filled after export)
    cnn_score: float | None = None  # GNINA CNN pose score (0~1)
    cnn_affinity: float | None = None  # GNINA CNN predicted affinity (pKd)


class DockResult(BaseModel):
    """Uniform result object every engine adapter must produce.

    ``poses`` keeps the engine's own order.  That order is **not** comparable across
    engines: vina writes poses by ascending affinity, while gnina defaults to
    ``--pose_sort_order=CNNscore``, so ``poses[0]`` is the best CNN score, not the
    best affinity.  Use :attr:`top_pose` / :attr:`top_affinity` for the best-scoring
    pose; read ``poses[0]`` only when the engine's native ranking is what you want.
    """

    engine: str
    engine_version: str
    params: DockParams
    box: Box
    poses: list[Pose]
    log: str = ""
    run_dir: str

    @property
    def pose_order(self) -> str:
        """What ``poses`` is sorted by, per the engine's own convention."""
        return "cnn_score" if self.engine.startswith("gnina") else "affinity"

    @property
    def top_pose(self) -> Pose | None:
        """Best pose by **affinity** (the comparable metric), regardless of engine order."""
        if not self.poses:
            return None
        usable = [p for p in self.poses if p.affinity is not None and p.affinity < 900.0]
        return min(usable, key=lambda p: p.affinity) if usable else self.poses[0]

    @property
    def top_affinity(self) -> float | None:
        """Lowest affinity among the poses, or ``None`` when nothing docked."""
        pose = self.top_pose
        return None if pose is None else pose.affinity


class LigandQCProfile(BaseModel):
    """配体理化性质、天然产物特征与假阳性警示画像。"""

    # Core QC Flags & Alert Names
    has_pains: bool = False
    pains_names: list[str] = Field(default_factory=list)
    has_brenk: bool = False
    brenk_names: list[str] = Field(default_factory=list)
    tcm_alerts: list[str] = Field(
        default_factory=list
    )  # e.g. ["Catechol_Polyphenol", "Quinone_Redox"]
    pass_all: bool = True

    # Physicochemical & descriptor properties (defaults for full forward-compatibility)
    heavy_atoms: int = 0
    mw: float = 0.0
    clogp: float = 0.0
    tpsa: float = 0.0
    hbd: int = 0
    hba: int = 0
    rotatable_bonds: int = 0
    fsp3: float = 0.0
    qed: float = 0.0
    inchikey: str = ""
    murcko_scaffold: str = ""
    is_glycoside: bool = False
    parent_glycoside_id: str | None = None
    derivative_type: Literal["original", "aglycone", "stereoisomer", "ring_conformer"] = "original"
    min_energy_kcal: float | None = None
    pains_alerts: list[str] = Field(default_factory=list)
    tcm_warnings: list[str] = Field(default_factory=list)
    covalent_warheads: list[str] = Field(
        default_factory=list,
        description="疑似共价反应弹头警示（如丙烯酰胺、氯乙酰胺、环氧等）",
    )
    is_peptide: bool = Field(
        default=False,
        description="是否含连续 >=4 个肽键（疑似多肽，Vina 系引擎不擅长）",
    )
    #: Physiological-pH protonation model (P0b-7).  ``None`` = no pH correction was
    #: applied (the neutral standard state); ``7.4`` = the documented default.  The
    #: *details* of what changed live in ``protonation_changes`` so a delivered
    #: ligand can always be traced back to the neutral form it came from.
    physiological_ph: float | None = None
    #: Net formal charge after the pH model (0 for the neutral standard state).
    net_charge: int = 0
    #: One entry per corrected group, e.g.
    #: ``[{"kind": "carboxylate", "from_charge": 0, "to_charge": -1, "pka": 4.8,
    #:    "smiles": "C(=O)O"}]``.  Empty when nothing was changed.
    protonation_changes: list[dict[str, Any]] = Field(default_factory=list)

    def model_post_init(self, __context: Any, /) -> None:
        """Harmonize dual naming conventions and evaluate pass_all."""
        if self.pains_names and not self.pains_alerts:
            self.pains_alerts = list(self.pains_names)
        elif self.pains_alerts and not self.pains_names:
            self.pains_names = list(self.pains_alerts)
        if self.pains_names:
            self.has_pains = True

        if self.brenk_names:
            self.has_brenk = True

        if self.tcm_alerts and not self.tcm_warnings:
            self.tcm_warnings = list(self.tcm_alerts)
        elif self.tcm_warnings and not self.tcm_alerts:
            self.tcm_alerts = list(self.tcm_warnings)

        if self.has_pains or self.has_brenk or self.tcm_alerts or self.tcm_warnings:
            self.pass_all = False


class LigandIdentity(BaseModel):
    """Is this ligand the same chemical individual as the co-crystal reference?

    Redocking only means something when the answer is yes, and it routinely is
    not: a SMILES without ``@``/``@@`` descriptors has no defined stereochemistry,
    so conformer generation picks an arbitrary stereoisomer.  The check is layered
    because each layer proves a different amount:

    * ``exact``    — InChIKey skeleton **and** stereo layer agree: same molecule.
    * ``skeleton`` — only constitution agrees; stereo is unproven (the ligand has
      undefined stereo, or the reference cannot express it).
    * ``mismatch`` — different molecule.
    * ``unverified`` — the reference cannot support a verdict at all (e.g. a
      bond-order-free PDB ``HETATM`` extraction, whose InChIKey describes a
      saturated skeleton rather than the real ligand).  Supply a curated
      ``cocrystal_smiles`` to get a real answer.
    """

    match: bool
    level: Literal["exact", "skeleton", "mismatch", "unverified"]
    #: InChIKey of the ligand that was prepared.
    ligand_inchikey: str | None = None
    #: InChIKey of the co-crystal reference.
    reference_inchikey: str | None = None
    #: First InChIKey block — the constitution/skeleton hash.
    ligand_skeleton: str = ""
    reference_skeleton: str = ""
    #: False when the ligand declares no stereochemistry at all.
    ligand_stereo_defined: bool = False
    #: False when the reference came from a bond-order-free structure.
    reference_stereo_known: bool = True
    #: Human-readable explanation (Chinese), set whenever `match` is False.
    warning: str | None = None


class PreparedLigand(BaseModel):
    id: str
    source: Literal["file", "smiles"]
    pdbqt_path: str
    n_rotatable_bonds: int | None = None
    smiles: str | None = None
    name: str | None = None
    qc_profile: LigandQCProfile | None = None
    min_energy_kcal: float | None = None
    derivative_type: Literal["original", "aglycone", "stereoisomer", "ring_conformer"] = "original"
    parent_id: str | None = None
    #: Every parent this derivative came from, in discovery order (P0b-7).  A
    #: shared aglycone hydrolysed from two different glycosides keeps both, so
    #: the delivery table can show one row instead of two competing ones.
    #: Entries are parent **IDs** (``<base_id>_glycoside``), matching
    #: ``parent_id`` and the CSV ``Parent_ID`` column so the two join.
    #: ``parent_id`` stays the canonical *first* parent for backward compatibility.
    parent_ids: list[str] = Field(default_factory=list)
    #: Human-readable names of the same parents, in the same order.  Kept apart
    #: from ``parent_ids`` so the ID list stays a join key rather than a mix of
    #: identifiers and labels.
    parent_names: list[str] = Field(default_factory=list)
    #: Verdict of the ligand vs co-crystal comparison, when one was requested.
    identity: LigandIdentity | None = None


class CocrystalLigand(BaseModel):
    """HETATM group detected in the receptor, usable for autobox."""

    resname: str
    chain: str
    n_atoms: int
    center: tuple[float, float, float]


class PreparedReceptor(BaseModel):
    id: str
    pdbqt_path: str
    original_path: str
    chains: list[str] = Field(default_factory=list)
    cocrystal_ligands: list[CocrystalLigand] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    flex_residues: list[str] = Field(default_factory=list)  # ["A:42"]
    flex_pdbqt_path: str | None = None
    receptor_json_path: str | None = None
    parent_id: str | None = None
    # P0a-1 receptor correctness provenance (all Optional so existing serialized
    # receptors keep loading unchanged).
    his_states: str | None = None  # template spec forwarded to meeko -n, e.g. "A:94,218,364=HIE"
    #: Where ``his_states`` came from: ``"explicit"`` (``--his-states``), ``"inferred"``
    #: (local hydrogen-bond-network heuristic, P0a-1) or ``None`` (nothing forwarded).
    #: Kept separate from the spec itself so an audit can always tell a user decision from
    #: a heuristic one -- inference is a geometry guess, never a chemical confirmation.
    his_states_source: str | None = None
    altloc_resolved: list[str] = Field(
        default_factory=list
    )  # ["GLU:A:352=B"] kept conformer per residue
    n_polar_h: int | None = None  # HD atoms in receptor.pdbqt (HD gate evidence)
    #: Chain kept by ``--chain`` (``None`` = every chain retained).  Provenance only:
    #: ``chains`` above is always the truth about what ended up in the PDBQT.
    chain_selected: str | None = None
    #: Conserved crystallographic water molecules retained in ``receptor.pdbqt``
    #: when ``keep_waters`` is enabled (e.g. ``["HOH A 324 (B=21.55, hbonds=3)"]``).
    kept_waters: list[str] = Field(default_factory=list)


class PreparedLibrary(BaseModel):
    """配体库（批量筛选用）：一个已逐条准备的配体清单。"""

    id: str
    name: str
    path: str  # 库目录
    ligand_ids: list[str] = Field(default_factory=list)
    failed: list[dict] = Field(default_factory=list)  # [{index, smiles|source, reason}]
    n_raw: int = 0
    n_desalt_fail: int = 0
    n_dedup: int = 0
    n_chiral_fail: int = 0
    n_prep_fail: int = 0
    #: Stage-2 conformer generation hit ``prep_timeout`` (watchdog kill).  Kept
    #: separate from ``n_prep_fail`` (3D embedding / PDBQT *error*) so a hung
    #: RDKit embed is never confused with a chemistry failure (P0a-5).  It is a
    #: real preparation loss and closes the same mass balance as ``n_prep_fail``.
    n_prep_timeout: int = 0
    n_ready: int = 0
    source_herbs: dict[str, list[str]] = Field(default_factory=dict)
    manifest: dict[str, Any] = Field(default_factory=dict)

    def to_funnel_dict(self) -> dict[str, int]:
        """Convert stage counts into standard funnel dict matching /verify T5."""
        return {
            "raw": self.n_raw,
            "desalt": self.n_desalt_fail,
            "dedup": self.n_dedup,
            "chiral_failed": self.n_chiral_fail,
            "prep_failed": self.n_prep_fail,
            "prep_timeout": self.n_prep_timeout,
            "dock_failed": 0,
            "docked_success": self.n_ready,
        }


# ---------------------------------------------------------------------------
# M1: projects, async jobs, interaction analysis
# ---------------------------------------------------------------------------


class Project(BaseModel):
    """A project = one directory under data_dir/projects/<id>/ with jobs/ inside."""

    id: str
    name: str
    path: str
    created_at: datetime


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"
    canceled = "canceled"
    interrupted = "interrupted"


class JobProgress(BaseModel):
    stage: str = "queued"
    percent: float | None = None
    message: str = ""


class DockJobRequest(BaseModel):
    engine: str = "vina"
    receptor_id: str
    ligand_id: str
    box: Box
    params: DockParams = Field(default_factory=DockParams)


class Job(BaseModel):
    id: str
    project_id: str
    batch_id: str | None = None
    env: EnvFingerprint | None = None
    status: JobStatus = JobStatus.queued
    progress: JobProgress = Field(default_factory=JobProgress)
    request: DockJobRequest
    result: DockResult | None = None
    error: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @property
    def is_terminal(self) -> bool:
        return self.status in {
            JobStatus.completed,
            JobStatus.failed,
            JobStatus.canceled,
            JobStatus.interrupted,
        }


class Interaction(BaseModel):
    type: str
    residue: str = ""
    distance: float | None = None
    ligand_atom_ids: list[int] = Field(default_factory=list)
    detail: str = ""
    protein_coords: list[float] | None = None
    ligand_coords: list[float] | None = None
    angle: float | None = None


class PoseAnalysis(BaseModel):
    pose_index: int
    source: str = "builtin"
    interactions: list[Interaction] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    pose_check: PoseCheck | None = None


# ---------------------------------------------------------------------------
# M2: 口袋预测与批量筛选
# ---------------------------------------------------------------------------


class Pocket(BaseModel):
    id: int
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    score: float
    n_points: int


class PocketResponse(BaseModel):
    receptor_id: str
    method: str = "builtin_grid"
    pockets: list[Pocket] = Field(default_factory=list)


class BatchCreate(BaseModel):
    name: str | None = None
    engine: str = "vina"
    receptor_id: str
    ligand_ids: list[str] = Field(min_length=1)
    box: Box
    params: DockParams = Field(default_factory=DockParams)


class BatchSummary(BaseModel):
    id: str
    project_id: str
    name: str
    total: int
    done: int = 0
    failed: int = 0
    running: int = 0
    queued: int = 0
    canceled: int = 0
    receptor_id: str
    engine: str = "vina"
    created_at: datetime
    is_terminal: bool = False


class BatchRow(BaseModel):
    ligand_id: str
    ligand_name: str | None = None
    smiles: str | None = None
    job_id: str
    status: JobStatus
    top_affinity: float | None = None
    error: str | None = None

    # HTVS & Scoring Rigor extensions
    le: float | None = None
    sile: float | None = None
    lle: float | None = None
    strain_energy: float | None = None
    cnn_score: float | None = None
    cnn_affinity: float | None = None
    derivative_type: str = "original"
    parent_id: str | None = None
    cluster_id: int | None = None
    is_cluster_rep: bool = False
    ecr_score: float | None = None
    alerts: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# M3: 姿态质检与结果对比
# ---------------------------------------------------------------------------


class PoseCheckIssue(BaseModel):
    rule: str
    severity: str = "warning"
    message: str = ""


class PoseCheck(BaseModel):
    pose_index: int
    ok: bool
    source: str = "posebusters"
    issues: list[PoseCheckIssue] = Field(default_factory=list)
    #: Why the check had to degrade (e.g. PoseBusters raised), else ``None``.
    #: ``source="builtin"`` alone cannot distinguish "PoseBusters unavailable on this
    #: platform" from "PoseBusters ran and failed on this molecule", and reporting the
    #: latter as a pass is how a 3-rule fallback gets presented as an 18-rule pass.
    degraded_reason: str | None = None


class ComparisonRow(BaseModel):
    job_id: str
    ligand_id: str
    ligand_name: str | None = None
    smiles: str | None = None
    engine: str
    scoring: str
    exhaustiveness: int
    top_affinity: float | None = None
    n_poses: int = 0
    status: JobStatus


class ComparisonResult(BaseModel):
    rows: list[ComparisonRow] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# M4: Boltz-2 AI 亲和性复核
# ---------------------------------------------------------------------------


class AiRescorePoseResult(BaseModel):
    pose_index: int
    log_ic50: float | None = None
    binder_probability: float | None = None
    rank_by_score: int | None = None


class AiRescoreTask(BaseModel):
    id: str
    job_id: str
    status: JobStatus = JobStatus.queued
    progress: JobProgress = Field(default_factory=JobProgress)
    pose_indices: list[int] = Field(default_factory=list)
    results: list[AiRescorePoseResult] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime
    finished_at: datetime | None = None
    msa_server_used: bool = True


class AiRescoreRequest(BaseModel):
    pose_indices: list[int] | None = None
    use_msa_server: bool = True


class AiAvailability(BaseModel):
    available: bool
    reason: str | None = None
    mode: str | None = None


# ---------------------------------------------------------------------------
# 2.0: 溯源与演示
# ---------------------------------------------------------------------------


class CrystalRmsd(BaseModel):
    pose_index: int
    rmsd: float | None = None
    reference: str | None = None


class DemoExample(BaseModel):
    """内置示例一键载入的返回：受体/配体已就绪 + 推荐盒子。"""

    receptor: PreparedReceptor
    ligand: PreparedLigand
    box: Box
    note: str = ""


class EnvFingerprint(BaseModel):
    """记录任务时的软件环境（复现用）。"""

    python: str = ""
    rdkit: str = ""
    meeko: str = ""
    openbabel: str = ""
    platform: str = ""


# ---------------------------------------------------------------------------
# HTVS: Hierarchical Virtual Screening & Rigor Models
# ---------------------------------------------------------------------------

#: Chemotypes a per-chemotype strain threshold may be defined for.  Must stay in
#: sync with ``dockstudio.core.screen_runner.CHEMOTYPE_ORDER`` (asserted by
#: ``tests/test_p1_strain_tiering.py``): a key the classifier never emits would be
#: a silent no-op override, and an emitted chemotype the config rejects could not
#: be tuned at all.
STRAIN_CHEMOTYPES: tuple[str, ...] = ("plain", "glycoside", "aglycone", "macrocycle")


#: Anchor-match semantics (P1-11).  ``contact`` is the P0 behaviour (any protein
#: atom of the residue within 4 Å); ``hbond`` requires a PLIP/geometry hydrogen
#: bond with the residue; ``typed`` requires the residue to carry an interaction
#: of a specific PLIP type (``RES:CHAIN:TYPE``).
ANCHOR_MODE_CONTACT = "contact"
ANCHOR_MODE_HBOND = "hbond"
ANCHOR_MODE_TYPED = "typed"
ANCHOR_MODES: tuple[str, ...] = (ANCHOR_MODE_CONTACT, ANCHOR_MODE_HBOND, ANCHOR_MODE_TYPED)

#: Allowed ``TYPE`` tokens of a typed anchor (``RES:CHAIN:TYPE``) and the
#: interaction types that satisfy each one.  ``any`` means "any interaction type
#: PLIP/builtin actually reports" (it is still stricter than ``contact``: a bare
#: 4 Å approach with no detected interaction does not count).
ANCHOR_TYPED_KINDS: tuple[str, ...] = ("hbond", "hydrophobic", "pi", "salt", "any")

#: Interaction types (``Interaction.type``) that satisfy each typed anchor kind.
ANCHOR_KIND_TO_INTERACTION_TYPES: dict[str, tuple[str, ...]] = {
    "hbond": ("hbond",),
    "hydrophobic": ("hydrophobic",),
    "pi": ("pi_stacking",),
    "salt": ("salt_bridge",),
    "any": (
        "hbond",
        "hydrophobic",
        "pi_stacking",
        "salt_bridge",
        "halogen",
        "halogen_bond",
        "water_bridge",
        "metal_complex",
    ),
}


#: Tier-1 search depth presets (P1-10).  ``TIER1_EXHAUSTIVENESS_FAST`` is the
#: *pre-P1 constant* - what two hard-coded ``DockParams(exhaustiveness=4)`` sites
#: used to produce - and ``--tier1-fast`` pins the depth back to it.
#:
#: ``TIER1_EXHAUSTIVENESS_DEFAULT`` is the resolver's answer when the caller
#: supplied no depth at all.  It lives here (not in the CLI) so the *config*, the
#: CLI resolver and the docs read the same number: a default that differs between
#: "constructed programmatically" and "constructed by the command line" is how the
#: same command ends up meaning two things.
#:
#: Measured value, not a preference: on the Tesla P4 (500-molecule paired sample,
#: real Uni-Dock via the production ``_run_tier1`` path) ``exhaustiveness=8`` maps
#: to ``--search_mode balance`` (~384 evaluations / 40 MC steps) and costs about
#: three times the wall clock per molecule of the ``fast`` pass, while shifting the
#: Tier-1 ranking only marginally.  See
#: ``docs/bench/2026-12-02-tier1-depth-results.json``.  The plan's rule was "flip
#: the default to 8 unless the GPU measurement exceeds budget"; it did, so the
#: default stays 4 and 8 remains an explicit opt-in.
TIER1_EXHAUSTIVENESS_FAST = 4
TIER1_EXHAUSTIVENESS_DEFAULT = 4


#: Three-letter amino-acid residue names a typed anchor may declare.  Kept in
#: ``models`` (not in the CLI) so the parsing-time validator and any programmatic
#: caller reject the same set.  Includes the standard 20 plus the common
#: protonation/tautomer variants DockStudio prepares (HID/HIE/HIP/CYX/ASH/GLH/LYN)
#: and water/ion placeholders a pocket definition may legitimately name.
STANDARD_RESIDUE_NAMES: tuple[str, ...] = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    # protonation / tautomer variants produced by receptor preparation
    "HID",
    "HIE",
    "HIP",
    "CYX",
    "ASH",
    "GLH",
    "LYN",
    # non-standard but common in prepared pockets
    "MSE",
    "SEC",
    "PYL",
    "UNK",
    "HOH",
    "WAT",
)


def parse_typed_anchor(spec: str) -> tuple[str, str, str]:
    """Parse one typed anchor ``RES:CHAIN:TYPE`` into ``(residue_label, chain, kind)``.

    ``residue_label`` is the canonical ``RES<num>:CHAIN`` form used by
    ``Interaction.residue`` and by the P0 contact matcher (e.g. ``GLU179:A``).

    Validation is deliberately **strict and at parse time** (P1-11 contract):
    a typo in a residue name or an unknown PLIP type must fail when the command
    line is parsed, never reach a run that then silently matches nothing.  The
    accepted grammar is exactly ``RES:CHAIN:TYPE`` where

    * ``RES`` is one or more letters followed by a residue number
      (``GLU179``, ``ASP25``); case-insensitive, normalised to upper case;
    * ``CHAIN`` is a single alphanumeric character (``A``, ``B``, ``1``);
      use ``_`` for a chain-less receptor;
    * ``TYPE`` is one of :data:`ANCHOR_TYPED_KINDS`.
    """
    text = str(spec or "").strip()
    if not text:
        raise ValueError("typed anchor must not be empty")
    parts = text.split(":")
    if len(parts) != 3:
        raise ValueError(
            f"typed anchor must be RES:CHAIN:TYPE (e.g. 'GLU179:A:hbond'), got {spec!r}"
        )
    res_raw, chain_raw, kind_raw = (p.strip() for p in parts)
    if not res_raw or not chain_raw or not kind_raw:
        raise ValueError(f"typed anchor has an empty field: RES:CHAIN:TYPE expected, got {spec!r}")
    # Residue: letters followed by digits, optional insertion code letter.
    match = re.fullmatch(r"([A-Za-z]{2,4})(\d+)([A-Za-z]?)", res_raw)
    if match is None:
        raise ValueError(f"invalid residue {res_raw!r} in typed anchor; expected e.g. 'GLU179'")
    name = match.group(1).upper()
    number = match.group(2)
    insertion = match.group(3).upper()
    if name not in STANDARD_RESIDUE_NAMES:
        raise ValueError(
            f"unknown residue {name!r} in typed anchor; expected a standard residue name "
            f"(e.g. ALA, ARG, ASP, GLU, HIS, HID, HIE, HIP, LYS, MET, PHE, SER, THR, TYR)"
        )
    if len(chain_raw) != 1 or not (chain_raw.isalnum() or chain_raw == "_"):
        raise ValueError(
            f"invalid chain {chain_raw!r} in typed anchor; expected one alphanumeric "
            "character or '_' for a chain-less receptor"
        )
    kind = kind_raw.lower()
    if kind not in ANCHOR_TYPED_KINDS:
        raise ValueError(
            f"unknown typed-anchor type {kind_raw!r}; expected one of {ANCHOR_TYPED_KINDS}"
        )
    label = f"{name}{number}{insertion}:{chain_raw.upper()}"
    return label, chain_raw.upper(), kind


def parse_typed_anchors(specs: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Normalise a typed-anchor spec (comma list or sequence) to canonical strings.

    Each entry round-trips through :func:`parse_typed_anchor`; the result is
    ``["GLU179:A:hbond", ...]`` so the config carries exactly what the matcher
    reads and the CSV/audit trail shows the parsed form rather than raw input.
    """
    if specs is None:
        return []
    chunks: list[str] = []
    if isinstance(specs, str):
        chunks = [c.strip() for c in specs.replace(";", ",").split(",") if c.strip()]
    else:
        chunks = [str(c).strip() for c in specs if str(c).strip()]
    normalised: list[str] = []
    for chunk in chunks:
        label, _chain, kind = parse_typed_anchor(chunk)
        normalised.append(f"{label}:{kind}")
    return normalised


# ---------------------------------------------------------------------------
# P1.5 constants & strict parsers (MD-feedback §9.2)
# ---------------------------------------------------------------------------

STRAIN_SOLVENT_NONE = "none"
STRAIN_SOLVENT_OBC2 = "obc2"
STRAIN_SOLVENT_SOFT = "soft"
STRAIN_SOLVENT_MODES: tuple[str, ...] = (
    STRAIN_SOLVENT_NONE,
    STRAIN_SOLVENT_OBC2,
    STRAIN_SOLVENT_SOFT,
)

STRAIN_METHOD_OBC2 = "obc2"
STRAIN_METHOD_SOFT = "mmff94s_soft"
STRAIN_METHOD_VACUUM = "mmff94s_vacuum"

ECR_PROFILE_DEFAULT = "default"
ECR_PROFILE_NATURAL_PRODUCT = "natural-product"
ECR_PROFILE_KINASE = "kinase"
ECR_PROFILES: tuple[str, ...] = (
    ECR_PROFILE_DEFAULT,
    ECR_PROFILE_NATURAL_PRODUCT,
    ECR_PROFILE_KINASE,
)

TCM_TRACK_DUAL = "dual"
TCM_TRACK_GLYCOSIDE = "glycoside"
TCM_TRACK_AGLYCONE = "aglycone"
TCM_TRACK_MODES: tuple[str, ...] = (
    TCM_TRACK_DUAL,
    TCM_TRACK_GLYCOSIDE,
    TCM_TRACK_AGLYCONE,
)
TCM_TRACK_NON_GLYCOSIDE = "non_glycoside"


class AnchorMotifGroup(BaseModel):
    """Parsed multi-dentate PLIP pharmacophore motif group (P1.5 §9.2.1)."""

    name: str
    operator: Literal["and", "or"]
    teeth: list[str]
    weight: float = 1.0


def _split_motif_teeth(body: str) -> tuple[str, list[str]]:
    has_plus = "+" in body
    has_pipe = "|" in body
    if has_plus and has_pipe:
        raise ValueError(
            f"anchor motif group cannot mix '+' and '|' in one group: {body!r}; "
            "split into separate ';' groups"
        )
    if has_plus:
        op = "and"
        raw_parts = [p.strip() for p in body.split("+") if p.strip()]
    elif has_pipe:
        op = "or"
        raw_parts = [p.strip() for p in body.split("|") if p.strip()]
    else:
        op = "or"
        raw_parts = [body.strip()] if body.strip() else []
    if not raw_parts:
        raise ValueError(f"anchor motif group has no residues: {body!r}")

    # Support shared trailing ':TYPE' (e.g. GLU179:A+MET181:A:hbond) as well as
    # per-tooth ':TYPE' (e.g. GLU179:A:hbond+MET181:A:hbond).
    shared_kind: str | None = None
    last_fields = raw_parts[-1].split(":")
    if len(last_fields) == 3 and all(p.count(":") == 1 for p in raw_parts[:-1]):
        shared_kind = last_fields[2].strip()

    teeth: list[str] = []
    for part in raw_parts:
        if part.count(":") == 1 and shared_kind is not None:
            candidate = f"{part}:{shared_kind}"
        else:
            candidate = part
        label, _chain, kind = parse_typed_anchor(candidate)
        teeth.append(f"{label}:{kind}")
    return op, teeth


def parse_anchor_motifs(
    specs: str | list[str] | tuple[str, ...] | None,
) -> list[AnchorMotifGroup]:
    """Parse ``--anchor-motifs`` into validated :class:`AnchorMotifGroup` entries.

    Syntax: ``[name[@weight]=]RES:CHAIN(+|...|)RES:CHAIN[:TYPE];...``
    Examples:
      * ``hinge=GLU179:A+MET181:A:hbond;cat=LYS131:A|ASP247:A:any``
      * ``hinge@2.0=GLU179:A:hbond+MET181:A:hbond``
    """
    if specs is None:
        return []
    if isinstance(specs, str):
        chunks = [c.strip() for c in specs.split(";") if c.strip()]
    else:
        chunks = [str(c).strip() for c in specs if str(c).strip()]

    groups: list[AnchorMotifGroup] = []
    for idx, chunk in enumerate(chunks, start=1):
        name = f"motif_{idx}"
        weight = 1.0
        body = chunk
        if "=" in chunk:
            header, _, body = chunk.partition("=")
            header = header.strip()
            body = body.strip()
            if not header:
                raise ValueError(f"anchor motif group has empty name before '=': {chunk!r}")
            if "@" in header:
                name_raw, _, weight_raw = header.partition("@")
                name = name_raw.strip()
                if not name:
                    raise ValueError(f"anchor motif group has empty name in {chunk!r}")
                try:
                    weight = float(weight_raw.strip())
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"invalid weight {weight_raw!r} in anchor motif {chunk!r}"
                    ) from exc
                if not math.isfinite(weight) or weight <= 0.0:
                    raise ValueError(f"anchor motif weight must be finite and > 0, got {weight!r}")
            else:
                name = header
        op, teeth = _split_motif_teeth(body)
        groups.append(AnchorMotifGroup(name=name, operator=op, teeth=teeth, weight=weight))
    return groups


def format_anchor_motif_group(group: AnchorMotifGroup) -> str:
    """Format an :class:`AnchorMotifGroup` into its canonical single-group string."""
    sep = "+" if group.operator == "and" else "|"
    body = sep.join(group.teeth)
    prefix = group.name if math.isclose(group.weight, 1.0) else f"{group.name}@{group.weight:g}"
    return f"{prefix}={body}"


def parse_flex_residues(specs: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Normalise flexible side-chain specs into ``['CHAIN:RESNUM', ...]`` (max 10).

    Accepts both ``'A:131'`` (``prepare_flex_variant`` native syntax) and
    ``'LYS131:A'`` (matching ``--anchor-residues``), normalising both to
    ``'A:131'``.
    """
    if specs is None:
        return []
    if isinstance(specs, str):
        chunks = [c.strip() for c in specs.replace(";", ",").split(",") if c.strip()]
    else:
        chunks = [str(c).strip() for c in specs if str(c).strip()]
    out: list[str] = []
    for chunk in chunks:
        if ":" not in chunk:
            raise ValueError(
                f"invalid flex residue {chunk!r}; expected 'CHAIN:RESNUM' (A:131) or 'RESNUM:CHAIN' (LYS131:A)"
            )
        left, right = (p.strip().upper() for p in chunk.split(":", 1))
        if len(left) == 1 and left.isalnum() and re.fullmatch(r"\d+[A-Z]?", right):
            norm = f"{left}:{right}"
        elif len(right) == 1 and right.isalnum() and re.fullmatch(r"[A-Z]{2,4}\d+[A-Z]?", left):
            m = re.fullmatch(r"[A-Z]{2,4}(\d+[A-Z]?)", left)
            assert m is not None
            norm = f"{right}:{m.group(1)}"
        else:
            raise ValueError(f"invalid flex residue {chunk!r}; expected 'A:131' or 'LYS131:A'")
        if norm not in out:
            out.append(norm)
    if len(out) > 10:
        raise ValueError(f"at most 10 flexible residues supported, got {len(out)}")
    return out


class ScreeningConfig(BaseModel):
    """三级漏斗高通量虚拟筛选配置。"""

    receptor_id: str = ""
    library_id: str = ""
    box: Box | None = None
    tcm_mode: bool = True
    tcm_deglycosylation: bool = True  # 自动衍生中药苷元同屏比对
    enable_tiered_funnel: bool = True  # 启用 Tier1 -> Tier2 -> Tier3 级联漏斗
    tier1_keep_ratio: float = 0.15  # Tier 1 晋级比例 (按 SILE 排序)
    #: P1-9 dual-track promotion: the second half of ``SILE Top X% ∪ Affinity Top
    #: Y%``.  Pure SILE is size-biased (``-dG / N_heavy^0.3``), so a 420-550 Da
    #: kinase-sized inhibitor loses to a small fragment even when its binding
    #: energy is far better.  The union restores those molecules without giving
    #: up the efficiency signal.  Set to ``0.0`` to reproduce the pre-P1
    #: single-track SILE-only cut-off exactly.
    tier1_affinity_ratio: float = 0.15
    #: Size-correction exponent of SILE (P1-9, ``--sile-exponent``).  0.3 is the
    #: historical value and stays the default; it is exposed so a project can
    #: retune the size bias without patching the scorer.
    sile_exponent: float = 0.3
    tier1_max_candidates: int = 1000  # Tier 1 最多保留数
    #: Tier-1 **search depth** (P1-10, plan §P1-10).  The cheap HTVS pass used to
    #: hard-code ``DockParams(exhaustiveness=4)`` in ``_run_tier1_workers`` /
    #: ``_run_tier1_batch``; on Uni-Dock that maps to ``--search_mode fast``
    #: (exh 128 / max_step 20 internally).  ``8`` maps to ``balance`` (exh 384 /
    #: max_step 40) and costs ~3x the GPU time per molecule - see
    #: ``docs/bench/2026-12-02-tier1-depth-results.json`` for the measured
    #: throughput on the Tesla P4 and the full-library projection.
    #:
    #: The default stays **4** on purpose.  The plan proposed flipping the
    #: default to 8 and only kept 4 if the GPU measurement exceeded budget; the
    #: measurement (500-molecule sample, real Uni-Dock) shows exh=8 is ~3x the
    #: per-molecule cost *and* moves the ranking almost nothing (see the report),
    #: so raising it would spend a 3x budget on a change the external ruler cannot
    #: see.  ``--tier1-fast`` (=4) therefore remains the default, and 8 is opt-in.
    #:
    #: Depth is a *Tier-1 only* knob: Tier 2 (SP Balanced, 3 seeds) keeps its own
    #: ``exhaustiveness=8`` regardless, so this cannot quietly cheapen the
    #: confirmation pass.
    #: See :data:`TIER1_EXHAUSTIVENESS_DEFAULT` for the value and why.
    tier1_exhaustiveness: int = Field(default=TIER1_EXHAUSTIVENESS_DEFAULT, ge=1, le=64)
    tier1_seed: int = Field(default_factory=generate_seed)
    tier2_seeds: list[int] = Field(default_factory=lambda: generate_seeds(3))
    tier2_keep_ratio: float = 0.02  # Tier 2 晋级比例
    tier2_max_candidates: int = 100  # Tier 2 最多保留数
    max_strain_kcal: float = 8.0  # 配体构象张力能上限
    #: Strain tiering policy (P1-9).  ``"veto"`` is the exact P0 behaviour: a pose
    #: whose MMFF94s strain exceeds the threshold is rejected at Tier 2 (the only
    #: thing that made it into SILE was the strain-corrected affinity).  ``"penalty"``
    #: (default) keeps the same strain-corrected affinity in SILE but only rejects
    #: poses above :attr:`strain_hard_cap_kcal`, i.e. it tiers the decision instead
    #: of vetoing at the advisory line.
    #:
    #: Why ``penalty`` is the default (measured, not assumed).  On the 971-candidate
    #: tier-2 counterfactual (three Uni-Dock seeds, same engine/params as
    #: production) 47 of 66 tier-1 glycosides were rejected as ``tier2_strain`` with
    #: strains of 8.44-52.17 kcal/mol (median 17.02), while glycoside strain has a
    #: median of 16.00 vs 1.57 kcal/mol for non-glycosides (10.2x) and the worst
    #: strain among the final tier-3 top-100 was only 2.96.  MMFF94s magnitudes of
    #: that size track size/flexibility (N_heavy ~= 31, many rotatable exocyclic
    #: bonds), not pose absurdity, so a hard veto at 8 kcal/mol systematically
    #: deletes a whole chemotype.
    #:
    #: **Counter-evidence that must not be omitted when reporting this switch:**
    #: (a) removing the hard veto rescues exactly **one** glycoside
    #: (``01614001_glycoside``, raw SILE 3.633 > the 3.4497 corrected-SILE cut-off);
    #: the other seven strain-clean glycosides were already below the cut-off on raw
    #: SILE, (b) the tier-2 dual-track counterfactual (P1-9 B) showed **zero** gain:
    #: those 8 strain-clean glycosides enter 0 tier-3 slots under either single- or
    #: dual-track promotion, and (c) the real tier-2 bottleneck is the SILE ranking
    #: *after* the strain penalty (a size bias), which is a P2 decision (soft
    #: penalty / stratification / a glycoside quota).  This option must therefore
    #: never be advertised as "raising glycoside coverage".
    #:
    #: Resume semantics: a checkpoint row keeps the verdict it was *measured*
    #: under (``is_strain_ok`` is restored verbatim).  Resuming a P0 ``veto`` run
    #: with ``penalty`` therefore does not retroactively re-admit the molecules
    #: that run already rejected - re-adjudicating recorded evidence silently is
    #: exactly the kind of rewrite the audit trail exists to prevent.
    strain_mode: Literal["veto", "penalty"] = "penalty"
    #: Absolute rejection bound of the ``penalty`` mode (kcal/mol).  ``None`` -
    #: the default - resolves to ``2 * max_strain_kcal`` (= 16.0 at the default
    #: 8.0), so the advisory line and the rejection line stay coupled; set it
    #: explicitly to decouple them.  It still rejects genuinely absurd conformers
    #: (the glycoside tail reaches 52 kcal/mol).  Unused in ``veto`` mode.  A value
    #: that is not finite/positive is a configuration error, not a silent fallback.
    strain_hard_cap_kcal: float | None = None
    #: Per-chemotype overrides of the *threshold* (kcal/mol), keyed by
    #: :data:`STRAIN_CHEMOTYPES` (``plain`` / ``glycoside`` / ``aglycone`` /
    #: ``macrocycle``); a chemotype without an entry falls back to the global
    #: :attr:`max_strain_kcal`.  The override replaces the global threshold in
    #: whichever mode is active (veto line or, scaled by the cap rule in
    #: :meth:`strain_cap_for`, the penalty hard cap), so a project that has measured
    #: a chemotype's own strain distribution (e.g. sugar-bearing ligands with extra
    #: exocyclic torsions) can widen it without touching the rest of the funnel.
    #: Empty by default *on purpose*: shipping a built-in glycoside override would
    #: make ``veto`` stop reproducing the P0 behaviour it exists to preserve.
    strain_thresholds_by_chemotype: dict[str, float] = Field(default_factory=dict)
    max_rmsd_seed: float = 2.0  # 跨种子构象自洽 RMSD 上限 (Å)
    max_sigma_dG: float = 0.35  # 跨种子亲和力标准差上限 (kcal/mol)
    anchor_residues: list[str] = Field(default_factory=list)  # 关键药效团锚定残基，如 ["ASP25:A"]
    #: Anchor-match semantics (P1-11).  ``contact`` = the P0 4 Å heavy-atom
    #: contact rule; ``hbond`` = only a hydrogen bond to the residue counts;
    #: ``typed`` = each anchor declares ``RES:CHAIN:TYPE`` and must carry an
    #: interaction of that PLIP type.  Anchors written in typed syntax are
    #: normalised to their residue label for the contact/hbond fallback, so a
    #: degraded PLIP run cannot silently turn "typed" into "contact" while still
    #: labelling the result typed (the fallback is reported in ``Alerts``).
    anchor_mode: Literal["contact", "hbond", "typed"] = ANCHOR_MODE_CONTACT
    #: Typed-anchor specification (P1-11): ``["GLU179:A:hbond", "MET181:A:any"]``.
    #: Kept separate from :attr:`anchor_residues` so the P0 field keeps its exact
    #: documented format; ``anchor_mode="typed"`` reads this list.
    anchor_typed: list[str] = Field(default_factory=list)
    #: Multi-dentate PLIP pharmacophore motif specification (P1.5 §9.2.1),
    #: e.g. ``["hinge=GLU179:A:hbond+MET181:A:hbond", "cat=LYS131:A:any|ASP247:A:any"]``.
    anchor_motifs: list[str] = Field(default_factory=list)
    #: Solvent model for conformational strain evaluation (P1.5 §9.2.2).
    strain_solvent: Literal["none", "obc2", "soft"] = STRAIN_SOLVENT_OBC2
    #: OOD-aware ECR weight preset (P1.5 §9.2.3).
    ecr_profile: Literal["default", "natural-product", "kinase"] = ECR_PROFILE_DEFAULT
    #: TCM glycoside vs aglycone/non-glycoside competition track & quota (P1.5 §9.2.5).
    tcm_track: Literal["dual", "glycoside", "aglycone"] = TCM_TRACK_DUAL
    tcm_track_quota: float = Field(default=0.0, ge=0.0, le=1.0)
    #: Run the isolated PLIP pass on Tier-3 candidates (P1-11).  Default **on**,
    #: but only for the first :attr:`plip_tier3_top_n` candidates of the delivered
    #: ranking (Top 100), because PLIP costs ~0.5-4 s per pose.  A missing/broken
    #: PLIP installation degrades to the builtin geometry fallback and records
    #: ``PLIP_UNAVAILABLE`` in ``Alerts``; the four ``PLIP_*`` columns stay empty
    #: (never 0 - "not measured" must not read as "measured zero").
    enable_plip_tier3: bool = True
    plip_tier3_top_n: int = Field(default=100, ge=0)
    #: ECR metric weights (P1-10), parsed from ``--ecr-weights``.  Empty = the
    #: P0 default set ``affinity_mean=.3 / sile=.3 / cnn_score=.2 /
    #: anchor_match_ratio=.2``.  Weights are **normalised by
    #: :func:`dockstudio.analysis.scoring_rigor.parse_ecr_weights`**, and metrics
    #: absent from a run (no GNINA -> no ``cnn_score``) drop out before
    #: normalisation, so a partial pipeline never silently discounts a metric.
    #:
    #: ``affinity_corrected`` is accepted but not default: it is
    #: ``ΔG_raw + 0.5*max(0, ΔE_strain-3)`` (P1-9), i.e. the strain-penalised form
    #: of ``affinity_mean``.  Weighting both counts one binding signal twice, so the
    #: parser warns; a run wanting the strain penalty inside ECR should replace
    #: ``affinity_mean`` with it rather than add it.
    ecr_weights: dict[str, float] = Field(default_factory=dict)
    #: Explicit ECR decay scale ``sigma_r`` (``--ecr-sigma``).  ``None`` keeps the
    #: P0 rule ``max(1.0, sigma_fraction * N)``.
    ecr_sigma: float | None = None
    #: The *N*-fraction behind the default sigma rule.  ``0.05`` reproduces P0
    #: exactly.  Exposed so the external 4,580-compound benchmark can measure
    #: whether 0.10 ranks better - **no answer is preset here**; 0.05 stays until
    #: that measurement says otherwise.
    ecr_sigma_fraction: float | None = None
    enable_gnina_rescore: bool = True  # 启用 GNINA CNN 正交重打分 (GPU 可用时)
    engine: str = "vina"  # 首选引擎
    cpu: int = Field(default_factory=_default_cpu)
    #: Multi-tenant GPU pinning (P2-14): e.g. ``"0"`` -> ``CUDA_VISIBLE_DEVICES=0``.
    gpu_id: str | None = None
    #: Flexible side-chain residues (P2-13): normalised ``["A:131", "A:247"]``.
    flex_residues: list[str] = Field(default_factory=list)
    #: PoseCheck gate (P0a-4, plan v2 §三).  ``"error"`` (default) blocks a candidate
    #: whose pose carries a *bond-length* issue (PoseBusters ``bond_length(s)`` /
    #: builtin ``bond_length`` rule) from Tier 3 and from the final table; every
    #: other PoseCheck issue stays an ``Alerts``-only warning.  ``"warn"`` restores
    #: the previous "write the Alerts column, never block" behaviour.
    posecheck_gate: str = "error"
    #: Macrocycle handling (P0b-6, plan §P0b-6).  ``rigid`` prepares ``>= 12``-ring
    #: ligands with rigid macrocycles (compatible with Uni-Dock/GNINA/PoseBusters);
    #: ``flexible`` keeps Meeko's flexible-ring default (Vina only); ``auto-split``
    #: (default) routes non-macrocyclic ligands to the GPU path and accounts
    #: macrocycles separately.  Declared as a ``Literal`` so a typo is a
    #: configuration error instead of a silent fallback.
    macrocycle_mode: Literal["rigid", "flexible", "auto-split"] = "auto-split"
    #: Full-library export switch (P0a-2).  ``True`` (default) writes
    #: ``full_library_scores.csv`` (one row per docked ligand, never trimmed by the
    #: funnel); ``False`` means the runner must not produce the file at all - the
    #: CLI flag is a real export switch, not a "write it and delete it afterwards"
    #: post-processing step (that would leave a silent residue when the unlink
    #: fails and would delete a product the checkpoint already paid for).
    report_all: bool = True
    #: Intermediate scratch directory governance (Direction 5):
    #: ``"compact"`` (default) streams intermediate Tier-1/Tier-2 ``MODEL 1`` PDBQT
    #: poses into ``intermediate_poses.jsonl.gz`` and removes scratch subdirectories
    #: to eliminate ExFAT/NFS small-file inode storms; ``"keep"`` preserves all raw
    #: ``tier1/``, ``tier2/``, ``tier3/``, ``docking/`` directories; ``"purge"``
    #: deletes intermediate scratch directories without writing the gzip archive.
    scratch_policy: Literal["compact", "keep", "purge"] = "compact"

    # --- Strain tiering resolution (P1-9) ---------------------------------
    @model_validator(mode="after")
    def _resolve_strain_policy(self) -> ScreeningConfig:
        """Materialise/validate the strain policy once, at construction time.

        ``strain_hard_cap_kcal`` is stored resolved (``2 * max_strain_kcal`` when
        the caller passed nothing) so every reader - the runner, the ledger, the
        report - sees the same number instead of re-deriving it and disagreeing.
        Invalid values raise: a NaN cap or a chemotype key the classifier never
        emits would otherwise become a silent no-op in the funnel hot path.
        """
        if self.strain_hard_cap_kcal is None:
            # Derived, not supplied: it inherits whatever the caller set as
            # ``max_strain_kcal`` - including a negative "zero tolerance" value,
            # which the CLI has always accepted (``--strain-threshold -10.0``
            # vetoes every pose with ΔE >= 0).  Validating the *derived* number as
            # positive would turn that documented behaviour into a config error.
            derived = 2.0 * float(self.max_strain_kcal)
            if not math.isfinite(derived):
                raise ValueError(
                    "strain_hard_cap_kcal could not be derived from max_strain_kcal="
                    f"{self.max_strain_kcal!r}; pass strain_hard_cap_kcal explicitly"
                )
            self.strain_hard_cap_kcal = derived
        else:
            cap = float(self.strain_hard_cap_kcal)
            # An *explicit* cap must be finite and positive: a 0/negative bound
            # would veto every molecule, which is never what "I set a cap" means.
            if not math.isfinite(cap) or cap <= 0.0:
                raise ValueError(
                    f"strain_hard_cap_kcal must be a finite positive number, got {cap!r}"
                )
            self.strain_hard_cap_kcal = cap
        for chemotype, value in dict(self.strain_thresholds_by_chemotype).items():
            key = str(chemotype)
            if key not in STRAIN_CHEMOTYPES:
                raise ValueError(
                    f"strain_thresholds_by_chemotype: unknown chemotype {key!r}; "
                    f"expected one of {STRAIN_CHEMOTYPES}"
                )
            try:
                threshold = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"strain_thresholds_by_chemotype[{key!r}] must be a number, got {value!r}"
                ) from exc
            # Finite, but not necessarily positive: the global threshold has
            # always accepted a negative "zero tolerance" value, so an override
            # must be able to say the same thing for one chemotype.
            if not math.isfinite(threshold):
                raise ValueError(
                    f"strain_thresholds_by_chemotype[{key!r}] must be finite, got {threshold!r}"
                )
            self.strain_thresholds_by_chemotype[key] = threshold
        return self

    @model_validator(mode="after")
    def _resolve_anchor_policy(self) -> ScreeningConfig:
        """Validate and normalise the P1-11 anchor policy once, at construction.

        * ``anchor_mode="typed"`` requires at least one typed anchor and every
          entry must parse (unknown residue / unknown type / bad chain is an
          error, never a silent no-match).
        * ``anchor_mode="contact"`` keeps the P0 ``anchor_residues`` list as the
          only source of truth; typed anchors are still validated if supplied
          (a typo must not hide behind an inactive mode).
        * Every typed anchor also contributes its residue label to
          ``anchor_residues`` so the degraded (contact) path still has a defined
          target set instead of matching nothing.
        """
        typed = parse_typed_anchors(self.anchor_typed)
        motifs = parse_anchor_motifs(self.anchor_motifs)
        if self.anchor_mode == ANCHOR_MODE_TYPED and not typed:
            raise ValueError(
                "anchor_mode='typed' requires at least one --anchor-typed 'RES:CHAIN:TYPE' entry"
            )
        self.anchor_typed = typed
        self.anchor_motifs = [format_anchor_motif_group(g) for g in motifs]
        if typed or motifs:
            labels = [spec.rsplit(":", 1)[0] for spec in typed]
            for group in motifs:
                for tooth in group.teeth:
                    labels.append(tooth.rsplit(":", 1)[0])
            existing = [str(a).strip().upper() for a in self.anchor_residues if str(a).strip()]
            for label in labels:
                if label not in existing:
                    existing.append(label)
            self.anchor_residues = existing
        return self

    def strain_threshold_for(self, chemotype: str | None = None) -> float:
        """High-strain threshold (kcal/mol) that governs ``chemotype``.

        The per-chemotype override wins; otherwise the global
        :attr:`max_strain_kcal` applies.  This is the advisory line
        (``is_high_strain``) and, in ``veto`` mode, the rejection line.
        """
        override = self.strain_thresholds_by_chemotype.get(str(chemotype or ""))
        if override is not None:
            return float(override)
        return float(self.max_strain_kcal)

    def strain_cap_for(self, chemotype: str | None = None) -> float:
        """Rejection hard cap (kcal/mol) used by ``penalty`` mode for ``chemotype``.

        The cap is :attr:`strain_hard_cap_kcal`, but never stricter than the
        chemotype's own threshold - otherwise a per-chemotype override that raised
        the threshold above the global cap would be silently void for exactly the
        chemotype it was written for.
        """
        base = float(
            self.strain_hard_cap_kcal
            if self.strain_hard_cap_kcal is not None
            else 2.0 * float(self.max_strain_kcal)
        )
        return max(base, self.strain_threshold_for(chemotype))


class ScreeningCandidateRow(BaseModel):
    """高通量筛选最终多维评估行。"""

    rank: int = 0
    ligand_id: str
    ligand_name: str = ""
    derivative_type: str = "original"  # original | aglycone | stereoisomer
    parent_id: str | None = None
    smiles: str = ""
    affinity_mean: float = 0.0  # kcal/mol (多 seed 均值)
    affinity_std: float = 0.0  # kcal/mol (多 seed 标准差)
    affinity_seed0: float | None = (
        None  # kcal/mol (主种子 seed_0 单次对接值, 供 /verify T1 重算对齐)
    )
    pose_rmsd_seed: float | None = None  # 跨种子构象自洽 RMSD (Å)
    le: float = 0.0  # Ligand Efficiency (-dG / N_heavy)
    sile: float = 0.0  # Size-Independent LE (-dG / N_heavy^0.3)
    lle: float = 0.0  # Lipophilic LE (pKd - cLogP)
    strain_energy: float = 0.0  # 配体内部构象张力能 (kcal/mol)
    affinity_corrected: float | None = None  # ΔG_corr = ΔG_raw + 0.5*max(0, ΔE_strain-3.0)
    cnn_score: float | None = None  # GNINA CNN Pose Score (0~1)
    cnn_affinity: float | None = None  # GNINA CNN pKd
    anchor_match_ratio: float = 1.0  # 关键残基相互作用满足率 (0~1)
    posebusters_ok: bool = True  # 物理几何质检是否通过
    ecr_score: float = 0.0  # 指数共识综合得分 (越高越好)
    ecr_rank: int = 0  # ECR 排名
    cluster_id: int = 0  # Murcko/Butina 骨架簇编号
    is_cluster_rep: bool = False  # 是否为该骨架簇代表分子
    best_pose_path: str | None = None  # 真实最优对接构象文件绝对路径 (交付 poses/ 时使用)
    alerts: list[str] = Field(default_factory=list)  # PAINS / 中药假阳性警示标签
    # --- P1-8 dual-track ranking (all Optional/defaulted: old checkpoints load unchanged) ---
    #: 排名分轨：原始/立体异构体走 ``parent``，TCM 水解衍生的苷元走 ``aglycone``。
    #: 两轨在 ``Rank_By_Affinity`` / ``Rank_By_ECR`` 上**各自**从 1 开始编号，
    #: 这样"苷元与母体同榜"不会因为苷元数量多而挤占母体的榜内位次。
    track: Literal["parent", "aglycone"] = "parent"
    #: 本轨内按 ``affinity_mean``（越低越好，仅物理可用的负值）的 1-based 名次；0 = 未排名。
    rank_by_affinity: int = 0
    #: 本轨内按 ECR 复合分（``ecr_score`` 越高越好）的 1-based 名次；0 = 未排名。
    rank_by_ecr: int = 0
    #: PAINS/Brenk/TCM 结构性警示为 0 时才是 clean；``None`` = 旧 checkpoint 未记录，
    #: 导出时由 ``alerts`` 兜底推断（P1-12 的簇代表选择也复用同一判定）。
    pains_clean: bool | None = None
    #: 该骨架簇内被推举的"干净代表"（P1-12 实现选择逻辑；P1-8 先交付列）。
    is_clean_cluster_rep: bool = False
    # --- P1-11 PLIP typed interaction columns (filled by the Tier-3 PLIP pass) ---
    plip_hbonds: int | None = None
    plip_anchor_hbonds: int | None = None
    plip_hydrophobic: int | None = None
    plip_pi_salt_bridge: int | None = None
    # --- P1.5 MD-feedback columns (§9.2) ---
    strain_method: str = ""
    geometry_defect_gate: str = "PASS"
    plip_motif_score: float | None = None
    plip_bidentate_hit: bool | None = None
    plip_matched_motifs: str = ""
    tcm_track: str = TCM_TRACK_NON_GLYCOSIDE
    track_rank: int = 0
    is_track_rep: bool = False

    def model_post_init(self, __context: Any, /) -> None:
        """Derive ``track`` from ``derivative_type`` (single source of truth).

        ``track`` is deliberately *not* independently settable: a row whose
        ``derivative_type`` says ``aglycone`` but whose ``track`` says ``parent``
        would silently double-count one molecule in the parent leaderboard.  The
        only aglycone track is the TCM-derived ``aglycone`` derivative type;
        ``original``/``stereoisomer`` rows belong to the parent track.
        """
        self.track = "aglycone" if self.derivative_type == "aglycone" else "parent"


class ScreeningFunnelReport(BaseModel):
    """三级漏斗全链路损耗统计与交付报告。

    Mass-conservation invariants (both must hold, see :attr:`is_conserved`):

    1. Preparation stage:
       ``n_raw - (n_desalt_fail + n_dedup + n_chiral_fail + n_prep_fail + n_prep_timeout)
       == n_ready``
    2. Docking + funnel stage:
       ``n_ready + n_aglycone_generated - (n_dock_failed + n_funnel_filtered) == n_docked_success``

    ``n_aglycone_generated`` records the extra TCM dual-track aglycone derivatives
    added to the docking pool (they are derivatives, not new library entries, so
    they must be disclosed explicitly instead of silently inflating the pool).
    ``n_funnel_filtered`` records molecules eliminated by the hierarchical funnel
    thresholds (Tier-1/Tier-2 ratio cut-offs, convergence/strain QC rejection, the
    PoseCheck bond-length gate) and is deliberately kept separate from
    ``n_dock_failed`` (engine crashes), so that "正常淘汰" and "对接程序失败" never
    share the same accounting bucket.

    ``n_prep_timeout`` is the Stage-2 watchdog bucket (P0a-5): a conformer
    generation that exceeded ``prep_timeout`` and was killed.  It is a real
    preparation loss (it closes the same identity as ``n_prep_fail``) but is kept
    as its own counter so a hung embed is never reported as a chemistry failure.

    ``n_posecheck_gated`` counts candidates the ``posecheck_gate="error"`` rule
    removed from the final table because of a bond-length issue (P0a-4).  It is a
    *sub-count* of ``n_funnel_filtered`` - published separately for the audit
    trail, never added on top of it.
    ``n_aborted`` is a fourth bucket: molecules the run never got to because it was
    cancelled or hard-aborted.  Folding those into ``n_funnel_filtered`` used to make
    a truncated run look conserved, which is exactly the failure mode this field
    exists to prevent.
    """

    n_raw: int = 0
    n_aglycone_generated: int = 0
    n_desalt_fail: int = 0
    n_dedup: int = 0
    n_chiral_fail: int = 0
    n_prep_fail: int = 0
    n_prep_timeout: int = 0
    n_ready: int = 0
    n_tier1_in: int = 0
    n_tier1_out: int = 0
    n_tier2_in: int = 0
    n_tier2_out: int = 0
    n_tier3_in: int = 0
    n_tier3_out: int = 0
    n_tier1_filtered: int = 0
    n_tier2_filtered: int = 0
    n_funnel_filtered: int = 0
    n_dock_failed: int = 0
    n_docked_success: int = 0
    #: Candidates removed by the PoseCheck bond-length gate (already inside
    #: ``n_funnel_filtered``; see the class docstring).
    n_posecheck_gated: int = 0
    #: Molecules never evaluated because the run was cancelled or hard-aborted.
    #: Kept as its own bucket so a truncated run cannot masquerade as a complete one:
    #: without it, un-evaluated molecules were absorbed into ``n_funnel_filtered``
    #: (a "threshold rejection" bucket) and the mass balance still closed.
    n_aborted: int = 0
    funnel_csv_path: str | None = None
    checkpoint_path: str | None = None
    results_csv_path: str | None = None
    #: P0a-2: non-None when ``--report-all`` was requested but
    #: ``full_library_scores.csv`` could not be written.  A swallowed export
    #: failure used to return a "successful" report while silently dropping 98.5%
    #: of the paid-for scores, so this is a machine-readable hard failure (the CLI
    #: exits non-zero and ``verify`` fails T5 when ``export_status.json`` says so).
    full_library_export_error: str | None = None
    #: P0a-3: same for the chemotype retention table (advisory, not fatal).
    chemotype_export_error: str | None = None
    candidates: list[ScreeningCandidateRow] = Field(default_factory=list)

    @property
    def prep_losses(self) -> int:
        return (
            self.n_desalt_fail
            + self.n_dedup
            + self.n_chiral_fail
            + self.n_prep_fail
            + self.n_prep_timeout
        )

    @property
    def n_docking_pool(self) -> int:
        """Total ligands actually submitted to docking (incl. derived aglycones)."""
        return self.n_ready + self.n_aglycone_generated

    @property
    def is_balanced(self) -> bool:
        """Do the books add up?  Pure arithmetic, aborted molecules included.

        A truncated run can be perfectly balanced (every molecule sits in exactly one
        bucket, some of them ``n_aborted``), so this alone must never be read as "the
        screening completed".
        """
        prep_conserved = self.n_raw - self.prep_losses == self.n_ready
        dock_conserved = (
            self.n_docking_pool - (self.n_dock_failed + self.n_funnel_filtered + self.n_aborted)
            == self.n_docked_success
        )
        return prep_conserved and dock_conserved

    @property
    def exports_ok(self) -> bool:
        """True when every *required* delivery artefact was actually written."""
        return self.full_library_export_error is None

    @property
    def is_conserved(self) -> bool:
        """Books balance **and** nothing was abandoned -- i.e. a complete run.

        Keeping ``n_aborted`` out of the verdict (while inside :attr:`is_balanced`)
        is deliberate: folding abandoned molecules back into the balance is how a
        cancelled run used to look complete, and reporting ``is_conserved=True`` for
        a truncated screening is exactly the failure this project keeps re-learning.
        """
        return self.is_balanced and self.n_aborted == 0

    def to_funnel_rows(self) -> list[tuple[str, int]]:
        return [
            ("raw", self.n_raw),
            ("aglycone_generated", self.n_aglycone_generated),
            ("desalt", self.n_desalt_fail),
            ("dedup", self.n_dedup),
            ("chiral_failed", self.n_chiral_fail),
            ("prep_failed", self.n_prep_fail),
            ("prep_timeout", self.n_prep_timeout),
            ("tier1_filtered", self.n_tier1_filtered),
            ("tier2_filtered", self.n_tier2_filtered),
            ("funnel_filtered", self.n_funnel_filtered),
            # Audit sub-count of funnel_filtered (P0a-4); /verify T5 reads only
            # funnel_filtered, so this row is informational and never additive.
            ("posecheck_gated", self.n_posecheck_gated),
            ("dock_failed", self.n_dock_failed),
            ("docked_success", self.n_docked_success),
        ]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DockStudioError(Exception):
    """Base error with a user-readable message."""


class EngineUnavailableError(DockStudioError):
    """Engine binary missing or unsupported on this platform."""


class PreparationError(DockStudioError):
    """Receptor/ligand preparation failed."""


class DockingError(DockStudioError):
    """Engine run failed (nonzero exit, unparseable output, timeout)."""

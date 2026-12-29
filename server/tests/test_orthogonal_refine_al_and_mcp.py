"""Comprehensive unit & integration tests for Direction 4 (Physics-AI 3D orthogonal
consensus + pocket-restrained force-field relaxation) and Direction 3 (Active Learning
surrogate screening + Native MCP JSON-RPC 2.0 server).
"""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from dockstudio.analysis.orthogonal_refine import (
    evaluate_single_orthogonal_3d,
    parse_receptor_ca,
    relax_pose_in_pocket,
)
from dockstudio.cli import main as cli_main
from dockstudio.config import Settings
from dockstudio.core.active_learning import run_active_learning_screen
from dockstudio.core.orchestrator import PrepareRegistry
from dockstudio.degradation import LEDGER
from dockstudio.engines.base import BaseEngine, EngineManifest
from dockstudio.mcp_server import MCP_TOOLS, serve_mcp_stdio
from dockstudio.models import Box, DockParams, DockResult, Pose
from dockstudio.prep.library import prepare_library
from dockstudio.prep.receptor import prepare_receptor

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _write_boltz_mock_cif(
    cif_path: Path,
    ref_ca: list[tuple[str, int, tuple[float, float, float]]],
    lig_mol_heavy: Chem.Mol,
    *,
    rot_deg: float = 37.0,
    shift_global: tuple[float, float, float] = (45.0, -30.0, 18.0),
    pocket_drift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    permute_order: list[int] | None = None,
) -> Path:
    """Create a realistic Boltz-2 style mmCIF in an arbitrary rotated/translated 3D frame."""
    theta = math.radians(rot_deg)
    rot = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    t_vec = np.array(shift_global, dtype=float)
    drift_vec = np.array(pocket_drift, dtype=float)

    lines = [
        "data_boltz_pred",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
    ]
    atom_id = 1
    for chain, resseq, xyz in ref_ca:
        tx, ty, tz = (np.array(xyz, dtype=float) @ rot.T + t_vec).tolist()
        lines.append(
            f"ATOM {atom_id} C CA ALA {chain} {resseq} {tx:.3f} {ty:.3f} {tz:.3f}"
        )
        atom_id += 1

    conf = lig_mol_heavy.GetConformer()
    indices = permute_order if permute_order is not None else list(range(lig_mol_heavy.GetNumAtoms()))
    for out_i, src_idx in enumerate(indices, start=1):
        at = lig_mol_heavy.GetAtomWithIdx(src_idx)
        pos = np.array(conf.GetAtomPosition(src_idx), dtype=float) + drift_vec
        tx, ty, tz = (pos @ rot.T + t_vec).tolist()
        sym = at.GetSymbol().upper()
        lines.append(
            f"HETATM {atom_id} {sym} {sym}{out_i} LIG L 1 {tx:.3f} {ty:.3f} {tz:.3f}"
        )
        atom_id += 1

    cif_path.parent.mkdir(parents=True, exist_ok=True)
    cif_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cif_path


def test_direction4_orthogonal_3d_consensus_symmetry_and_drift_detection(tmp_path: Path) -> None:
    """Verify Boltz-2 mmCIF Kabsch alignment, phenyl symmetry flip invariance, and pocket drift detection."""
    rec = prepare_receptor(
        (FIXTURES_DIR / "1HSG.pdb").read_bytes(), "1HSG.pdb", tmp_path / "rec_prep"
    )
    rec_pdb = Path(rec.pdbqt_path).parent / "receptor_protein.pdb"
    ref_ca, _ = parse_receptor_ca(rec_pdb)
    center = rec.cocrystal_ligands[0].center

    # Build phenol inside pocket (6-membered aromatic ring with symmetric ortho/meta carbons!)
    mol = Chem.AddHs(Chem.MolFromSmiles("Oc1ccccc1"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    heavy = Chem.RemoveHs(mol)
    conf = heavy.GetConformer()
    pts = np.array(conf.GetPositions(), dtype=float)
    shift = np.array(center, dtype=float) - pts.mean(axis=0)
    for i in range(heavy.GetNumAtoms()):
        conf.SetAtomPosition(i, tuple((pts[i] + shift).tolist()))

    vina_sdf = tmp_path / "pose_phenol.sdf"
    vina_sdf.write_text(Chem.MolToMolBlock(heavy), encoding="utf-8")

    # 1. Exact same binding mode in rotated Boltz-2 CIF frame + symmetric phenyl ring atom permutation
    # Phenol heavy atoms: 0=O, 1=C(ipso), 2=C(ortho1), 3=C(meta1), 4=C(para), 5=C(meta2), 6=C(ortho2)
    flipped_order = [0, 1, 6, 5, 4, 3, 2]
    boltz_hit_dir = tmp_path / "boltz_preds" / "pred_phenol"
    cif_hit = _write_boltz_mock_cif(
        boltz_hit_dir / "phenol_model_0.cif",
        ref_ca,
        heavy,
        permute_order=flipped_order,
    )
    (boltz_hit_dir / "affinity_phenol.json").write_text(
        json.dumps({"affinity_pred_value": -1.85, "affinity_probability_binary": 0.94}),
        encoding="utf-8",
    )
    (boltz_hit_dir / "confidence_phenol.json").write_text(
        json.dumps({"ligand_iptm": 0.88, "complex_plddt": 89.4}),
        encoding="utf-8",
    )

    res_hit = evaluate_single_orthogonal_3d(
        ligand_id="phenol",
        ligand_name="Phenol",
        vina_pose_sdf=vina_sdf,
        receptor_path=rec_pdb,
        ai_structure_path=cif_hit,
        ai_meta={"log_ic50": -1.85, "binder_prob": 0.94, "ligand_iptm": 0.88, "complex_plddt": 89.4},
        out_aligned_sdf=tmp_path / "aligned_hit.sdf",
        vina_affinity=-6.4,
    )
    assert res_hit["consensus_status"] == "HIGH_CONSENSUS"
    assert res_hit["atom_mapping_mode"] == "graph_automorphism"
    assert res_hit["consensus_inplace_rmsd_a"] is not None and res_hit["consensus_inplace_rmsd_a"] < 0.05
    assert res_hit["centroid_shift_a"] is not None and res_hit["centroid_shift_a"] < 0.05
    assert (tmp_path / "aligned_hit.sdf").is_file()

    # 2. Divergent binding mode (same internal conformation shifted 6.5 Å away in the pocket)
    cif_drift = _write_boltz_mock_cif(
        tmp_path / "boltz_drift" / "phenol_model_0.cif",
        ref_ca,
        heavy,
        pocket_drift=(6.5, 0.0, 0.0),
    )
    res_drift = evaluate_single_orthogonal_3d(
        ligand_id="phenol",
        ligand_name="Phenol",
        vina_pose_sdf=vina_sdf,
        receptor_path=rec_pdb,
        ai_structure_path=cif_drift,
    )
    assert res_drift["consensus_status"] == "DIVERGENT_BINDING_MODE"
    assert res_drift["consensus_inplace_rmsd_a"] is not None and res_drift["consensus_inplace_rmsd_a"] > 6.0
    # Auxiliary superposed RMSD remains ~0, demonstrating why in-place RMSD is the true pocket verdict
    assert res_drift["consensus_superposed_rmsd_a"] is not None and res_drift["consensus_superposed_rmsd_a"] < 0.05


def test_direction4_pocket_relaxation_relieves_steric_clash_and_cli_refine(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify pocket-restrained short relaxation relieves a real heavy-atom clash and records degradation."""
    LEDGER.clear()
    rec = prepare_receptor(
        (FIXTURES_DIR / "1HSG.pdb").read_bytes(), "1HSG.pdb", tmp_path / "rec_prep"
    )
    rec_pdb = Path(rec.pdbqt_path).parent / "receptor_protein.pdb"

    # Find first receptor heavy-atom coordinate (e.g. PRO/ASP pocket atom) and place ligand 1.45 Å from it
    first_rec_xyz: np.ndarray | None = None
    for ln in rec_pdb.read_text(encoding="utf-8").splitlines():
        if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
            first_rec_xyz = np.array(
                [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float
            )
            break
    assert first_rec_xyz is not None

    mol = Chem.AddHs(Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    AllChem.MMFFOptimizeMolecule(mol)
    heavy = Chem.RemoveHs(mol)
    conf = heavy.GetConformer()
    pts = np.array(conf.GetPositions(), dtype=float)
    # Place atom 0 at 1.45 Å from first_rec_xyz -> guaranteed severe steric clash!
    target_a0 = first_rec_xyz + np.array([1.45, 0.0, 0.0], dtype=float)
    delta = target_a0 - pts[0]
    for i in range(heavy.GetNumAtoms()):
        conf.SetAtomPosition(i, tuple((pts[i] + delta).tolist()))

    clashed_sdf = tmp_path / "pose_ibuprofen.sdf"
    clashed_sdf.write_text(Chem.MolToMolBlock(heavy), encoding="utf-8")
    relaxed_sdf = tmp_path / "pose_ibuprofen_relaxed.sdf"

    rel = relax_pose_in_pocket(
        ligand_id="ibuprofen",
        ligand_name="Ibuprofen",
        pose_sdf_path=clashed_sdf,
        receptor_path=rec_pdb,
        receptor_pdbqt=Path(rec.pdbqt_path),
        out_pose_sdf=relaxed_sdf,
        backend="auto",
        max_steps=150,
        restraint_k=1.5,
    )
    assert rel["clash_count_before"] >= 1
    assert rel["clash_count_after"] < rel["clash_count_before"]
    assert rel["min_contact_after_a"] > rel["min_contact_before_a"]
    assert rel["posecheck_ok_after"] is True
    assert relaxed_sdf.is_file()

    # Fail-closed check when openmm is explicitly requested without openmm installed
    if rel["backend_method"] == "rdkit_mmff94s_pocket":
        assert any(d["category"] == "RELAX_BACKEND_FALLBACK" for d in LEDGER.as_rows())
        with pytest.raises(RuntimeError):
            relax_pose_in_pocket(
                ligand_id="ibuprofen",
                ligand_name="Ibuprofen",
                pose_sdf_path=clashed_sdf,
                receptor_path=rec_pdb,
                out_pose_sdf=tmp_path / "never.sdf",
                backend="openmm",
            )

    # CLI `dockstudio refine <pose.sdf> --receptor <pdb> --json`
    rc = cli_main(
        [
            "refine",
            str(clashed_sdf),
            "--receptor",
            str(rec_pdb),
            "--out",
            str(tmp_path / "cli_refine_out"),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert (tmp_path / "cli_refine_out" / "pocket_relaxation.csv").is_file()


class _ScaffoldSAROracleEngine(BaseEngine):
    """Oracle docking engine assigning -10.8 kcal/mol to biphenyls and -5.2 kcal/mol to decoys."""

    manifest = EngineManifest(
        name="sar_oracle",
        version="1.0.0",
        scoring_functions=["vina"],
        supports_batch_ligands=False,
    )

    def __init__(self) -> None:
        super().__init__()
        self._biphenyl_query = Chem.MolFromSmarts("c1ccccc1-c2ccccc2")

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def dock(
        self,
        receptor_pdbqt: Path,
        ligand_pdbqt: Path,
        box: Box,
        params: DockParams,
        work_dir: Path,
        flex_pdbqt: Path | None = None,
    ) -> DockResult:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        text = Path(ligand_pdbqt).read_text(encoding="utf-8", errors="replace")

        # Count aromatic carbons (' A') as fast structure signal + check parent folder
        n_arom = sum(
            1
            for ln in text.splitlines()
            if ln.startswith(("ATOM  ", "HETATM")) and ln.rstrip().endswith(" A")
        )
        aff = round(-10.6 - 0.05 * n_arom, 3) if n_arom >= 12 else round(-5.0 - 0.05 * n_arom, 3)

        shifted: list[str] = []
        for ln in text.splitlines():
            if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
                x = float(ln[30:38]) + box.center[0]
                y = float(ln[38:46]) + box.center[1]
                z = float(ln[46:54]) + box.center[2]
                shifted.append(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}")
            else:
                shifted.append(ln)
        out_pdbqt = (
            f"MODEL 1\nREMARK VINA RESULT:   {aff:.3f}      0.000      0.000\n"
            + "\n".join(shifted).rstrip()
            + "\nENDMDL\n"
        )
        (work_dir / "out.pdbqt").write_text(out_pdbqt, encoding="utf-8")
        return DockResult(
            engine=self.manifest.name,
            engine_version=self.manifest.version,
            params=params,
            box=box,
            poses=[Pose(index=1, affinity=aff, rmsd_lb=0.0, rmsd_ub=0.0)],
            log="ok",
            run_dir=str(work_dir),
        )


def test_direction3_active_learning_enriches_active_scaffolds_with_compute_savings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify Morgan-Ridge UCB Active Learning enriches biphenyl actives while saving >50% docking calls."""
    settings = Settings(data_dir=tmp_path / "data")
    registry = PrepareRegistry(settings)
    rec = prepare_receptor(
        (FIXTURES_DIR / "1HSG.pdb").read_bytes(), "1HSG.pdb", tmp_path / "rec_prep"
    )
    center = rec.cocrystal_ligands[0].center

    # 6 strong biphenyl actives (>=12 aromatic carbons) + 18 aliphatic/single-ring decoys = 24 molecules
    actives = [
        "c1ccc(-c2ccccc2)cc1 Biphenyl_1",
        "Cc1ccc(-c2ccccc2)cc1 Biphenyl_2",
        "COc1ccc(-c2ccccc2)cc1 Biphenyl_3",
        "Fc1ccc(-c2ccccc2)cc1 Biphenyl_4",
        "Oc1ccc(-c2ccccc2)cc1 Biphenyl_5",
        "CCc1ccc(-c2ccc(C)cc2)cc1 Biphenyl_6",
    ]
    decoys = [
        f"{'C' * k}O Alkanol_{k}" for k in range(3, 15)
    ] + [
        "CC(=O)NCC Acetamide_1",
        "CCC(=O)O PropionicAcid",
        "CCCC(=O)O ButyricAcid",
        "CCN(CC)CC Triethylamine",
        "C1CCCCC1O Cyclohexanol",
        "CC(C)CCO IsoamylAlcohol",
    ]
    smi_content = ("\n".join(actives + decoys) + "\n").encode("utf-8")
    lib = prepare_library(smi_content, "sar_pool.smi", registry, tcm_mode=False, prep_workers=1)
    lig_map = {lid: registry.ligands[lid] for lid in lib.ligand_ids}
    assert len(lig_map) == 24

    al_out = tmp_path / "al_out"
    manifest = run_active_learning_screen(
        receptor_pdbqt=Path(rec.pdbqt_path),
        protein_pdb=Path(rec.pdbqt_path).parent / "receptor_protein.pdb",
        receptor_id=rec.id,
        prepared_library=lib,
        ligands_by_id=lig_map,
        box=Box(center=center, size=(22.0, 22.0, 22.0)),
        out_dir=al_out,
        engine=_ScaffoldSAROracleEngine(),
        init_batch_size=5,
        batch_per_round=3,
        max_rounds=2,
        acquisition="ucb",
        kappa=1.2,
        seed=42,
        tcm_mode=False,
        posecheck_gate="warn",
        plateau_patience=0,
    )

    # Budget savings: only 5 + 3 + 3 = 11 of 24 molecules docked (54.17% compute saved!)
    assert manifest["budget"]["n_docking_pool"] == 24
    assert manifest["budget"]["n_actually_docked"] == 11
    assert manifest["budget"]["compute_saved_percent"] > 50.0
    assert manifest["budget"]["funnel_is_conserved"] is True

    # Enrichment check: at least 4 of the 6 biphenyl actives discovered within just 11 docks!
    found_biphenyls = [
        c for c in manifest["top_candidates_preview"] if str(c["ligand_name"]).startswith("Biphenyl_")
    ]
    assert len(found_biphenyls) >= 4, f"Expected >=4 biphenyl actives enriched, got {found_biphenyls}"

    # Surrogate table covers all 24 molecules with string IDs and UTF-8 BOM
    preds_csv = al_out / "al_surrogate_predictions.csv"
    assert preds_csv.read_bytes().startswith(b"\xef\xbb\xbf")
    with preds_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        pred_rows = list(csv.DictReader(fh))
    assert len(pred_rows) == 24

    # Delivered package passes `dockstudio verify --json` (T3, T5, T6 PASS!)
    rc_v = cli_main(["verify", str(al_out), "--json"])
    ver_data = json.loads(capsys.readouterr().out)
    assert rc_v == 0, f"Active learning output failed verify: {ver_data}"


def test_direction3_mcp_jsonrpc_stdio_both_framings_and_tool_execution(tmp_path: Path) -> None:
    """Verify MCP JSON-RPC 2.0 server over both newline-delimited and Content-Length framings."""
    # 1. Newline-delimited JSON-RPC 2.0 (MCP 2024-11-05 / 2025-03-26 standard stdio)
    requests: list[dict[str, Any]] = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "pytest"}},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "resources/list"},
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": {"uri": "dockstudio://schema/data-dictionary"},
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "dockstudio_engines", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "dockstudio_detect_pockets",
                "arguments": {"receptor_path": str(FIXTURES_DIR / "1HSG.pdb"), "top_n": 2},
            },
        },
    ]
    in_bytes = "".join(json.dumps(r) + "\n" for r in requests).encode("utf-8")
    in_buf = io.BytesIO(in_bytes)
    out_buf = io.BytesIO()

    rc = serve_mcp_stdio(in_buf, out_buf)
    assert rc == 0

    lines = [ln for ln in out_buf.getvalue().decode("utf-8").splitlines() if ln.strip()]
    # 8 messages sent, 1 notification (`notifications/initialized`) -> exactly 7 JSON-RPC responses!
    assert len(lines) == 7
    res_by_id = {json.loads(ln)["id"]: json.loads(ln) for ln in lines}

    assert res_by_id[1]["result"]["protocolVersion"] == "2024-11-05"
    assert res_by_id[1]["result"]["serverInfo"]["name"] == "dockstudio-mcp"
    assert res_by_id[2]["result"] == {}
    assert len(res_by_id[3]["result"]["tools"]) == len(MCP_TOOLS) == 16
    assert len(res_by_id[4]["result"]["resources"]) >= 1
    dict_text = res_by_id[5]["result"]["contents"][0]["text"]
    assert "Crystal_Inplace_RMSD_A" in dict_text
    assert res_by_id[6]["result"]["isError"] is False
    assert "engines" in res_by_id[6]["result"]["structuredContent"]
    assert res_by_id[7]["result"]["isError"] is False
    assert res_by_id[7]["result"]["structuredContent"]["n_pockets"] >= 1

    # 2. Content-Length framed JSON-RPC 2.0
    cl_req = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}).encode("utf-8")
    cl_in = io.BytesIO(f"Content-Length: {len(cl_req)}\r\n\r\n".encode("ascii") + cl_req)
    cl_out = io.BytesIO()
    assert serve_mcp_stdio(cl_in, cl_out) == 0
    raw_reply = cl_out.getvalue()
    assert raw_reply.startswith(b"Content-Length: ")
    body_bytes = raw_reply.split(b"\r\n\r\n", 1)[1]
    assert json.loads(body_bytes.decode("utf-8"))["id"] == 99

"""Receptor and Ligand Preparation commands for DockStudio CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from rich.text import Text

from ...config import get_settings
from ...models import Box
from ...prep.ligand import prepare_ligand_from_file, prepare_ligand_from_smiles
from ...prep.receptor import (
    BAD_RES_BOX_SHELL_A,
    DEFAULT_WATER_MAX_BFACTOR,
    DEFAULT_WATER_MIN_HBONDS,
    prepare_receptor,
)
from ..ui import console, make_pane, prompt_path, select_one


def add_receptor_prep_args(parser: argparse.ArgumentParser) -> None:
    """Register the P0a-1 receptor-preparation gate flags on an argparse subparser.

    Wire-up point for ``dockstudio prep receptor`` (the parser lives in
    ``dockstudio.cli._build_parser``); every flag mirrors a ``prepare_receptor`` keyword
    so the CLI and the API enforce the same contract (plan v2 §三).
    """
    g = parser.add_argument_group("receptor correctness gates (P0a-1)")
    g.add_argument(
        # NB: "--strict-receptor/--no-strict-receptor" is *click* syntax; argparse would
        # register it as one literal option name and then reject --no-strict-receptor.
        # BooleanOptionalAction is what actually generates both spellings.
        "--strict-receptor",
        action=argparse.BooleanOptionalAction,
        dest="strict_receptor",
        default=True,
        help="block (default) when receptor.pdbqt has 0 polar hydrogens (HD) and when Meeko "
        "fails (no OpenBabel fallback); --no-strict-receptor downgrades both to warnings",
    )
    g.add_argument(
        "--his-states",
        default=None,
        metavar="SPEC",
        help='explicit residue templates forwarded to meeko -n, e.g. "A:94,218,364=HIE" '
        "(omitted: meeko default + warning, no guessing here)",
    )
    g.add_argument(
        "--box-center",
        default=None,
        metavar="X,Y,Z",
        help="docking box centre (A); enables the box-aware incomplete-side-chain grading "
        f"({BAD_RES_BOX_SHELL_A:g} A shell rule)",
    )
    g.add_argument(
        "--box-size",
        default=None,
        metavar="X,Y,Z",
        help="docking box size (A); required together with --box-center",
    )
    g.add_argument(
        "--allow-bad-res",
        action="store_true",
        help="downgrade 'incomplete side chain inside the box' from PreparationError to warning "
        "and let meeko -x delete those residues",
    )
    g.add_argument(
        "--chain",
        default=None,
        metavar="ID",
        help="keep only this protein chain (and the co-crystal ligands on it) before cleaning; "
        "an unknown chain is a hard error listing the available chains",
    )
    g.add_argument(
        "--keep-metals",
        choices=("none", "auto", "all"),
        default="none",
        help="metal cofactor policy (writes receptor_cofactors.json and critical warnings)",
    )
    g.add_argument(
        "--keep-waters",
        default="none",
        metavar="POLICY",
        help="conserved crystallographic water policy: none|pocket|all or explicit "
        'CHAIN:RESNUM list (e.g. "A:324,A:332"); appended as neutral TIP3P OA+2xHD '
        "after the protein HD gate",
    )
    g.add_argument(
        "--water-max-bfactor",
        type=float,
        default=DEFAULT_WATER_MAX_BFACTOR,
        help=f"maximum water B-factor for --keep-waters pocket/all (default {DEFAULT_WATER_MAX_BFACTOR:g})",
    )
    g.add_argument(
        "--water-min-hbonds",
        type=int,
        default=DEFAULT_WATER_MIN_HBONDS,
        help=f"minimum polar heavy-atom contacts (<=3.5 A) for --keep-waters pocket (default {DEFAULT_WATER_MIN_HBONDS})",
    )


def _parse_box(center: str | None, size: str | None) -> Box | None:
    if center is None and size is None:
        return None
    if center is None or size is None:
        raise ValueError("--box-center and --box-size must be given together")
    try:
        c = tuple(float(v) for v in center.split(","))
        s = tuple(float(v) for v in size.split(","))
    except ValueError as exc:
        raise ValueError("--box-center/--box-size must be 'X,Y,Z' numbers") from exc
    if len(c) != 3 or len(s) != 3:
        raise ValueError("--box-center/--box-size must have exactly 3 components")
    return Box(center=c, size=s)  # type: ignore[arg-type]


def receptor_kwargs_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Map parsed CLI flags onto ``prepare_receptor`` keyword arguments."""
    return {
        "box": _parse_box(getattr(args, "box_center", None), getattr(args, "box_size", None)),
        "his_states": getattr(args, "his_states", None),
        "allow_bad_res": bool(getattr(args, "allow_bad_res", False)),
        "strict_receptor": bool(getattr(args, "strict_receptor", True)),
        "chain": getattr(args, "chain", None),
        "keep_metals": getattr(args, "keep_metals", "none"),
        "keep_waters": getattr(args, "keep_waters", "none"),
        "water_max_bfactor": float(getattr(args, "water_max_bfactor", DEFAULT_WATER_MAX_BFACTOR)),
        "water_min_hbonds": int(getattr(args, "water_min_hbonds", DEFAULT_WATER_MIN_HBONDS)),
    }


def run_prep_receptor(
    pdb_path: Path,
    out_dir: Path | None = None,
    *,
    quiet: bool = False,
    **kwargs: Any,
) -> Any:
    """Non-interactive receptor preparation with the P0a-1 gates.

    Keyword arguments are forwarded verbatim to ``prepare_receptor`` (``box``,
    ``his_states``, ``allow_bad_res``, ``strict_receptor``).  Raises
    ``PreparationError`` on a gate hit so the caller can exit non-zero instead of
    silently continuing with a bad receptor.
    """
    settings = get_settings()
    out_dir = out_dir or (settings.prepared_dir / "receptors")
    out_dir.mkdir(parents=True, exist_ok=True)
    if quiet:
        receptor = prepare_receptor(pdb_path.read_bytes(), pdb_path.name, out_dir, **kwargs)
        return receptor
    with console.status(
        f"[bold #93A5FF]正在准备受体: {pdb_path.name} (加氢、去杂原子)...[/bold #93A5FF]"
    ):
        receptor = prepare_receptor(pdb_path.read_bytes(), pdb_path.name, out_dir, **kwargs)

    content = Text()
    content.append(f"✓ 受体文件: {pdb_path.name}\n", style="bold #4EBA65")
    content.append(f"• 生成 PDBQT: {Path(receptor.pdbqt_path).name}\n", style="#FFFFFF")
    content.append(
        f"• 包含多肽链: {', '.join(receptor.chains) if receptor.chains else '单链'}\n",
        style="#999999",
    )
    if getattr(receptor, "chain_selected", None):
        content.append(f"• 已限定链 (--chain): {receptor.chain_selected}\n", style="#B1B9F9")
    if receptor.n_polar_h is not None:
        content.append(f"• 极性氢 (HD): {receptor.n_polar_h}\n", style="#B1B9F9")
    if receptor.his_states:
        content.append(f"• 组氨酸态 (-n): {receptor.his_states}\n", style="#B1B9F9")
    if receptor.altloc_resolved:
        content.append(f"• altloc 消歧: {', '.join(receptor.altloc_resolved)}\n", style="#B1B9F9")
    if getattr(receptor, "kept_waters", None):
        content.append(
            f"• 保留结构水 (--keep-waters): {len(receptor.kept_waters)} 个\n",
            style="#B1B9F9",
        )

    if receptor.cocrystal_ligands:
        content.append(
            f"\n检测到 {len(receptor.cocrystal_ligands)} 个共晶小分子配体:\n", style="bold #D77757"
        )
        for idx, c in enumerate(receptor.cocrystal_ligands):
            cx, cy, cz = c.center
            content.append(
                f"  [{idx + 1}] {c.resname}:{c.chain} (原子数: {c.n_atoms}, 质心: {cx:.2f}, {cy:.2f}, {cz:.2f})\n",
                style="#B1B9F9",
            )
    else:
        content.append("\n• 未检测到共晶配体 (后续需使用腔体预测或手动定盒)\n", style="#999999")

    if receptor.warnings:
        content.append("\n注意事项 / 警告:\n", style="bold #FFC107")
        for w in receptor.warnings:
            content.append(f"  ▲ {w}\n", style="#FFC107")

    console.print(make_pane("受体准备完成 (Receptor Prepared)", content))
    return receptor


def run_prep_receptor_interactive(
    pdb_path: Path | None = None,
    *,
    strict_receptor: bool = True,
    his_states: str | None = None,
    box: Box | None = None,
    allow_bad_res: bool = False,
    chain: str | None = None,
    keep_metals: str = "none",
    keep_waters: str = "none",
    water_max_bfactor: float = DEFAULT_WATER_MAX_BFACTOR,
    water_min_hbonds: int = DEFAULT_WATER_MIN_HBONDS,
) -> tuple[Path, Any]:
    """Interactive receptor preparation wizard.

    Gate flags (``strict_receptor`` default True) follow plan v2 §三; a HD=0 receptor
    raises ``PreparationError`` instead of being returned silently, and in strict mode a
    Meeko failure is not absorbed by the OpenBabel fallback.
    """
    if not pdb_path:
        pdb_path = prompt_path("请指定受体 PDB/mmCIF 文件路径")

    settings = get_settings()
    out_dir = settings.prepared_dir / "receptors"
    out_dir.mkdir(parents=True, exist_ok=True)

    receptor = run_prep_receptor(
        pdb_path,
        out_dir,
        box=box,
        his_states=his_states,
        allow_bad_res=allow_bad_res,
        strict_receptor=strict_receptor,
        chain=chain,
        keep_metals=keep_metals,
        keep_waters=keep_waters,
        water_max_bfactor=water_max_bfactor,
        water_min_hbonds=water_min_hbonds,
    )
    return pdb_path, receptor


def run_prep_ligand_interactive() -> tuple[str, Any]:
    """Interactive ligand preparation wizard."""
    mode = select_one(
        "选择配体输入方式:",
        [
            ("输入 SMILES 字符串", "粘贴或输入单个分子的标准 SMILES"),
            ("指定配体文件路径 (SDF / MOL2)", "从本地已有 2D/3D 配体文件准备"),
        ],
    )

    settings = get_settings()
    out_dir = settings.prepared_dir / "ligands"
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == 0:
        from prompt_toolkit import prompt
        from prompt_toolkit.formatted_text import HTML

        smiles = prompt(HTML("<ansicyan>请输入配体 SMILES:</ansicyan> ")).strip()
        name = (
            prompt(
                HTML("<ansibrightblack>配体名称 (可选，回车默认 ligand):</ansibrightblack> ")
            ).strip()
            or "ligand"
        )

        with console.status(
            f"[bold #93A5FF]正在由 SMILES 构建 3D 构象并质子化 (pH 7.4): {name}...[/bold #93A5FF]"
        ):
            ligand = prepare_ligand_from_smiles(smiles, name, out_dir)
    else:
        lig_path = prompt_path("请指定配体文件路径 (SDF / MOL2)")
        with console.status(
            f"[bold #93A5FF]正在解析配体文件并加氢转 PDBQT: {lig_path.name}...[/bold #93A5FF]"
        ):
            ligand = prepare_ligand_from_file(lig_path, out_dir)

    content = Text()
    content.append(f"✓ 配体准备成功: {ligand.name or 'ligand'}\n", style="bold #4EBA65")
    content.append(f"• 生成 PDBQT: {Path(ligand.pdbqt_path).name}\n", style="#FFFFFF")
    if ligand.n_rotatable_bonds is not None:
        content.append(f"• 可旋转键数目: {ligand.n_rotatable_bonds}\n", style="#B1B9F9")
    if ligand.smiles:
        content.append(f"• SMILES: {ligand.smiles[:60]}...\n", style="#999999")

    console.print(make_pane("配体准备完成 (Ligand Prepared)", content))
    return ligand.name or "ligand", ligand


def run_prep_ligand_headless(
    *,
    input_path: Path | None = None,
    smiles: str | None = None,
    name: str | None = None,
    out_dir: Path | None = None,
    quiet: bool = False,
) -> Any:
    """Non-interactive ligand preparation from a structure file or SMILES string."""
    settings = get_settings()
    target_out = out_dir or (settings.prepared_dir / "ligands")
    target_out.mkdir(parents=True, exist_ok=True)
    has_file = input_path is not None
    has_smiles = bool(smiles and smiles.strip())
    if has_file == has_smiles:
        raise ValueError("prep ligand 非交互模式需且仅需提供 --input 文件或 --smiles 字符串之一")
    if has_file:
        assert input_path is not None
        if not input_path.is_file():
            raise FileNotFoundError(f"配体输入文件不存在: {input_path}")
        ligand = prepare_ligand_from_file(input_path, target_out)
    else:
        ligand = prepare_ligand_from_smiles((smiles or "").strip(), name or "ligand", target_out)
    if not quiet:
        content = Text()
        content.append(f"✓ 配体准备成功: {ligand.name or ligand.id}\n", style="bold #4EBA65")
        content.append(f"• 生成 PDBQT: {ligand.pdbqt_path}\n", style="#FFFFFF")
        console.print(make_pane("配体准备完成 (Ligand Prepared)", content))
    return ligand

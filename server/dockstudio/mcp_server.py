"""Native Model Context Protocol (MCP) JSON-RPC 2.0 Server for DockStudio (`dockstudio mcp`).

Zero third-party MCP SDK dependency: implements standard MCP `2024-11-05` / `2025-03-26`
JSON-RPC 2.0 over `stdio` (supporting both newline-delimited JSON-RPC messages and
LSP-style `Content-Length` framed messages automatically) so Claude Code, Cursor,
Antigravity, and custom scientific AI Agents can orchestrate DockStudio natively without
fragile shell-string escaping.

Guaranteed `stdio` wire hygiene:
- The real protocol output stream is captured before serving, and `sys.stdout` is
  redirected to `sys.stderr` during tool execution so RDKit/Meeko/Rich output can
  never corrupt JSON-RPC framing.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

from . import __version__
from .accel import accel_status
from .analysis.delivery import DATA_DICTIONARY
from .analysis.diagnostics import diagnose_screening_run
from .analysis.estimator import estimate_screening_plan
from .analysis.interactions import compare_pose_to_reference_interactions
from .analysis.orthogonal_refine import refine_screening_run
from .analysis.pockets import (
    detect_pockets,
    evaluate_docking_tier,
    transfer_site_from_reference,
)
from .analysis.telemetry import SCREENING_DATA_DICTIONARY
from .cli.commands.doctor import collect_doctor_checks
from .cli.commands.inspect_run import inspect_screening_run
from .core.agent_registry import (
    AgentRegistry,
    PathSandboxError,
    validate_mcp_path,
    validate_tool_arguments,
)

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

_RAW_MCP_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "dockstudio_engines",
        "description": "Probe CPU/GPU hardware and molecular docking engine availability (vina, smina, unidock, gnina, boltz).",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_detect_pockets",
        "description": "Run geometric binding-pocket cavity detection on a receptor PDB/PDBQT and return ranked box centers & sizes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receptor_path": {
                    "type": "string",
                    "description": "Path to receptor PDB or PDBQT file.",
                },
                "top_n": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
            },
            "required": ["receptor_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_prep_receptor",
        "description": "Clean, protonate, validate polar hydrogens (HD gate), and extract co-crystal ligands from a receptor PDB/mmCIF.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Receptor PDB or mmCIF file path."},
                "out_dir": {"type": "string", "description": "Optional output directory."},
                "chain": {
                    "type": "string",
                    "description": "Optional single chain ID to retain (e.g. 'A').",
                },
                "his_states": {
                    "type": "string",
                    "description": "Optional explicit HIS protonation spec (e.g. 'A:94=HIE').",
                },
                "keep_metals": {
                    "type": "string",
                    "enum": ["none", "auto", "all"],
                    "default": "auto",
                },
                "keep_waters": {
                    "type": "string",
                    "default": "none",
                    "description": "Conserved water policy: 'none', 'pocket', 'all', or comma-separated 'A:324,A:332'.",
                },
                "water_max_bfactor": {"type": "number", "default": 40.0},
            },
            "required": ["input_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_prep_ligand",
        "description": "Prepare a 3D ligand PDBQT from SMILES or SDF/MOL2 with physiological pH protonation and ETKDGv3/MMFF94s conformer search.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "smiles": {
                    "type": "string",
                    "description": "Ligand SMILES string (provide smiles or input_path).",
                },
                "input_path": {"type": "string", "description": "Ligand SDF/MOL2 file path."},
                "name": {"type": "string", "description": "Ligand identifier/name."},
                "out_dir": {"type": "string", "description": "Optional output directory."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_dock",
        "description": "Execute single-ligand docking or co-crystal D9 self-redocking probe (`autobox_cocrystal=true`), optionally writing a self-contained `delivery.zip`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receptor_path": {
                    "type": "string",
                    "description": "Path to receptor PDB or PDBQT.",
                },
                "ligand_path": {
                    "type": "string",
                    "description": "Optional ligand SDF/MOL2/PDBQT path.",
                },
                "smiles": {"type": "string", "description": "Optional ligand SMILES string."},
                "name": {"type": "string", "description": "Optional ligand display name."},
                "box_center": {"type": "string", "description": "Search box center 'x,y,z' in Å."},
                "box_size": {
                    "type": "string",
                    "default": "22.5,22.5,22.5",
                    "description": "Search box size 'sx,sy,sz' in Å.",
                },
                "autobox_cocrystal": {
                    "type": "boolean",
                    "default": False,
                    "description": "Auto-center on co-crystal ligand (and redock co-crystal if no ligand supplied).",
                },
                "autobox_pocket": {
                    "type": "boolean",
                    "default": False,
                    "description": "Auto-center on top geometric cavity.",
                },
                "engine": {"type": "string", "default": "vina"},
                "exhaustiveness": {"type": "integer", "default": 8, "minimum": 1, "maximum": 64},
                "num_modes": {"type": "integer", "default": 9, "minimum": 1, "maximum": 20},
                "seed": {
                    "type": "integer",
                    "description": "Explicit random seed for deterministic reproduction.",
                },
                "cpu": {"type": "integer", "minimum": 1},
                "out_dir": {"type": "string", "description": "Output directory."},
                "bundle": {
                    "type": "boolean",
                    "default": False,
                    "description": "Also assemble offline 3D + raw `delivery.zip`.",
                },
            },
            "required": ["receptor_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_screen",
        "description": "Run 3-tier HTVS virtual screening with TCM dual-track support, streaming gzip scratch compaction, and optional fail-fast anomaly guard.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receptor_path": {"type": "string"},
                "library_path": {"type": "string"},
                "out_dir": {"type": "string"},
                "box_center": {"type": "string", "description": "'x,y,z' in Å."},
                "box_size": {"type": "string", "default": "22.5,22.5,22.5"},
                "engine": {"type": "string", "default": "auto"},
                "tcm_mode": {"type": "boolean", "default": True},
                "tier1_ratio": {"type": "number", "default": 0.15},
                "tier2_ratio": {"type": "number", "default": 0.02},
                "seeds": {
                    "type": "string",
                    "default": "",
                    "description": "Comma-separated Tier-2 seeds, e.g. '42,1024,2026'.",
                },
                "strain_solvent": {
                    "type": "string",
                    "enum": ["obc2", "soft", "none"],
                    "default": "obc2",
                },
                "macrocycle_mode": {
                    "type": "string",
                    "enum": ["auto-split", "rigid", "flexible"],
                    "default": "auto-split",
                },
                "scratch_policy": {
                    "type": "string",
                    "enum": ["compact", "keep", "purge"],
                    "default": "compact",
                },
                "fail_fast_on_anomaly": {"type": "boolean", "default": True},
                "enable_plip_tier3": {"type": "boolean", "default": True},
                "enable_gnina_rescore": {"type": "boolean", "default": True},
                "cpu": {"type": "integer", "minimum": 1},
                "cpu_per_job": {"type": "integer", "default": 2, "minimum": 1},
                "prep_workers": {"type": "integer", "default": 1, "minimum": 1},
                "resume": {"type": "boolean"},
                "apply_remediation_from": {
                    "type": "string",
                    "description": "Optional prior run_dir whose diagnostics cli_overrides should be applied via safe allowlist.",
                },
            },
            "required": ["receptor_path", "library_path", "out_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_al_screen",
        "description": "Run Surrogate-Guided Active Learning virtual screening (MaxMin Tanimoto diversity seed + 16-member Morgan-Ridge UCB/EI surrogate) to enrich top hits while saving 60-95% docking compute.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receptor_path": {"type": "string"},
                "library_path": {"type": "string"},
                "out_dir": {"type": "string"},
                "box_center": {"type": "string", "description": "'x,y,z' in Å."},
                "box_size": {"type": "string", "default": "22.5,22.5,22.5"},
                "engine": {"type": "string", "default": "vina"},
                "init_batch_size": {"type": "integer", "default": 20, "minimum": 1},
                "batch_per_round": {"type": "integer", "default": 20, "minimum": 1},
                "max_rounds": {"type": "integer", "default": 3, "minimum": 0},
                "acquisition": {
                    "type": "string",
                    "enum": ["ucb", "ei", "greedy"],
                    "default": "ucb",
                },
                "target": {
                    "type": "string",
                    "enum": ["affinity", "sile", "penalized"],
                    "default": "affinity",
                },
                "surrogate_model": {
                    "type": "string",
                    "enum": ["auto", "tanimoto_gp", "ridge"],
                    "default": "auto",
                },
                "kappa": {"type": "number", "default": 1.5},
                "seed": {
                    "type": "integer",
                    "description": "Explicit random seed for deterministic reproduction (default: OS CSPRNG).",
                },
                "tcm_mode": {"type": "boolean", "default": True},
                "cpu": {"type": "integer", "default": 4, "minimum": 1},
                "cpu_per_job": {"type": "integer", "default": 2, "minimum": 1},
                "prep_workers": {"type": "integer", "default": 1, "minimum": 1},
                "posecheck_gate": {"type": "string", "enum": ["error", "warn"], "default": "error"},
                "plateau_patience": {"type": "integer", "default": 2, "minimum": 0},
                "resume": {"type": "boolean", "default": False},
            },
            "required": ["receptor_path", "library_path", "out_dir", "box_center"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_screen_start",
        "description": "Launch a long-running 3-tier HTVS screening job asynchronously in its own process group and return a task handle immediately (avoids MCP client timeouts).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receptor_path": {"type": "string"},
                "library_path": {"type": "string"},
                "out_dir": {"type": "string"},
                "box_center": {"type": "string", "description": "'x,y,z' in Å."},
                "box_size": {"type": "string", "default": "22.5,22.5,22.5"},
                "engine": {"type": "string", "default": "auto"},
                "tcm_mode": {"type": "boolean", "default": True},
                "tier1_ratio": {"type": "number", "default": 0.15},
                "tier2_ratio": {"type": "number", "default": 0.02},
                "seeds": {"type": "string", "default": ""},
                "strain_solvent": {
                    "type": "string",
                    "enum": ["obc2", "soft", "none"],
                    "default": "obc2",
                },
                "macrocycle_mode": {
                    "type": "string",
                    "enum": ["auto-split", "rigid", "flexible"],
                    "default": "auto-split",
                },
                "scratch_policy": {
                    "type": "string",
                    "enum": ["compact", "keep", "purge"],
                    "default": "compact",
                },
                "fail_fast_on_anomaly": {"type": "boolean", "default": True},
                "enable_plip_tier3": {"type": "boolean", "default": True},
                "enable_gnina_rescore": {"type": "boolean", "default": True},
                "cpu": {"type": "integer", "minimum": 1},
                "cpu_per_job": {"type": "integer", "default": 2, "minimum": 1},
                "prep_workers": {"type": "integer", "default": 1, "minimum": 1},
                "resume": {"type": "boolean"},
                "gpu_id": {
                    "type": "string",
                    "description": "Optional GPU ID (e.g. '0' or 'auto') to acquire an exclusive SQLite lease lock.",
                },
                "apply_remediation_from": {
                    "type": "string",
                    "description": "Optional prior run_dir whose diagnostics cli_overrides should be applied via safe allowlist.",
                },
            },
            "required": ["receptor_path", "library_path", "out_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_al_screen_start",
        "description": "Launch a long-running Active Learning HTVS job asynchronously in its own process group and return a task handle immediately (poll via dockstudio_task_status).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receptor_path": {"type": "string"},
                "library_path": {"type": "string"},
                "out_dir": {"type": "string"},
                "box_center": {"type": "string", "description": "'x,y,z' in Å."},
                "box_size": {"type": "string", "default": "22.5,22.5,22.5"},
                "engine": {"type": "string", "default": "vina"},
                "init_batch_size": {"type": "integer", "default": 20, "minimum": 1},
                "batch_per_round": {"type": "integer", "default": 20, "minimum": 1},
                "max_rounds": {"type": "integer", "default": 3, "minimum": 0},
                "acquisition": {
                    "type": "string",
                    "enum": ["ucb", "ei", "greedy"],
                    "default": "ucb",
                },
                "target": {
                    "type": "string",
                    "enum": ["affinity", "sile", "penalized"],
                    "default": "affinity",
                },
                "surrogate_model": {
                    "type": "string",
                    "enum": ["auto", "tanimoto_gp", "ridge"],
                    "default": "auto",
                },
                "kappa": {"type": "number", "default": 1.5},
                "seed": {
                    "type": "integer",
                    "description": "Explicit random seed for deterministic reproduction (default: OS CSPRNG).",
                },
                "tcm_mode": {"type": "boolean", "default": True},
                "cpu": {"type": "integer", "default": 4, "minimum": 1},
                "cpu_per_job": {"type": "integer", "default": 2, "minimum": 1},
                "prep_workers": {"type": "integer", "default": 1, "minimum": 1},
                "posecheck_gate": {"type": "string", "enum": ["error", "warn"], "default": "error"},
                "plateau_patience": {"type": "integer", "default": 2, "minimum": 0},
                "resume": {"type": "boolean", "default": False},
                "gpu_id": {
                    "type": "string",
                    "description": "Optional GPU ID (e.g. '0' or 'auto') to acquire an exclusive SQLite lease lock.",
                },
            },
            "required": ["receptor_path", "library_path", "out_dir", "box_center"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_task_status",
        "description": "Poll the status, live telemetry, AL checkpoint progress, manifest summary, and recent log tail of an async task launched by dockstudio_screen_start or dockstudio_al_screen_start.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "Task handle returned by *_start (optional if run_dir is provided).",
                },
                "run_dir": {
                    "type": "string",
                    "description": "Output run directory containing mcp_task.json (optional if task_id is provided).",
                },
                "tail_lines": {"type": "integer", "default": 20, "minimum": 0, "maximum": 200},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_task_cancel",
        "description": "Gracefully terminate a running async task and its entire child process group (SIGTERM -> 3s wait -> SIGKILL).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "Task handle returned by *_start (optional if run_dir is provided).",
                },
                "run_dir": {
                    "type": "string",
                    "description": "Output run directory containing mcp_task.json (optional if task_id is provided).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_inspect",
        "description": "Query a live or completed screening directory in milliseconds: slice top/eliminated/chemotypes/clusters, trace a single ligand (including archived intermediate poses), and get deterministic root-cause diagnostics & `cli_overrides`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_dir": {"type": "string"},
                "view": {
                    "type": "string",
                    "enum": [
                        "overview",
                        "diagnostics",
                        "top",
                        "eliminated",
                        "chemotypes",
                        "clusters",
                        "ligand",
                    ],
                    "default": "overview",
                },
                "ligand_id": {"type": "string"},
                "chemotype": {
                    "type": "string",
                    "enum": ["plain", "glycoside", "aglycone", "macrocycle"],
                },
                "track": {"type": "string", "enum": ["parent", "aglycone"]},
                "eliminated_by": {"type": "string"},
                "only_clean": {"type": "boolean", "default": False},
                "cluster_reps_only": {"type": "boolean", "default": False},
                "from_full_library": {"type": "boolean", "default": False},
                "sort_by": {
                    "type": "string",
                    "enum": ["ecr", "affinity", "sile", "strain"],
                    "default": "ecr",
                },
                "limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 200},
                "pocket_probe": {"type": "boolean", "default": True},
            },
            "required": ["run_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_verify",
        "description": "Run T1-T6 scientific delivery verification (with optional `recalculate=true` deterministic Vina re-docking) on a screening directory or `delivery-*.zip` bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Screening output directory or `delivery-*.zip` path.",
                },
                "recalculate": {
                    "type": "boolean",
                    "default": False,
                    "description": "Execute real T1/T2 Vina re-docking verification.",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_refine",
        "description": "Run Direction-4 Physics-AI 3D orthogonal conformer consensus (Boltz-2/AF3 mmCIF/PDB vs Vina in-place & superposed RMSD) and/or pocket-restrained force-field short relaxation on Top-N candidates.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_path": {
                    "type": "string",
                    "description": "Screening run directory or single pose SDF path.",
                },
                "out_dir": {"type": "string", "description": "Optional output directory."},
                "receptor_path": {
                    "type": "string",
                    "description": "Optional explicit receptor PDB/PDBQT path.",
                },
                "boltz_dir": {
                    "type": "string",
                    "description": "Optional Boltz-2 / AI complex predictions directory for 3D consensus RMSD.",
                },
                "top_n": {"type": "integer", "default": 10, "minimum": 1, "maximum": 100},
                "enable_relax": {"type": "boolean", "default": True},
                "backend": {
                    "type": "string",
                    "enum": ["auto", "openmm", "rdkit"],
                    "default": "auto",
                },
                "max_steps": {"type": "integer", "default": 150, "minimum": 1, "maximum": 2000},
                "restraint_k": {"type": "number", "default": 2.0, "minimum": 0.0},
                "rescore_vina": {"type": "boolean", "default": False},
            },
            "required": ["target_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_ensemble_screen",
        "description": "Run multi-conformation ensemble virtual screening across >=2 receptor states with pocket C-alpha Kabsch box mapping, optional conserved waters, and Boltzmann free-energy fusion.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receptors": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "description": "List of 'LABEL=PATH' receptor conformations (first is reference frame).",
                },
                "library_path": {"type": "string"},
                "box_center": {
                    "type": "string",
                    "description": "Reference box center 'x,y,z' in Å.",
                },
                "box_size": {"type": "string", "default": "22.5,22.5,22.5"},
                "out_dir": {"type": "string"},
                "mode": {"type": "string", "enum": ["screen", "al-screen"], "default": "screen"},
                "weights": {
                    "type": "string",
                    "description": "Optional comma-separated prior weights, e.g. '0.7,0.3'.",
                },
                "temperature_k": {"type": "number", "default": 298.15},
                "align_receptors": {"type": "boolean", "default": True},
                "keep_waters": {"type": "string", "default": "none"},
                "water_max_bfactor": {"type": "number", "default": 40.0},
                "water_min_hbonds": {"type": "integer", "default": 2, "minimum": 0},
                "keep_metals": {
                    "type": "string",
                    "enum": ["none", "auto", "all"],
                    "default": "none",
                },
                "engine": {"type": "string", "default": "vina"},
                "seed": {
                    "type": "integer",
                    "description": "Explicit random seed for deterministic reproduction (default: OS CSPRNG).",
                },
                "cpu": {"type": "integer", "default": 4, "minimum": 1},
                "cpu_per_job": {"type": "integer", "default": 2, "minimum": 1},
                "prep_workers": {"type": "integer", "default": 1, "minimum": 1},
                "tcm_mode": {"type": "boolean", "default": True},
                "tiered": {"type": "boolean", "default": False},
                "posecheck_gate": {"type": "string", "enum": ["error", "warn"], "default": "warn"},
                "resume": {"type": "boolean", "default": False},
                "init_batch_size": {"type": "integer", "default": 20, "minimum": 1},
                "batch_per_round": {"type": "integer", "default": 20, "minimum": 1},
                "max_rounds": {"type": "integer", "default": 3, "minimum": 0},
                "acquisition": {
                    "type": "string",
                    "enum": ["ucb", "ei", "greedy"],
                    "default": "ucb",
                },
                "target": {
                    "type": "string",
                    "enum": ["affinity", "sile", "penalized"],
                    "default": "affinity",
                },
                "surrogate_model": {
                    "type": "string",
                    "enum": ["auto", "tanimoto_gp", "ridge"],
                    "default": "auto",
                },
            },
            "required": ["receptors", "library_path", "box_center", "out_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_ensemble_screen_start",
        "description": "Launch a multi-conformation ensemble screening job asynchronously in its own process group and return a task handle immediately.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receptors": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "description": "List of 'LABEL=PATH' receptor conformations (first is reference frame).",
                },
                "library_path": {"type": "string"},
                "box_center": {
                    "type": "string",
                    "description": "Reference box center 'x,y,z' in Å.",
                },
                "box_size": {"type": "string", "default": "22.5,22.5,22.5"},
                "out_dir": {"type": "string"},
                "mode": {"type": "string", "enum": ["screen", "al-screen"], "default": "screen"},
                "weights": {"type": "string"},
                "temperature_k": {"type": "number", "default": 298.15},
                "align_receptors": {"type": "boolean", "default": True},
                "keep_waters": {"type": "string", "default": "none"},
                "water_max_bfactor": {"type": "number", "default": 40.0},
                "water_min_hbonds": {"type": "integer", "default": 2, "minimum": 0},
                "keep_metals": {
                    "type": "string",
                    "enum": ["none", "auto", "all"],
                    "default": "none",
                },
                "engine": {"type": "string", "default": "vina"},
                "seed": {
                    "type": "integer",
                    "description": "Explicit random seed for deterministic reproduction (default: OS CSPRNG).",
                },
                "cpu": {"type": "integer", "default": 4, "minimum": 1},
                "cpu_per_job": {"type": "integer", "default": 2, "minimum": 1},
                "prep_workers": {"type": "integer", "default": 1, "minimum": 1},
                "tcm_mode": {"type": "boolean", "default": True},
                "tiered": {"type": "boolean", "default": False},
                "posecheck_gate": {"type": "string", "enum": ["error", "warn"], "default": "warn"},
                "resume": {"type": "boolean", "default": False},
                "init_batch_size": {"type": "integer", "default": 20, "minimum": 1},
                "batch_per_round": {"type": "integer", "default": 20, "minimum": 1},
                "max_rounds": {"type": "integer", "default": 3, "minimum": 0},
                "acquisition": {
                    "type": "string",
                    "enum": ["ucb", "ei", "greedy"],
                    "default": "ucb",
                },
                "target": {
                    "type": "string",
                    "enum": ["affinity", "sile", "penalized"],
                    "default": "affinity",
                },
                "surrogate_model": {
                    "type": "string",
                    "enum": ["auto", "tanimoto_gp", "ridge"],
                    "default": "auto",
                },
                "gpu_id": {
                    "type": "string",
                    "description": "Optional GPU ID (e.g. '0' or 'auto') to acquire an exclusive SQLite lease lock.",
                },
            },
            "required": ["receptors", "library_path", "box_center", "out_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_doctor",
        "description": "Run read-only environment, GPU isolation, engine, scientific package, and Rust accelerator diagnostics.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_audit",
        "description": "Verify cryptographic SHA256 input checksums and JSONL event audit chain for a job ID, directory, or delivery ZIP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Job ID, run directory, or delivery ZIP archive path.",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_estimate",
        "description": "Fast 2D preflight screening estimator: profiles library chemotypes, receptor blockers, engine availability, runtime/disk estimates, and recommends dock/screen/al-screen.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "library_path": {"type": "string"},
                "receptor_path": {"type": "string"},
                "box_size": {"type": "string", "default": "22.5,22.5,22.5"},
                "engine": {"type": "string", "default": "auto"},
                "tcm_mode": {"type": "boolean", "default": True},
                "cpu": {"type": "integer", "default": 4, "minimum": 1},
            },
            "required": ["library_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_task_list",
        "description": "List persistent async tasks stored in SQLite (`agent_jobs.db`) together with active GPU lease locks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["running", "completed", "failed", "cancelled", "exited"],
                },
                "limit": {"type": "integer", "default": 50, "minimum": 1, "maximum": 500},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_cross_validate",
        "description": "Cross-validate rankings and affinity spreads across >=2 screening runs (e.g. dual-crystal or dual-engine consensus).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "runs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "description": "List of 'LABEL=PATH' screening run specs.",
                },
                "out_dir": {"type": "string"},
                "top_n": {"type": "integer", "default": 20, "minimum": 1, "maximum": 500},
                "max_spread": {"type": "number", "default": 2.0, "minimum": 0.0},
            },
            "required": ["runs", "out_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_export_md",
        "description": "Export a validated protein-ligand MD preparation bundle (with strict PoseCheck and receptor readiness gates).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receptor_path": {"type": "string"},
                "ligand_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                },
                "out_dir": {"type": "string"},
                "chain": {"type": "string"},
                "posecheck_gate": {"type": "string", "enum": ["error", "warn"], "default": "error"},
            },
            "required": ["receptor_path", "ligand_paths", "out_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_md_analyze",
        "description": "Run post-MD equilibration and pocket stability QC (Chodera equilibration detection, core/hinge RMSF/RMSD).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rmsf_path": {"type": "string"},
                "timeseries_path": {"type": "string"},
                "core": {"type": "string", "description": "Core residue range e.g. '10-250'."},
                "exclude": {"type": "string", "description": "Excluded loop range e.g. '120-140'."},
                "hinge": {"type": "string", "description": "Hinge/pocket residue range."},
                "window": {"type": "string", "description": "Production window in ns e.g. '50-100'."},
                "mapping_path": {"type": "string"},
            },
            "required": ["rmsf_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_report",
        "description": "Build offline 3Dmol.js + 2D HTML review report bundle and optional PyMOL scripts from a screening run.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_dir": {"type": "string"},
                "out_dir": {"type": "string"},
                "top_n": {"type": "integer", "default": 20, "minimum": 1, "maximum": 200},
                "cocrystal_path": {"type": "string"},
                "receptor_path": {"type": "string"},
                "cross_val_path": {"type": "string"},
                "boltz_csv": {"type": "string"},
                "boltz_dir": {"type": "string"},
                "no_plip": {"type": "boolean", "default": False},
                "no_2d": {"type": "boolean", "default": False},
                "pse": {"type": "boolean", "default": False},
            },
            "required": ["run_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_transfer_site",
        "description": "Transfer a curated binding site box from a homologous reference PDB onto a target PDB via NW alignment + Kabsch C-alpha superposition.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref_receptor_path": {"type": "string"},
                "target_receptor_path": {"type": "string"},
                "ref_center": {
                    "type": "string",
                    "description": "Reference pocket center 'x,y,z' in Å (optional if ref_ligand_resname is supplied).",
                },
                "ref_ligand_resname": {
                    "type": "string",
                    "description": "HETATM residue name in ref_receptor_path used to compute ref_center if omitted.",
                },
                "ref_size": {"type": "string", "default": "22.5,22.5,22.5"},
                "pocket_radius": {"type": "number", "default": 12.0, "minimum": 4.0},
                "max_ca_rmsd": {"type": "number", "default": 2.0, "minimum": 0.1},
                "min_coverage": {"type": "number", "default": 0.70, "minimum": 0.1, "maximum": 1.0},
            },
            "required": ["ref_receptor_path", "target_receptor_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_evaluate_tier",
        "description": "Evaluate declarative docking confidence tier (A/B/C/D site evidence -> high/medium/low/exploratory) from QC metrics.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "evidence": {"type": "string", "enum": ["A", "B", "C", "D"]},
                "metrics": {
                    "type": "object",
                    "description": "Optional dict containing protocol_rmsd, seed_max_rmsd, cross_score_rmsd, pose_valid, pocket_best_is_rank1, pocket_lead_kcal.",
                    "additionalProperties": True,
                },
                "protocol_rmsd": {"type": "number"},
                "seed_max_rmsd": {"type": "number"},
                "cross_score_rmsd": {"type": "number"},
                "pose_valid": {"type": "boolean"},
                "pocket_best_is_rank1": {"type": "boolean"},
                "pocket_lead_kcal": {"type": "number"},
            },
            "required": ["evidence"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dockstudio_interaction_tanimoto",
        "description": "Compute residue-level and typed PLIP/builtin interaction fingerprint Tanimoto overlap between a docked pose SDF and a reference ligand SDF.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "receptor_path": {"type": "string"},
                "pose_sdf": {"type": "string"},
                "ref_sdf": {"type": "string"},
                "work_dir": {"type": "string"},
                "use_plip": {"type": "boolean", "default": True},
            },
            "required": ["receptor_path", "pose_sdf", "ref_sdf"],
            "additionalProperties": False,
        },
    },
)


def _enrich_tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    name = tool["name"]
    read_only = name in {
        "dockstudio_engines",
        "dockstudio_doctor",
        "dockstudio_detect_pockets",
        "dockstudio_estimate",
        "dockstudio_inspect",
        "dockstudio_verify",
        "dockstudio_audit",
        "dockstudio_task_status",
        "dockstudio_task_list",
        "dockstudio_transfer_site",
        "dockstudio_evaluate_tier",
    }
    destructive = name in {"dockstudio_task_cancel"}
    idempotent = read_only or name in {
        "dockstudio_task_cancel",
        "dockstudio_evaluate_tier",
        "dockstudio_transfer_site",
    }
    enriched = dict(tool)
    enriched["annotations"] = {
        "readOnlyHint": read_only,
        "destructiveHint": destructive,
        "idempotentHint": idempotent,
        "openWorldHint": False,
    }
    enriched["outputSchema"] = {
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
        },
        "required": ["ok"],
        "additionalProperties": True,
    }
    return enriched


MCP_TOOLS: tuple[dict[str, Any], ...] = tuple(_enrich_tool_schema(t) for t in _RAW_MCP_TOOLS)

MCP_RESOURCES: tuple[dict[str, Any], ...] = (
    {
        "uri": "dockstudio://schema/data-dictionary",
        "name": "DockStudio Scientific Data Dictionary",
        "description": "Authoritative column contracts, null-vs-zero rules, and D9 in-place vs superposed RMSD definitions.",
        "mimeType": "application/json",
    },
    {
        "uri": "dockstudio://system/accel-status",
        "name": "DockStudio Rust Accelerator Status",
        "description": "Runtime status of the optional native Rust C-ABI accelerator and pure-Python fallback.",
        "mimeType": "application/json",
    },
)

MCP_RESOURCE_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "uriTemplate": "dockstudio://tasks/{task_id}/manifest",
        "name": "Task Run Manifest",
        "description": "JSON manifest (agent_manifest.json / al_manifest.json / ensemble_manifest.json) for a persisted task_id.",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "dockstudio://tasks/{task_id}/top/{n}",
        "name": "Task Top-N Candidates",
        "description": "Top-N candidate slice produced by dockstudio_inspect for a persisted task_id.",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "dockstudio://tasks/{task_id}/ligand/{ligand_id}",
        "name": "Task Ligand Trace",
        "description": "Single-ligand funnel trace and metrics for a persisted task_id and ligand_id.",
        "mimeType": "application/json",
    },
)

MCP_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "name": "kinase_dual_crystal_sop",
        "description": "Standard kinase dual-crystal (e.g. DFG-in/DFG-out or apo/holo) ensemble docking & cross-validation SOP.",
        "arguments": [
            {"name": "receptor_a", "description": "Reference crystal PDB path", "required": True},
            {"name": "receptor_b", "description": "Secondary crystal PDB path", "required": True},
            {"name": "library_path", "description": "Ligand library path (.smi/.sdf/.csv)", "required": True},
            {"name": "box_center", "description": "Reference box center 'x,y,z'", "required": True},
        ],
    },
    {
        "name": "tcm_dual_track_screening_sop",
        "description": "TCM natural-product dual-track (parent glycoside + derived aglycone) virtual screening workflow with scientific QC gates.",
        "arguments": [
            {"name": "receptor_path", "description": "Receptor PDB/PDBQT path", "required": True},
            {"name": "library_path", "description": "TCM compound library path", "required": True},
            {"name": "box_center", "description": "Pocket center 'x,y,z'", "required": True},
        ],
    },
    {
        "name": "diagnose_and_recover_sop",
        "description": "Inspect a degraded or failed screening run, separate facts from inference, and launch an isolated auto-healed rerun.",
        "arguments": [
            {"name": "failed_run_dir", "description": "Previous screening output directory", "required": True},
            {"name": "clean_out_dir", "description": "New clean output directory for recovery run", "required": True},
        ],
    },
    {
        "name": "homologous_site_transfer_sop",
        "description": "Transfer a validated binding site from a homologous co-crystal structure and evaluate A/B/C/D docking confidence tier.",
        "arguments": [
            {"name": "ref_receptor_path", "description": "Homologous co-crystal PDB path", "required": True},
            {"name": "target_receptor_path", "description": "Target receptor PDB path", "required": True},
        ],
    },
)

_SAFE_REMEDIATION_FLAGS: frozenset[str] = frozenset(
    {
        "--box-size",
        "--tier1-exhaustiveness",
        "--prep-timeout",
        "--max-heavy",
        "--anchor-mode",
        "--no-gnina-rescore",
        "--no-tcm-mode",
        "--strain-solvent",
        "--macrocycle-mode",
        "--keep-metals",
        "--keep-waters",
    }
)


def _build_screen_argv(args: dict[str, Any]) -> list[str]:
    cmd = [
        "screen",
        "--non-interactive",
        "--receptor",
        str(args["receptor_path"]),
        "--library",
        str(args["library_path"]),
        "--out",
        str(args["out_dir"]),
        "--json",
    ]
    if args.get("box_center"):
        cmd.append(f"--box-center={args['box_center']}")
    if args.get("box_size"):
        cmd.extend(["--box-size", str(args["box_size"])])
    if args.get("engine"):
        cmd.extend(["--engine", str(args["engine"])])
    cmd.append("--tcm-mode" if args.get("tcm_mode", True) else "--no-tcm-mode")
    if args.get("tier1_ratio") is not None:
        cmd.extend(["--tier1-ratio", str(float(args["tier1_ratio"]))])
    if args.get("tier2_ratio") is not None:
        cmd.extend(["--tier2-ratio", str(float(args["tier2_ratio"]))])
    if args.get("seeds"):
        cmd.extend(["--seeds", str(args["seeds"])])
    if args.get("strain_solvent"):
        cmd.extend(["--strain-solvent", str(args["strain_solvent"])])
    if args.get("macrocycle_mode"):
        cmd.extend(["--macrocycle-mode", str(args["macrocycle_mode"])])
    if args.get("scratch_policy"):
        cmd.extend(["--scratch-policy", str(args["scratch_policy"])])
    if args.get("fail_fast_on_anomaly", True):
        cmd.append("--fail-fast-on-anomaly")
    cmd.append("--enable-plip-tier3" if args.get("enable_plip_tier3", True) else "--no-plip-tier3")
    cmd.append(
        "--enable-gnina-rescore" if args.get("enable_gnina_rescore", True) else "--no-gnina-rescore"
    )
    if args.get("cpu") is not None:
        cmd.extend(["--cpu", str(int(args["cpu"]))])
    if args.get("cpu_per_job") is not None:
        cmd.extend(["--cpu-per-job", str(int(args["cpu_per_job"]))])
    if args.get("prep_workers") is not None:
        cmd.extend(["--prep-workers", str(int(args["prep_workers"]))])
    if args.get("resume") is True:
        cmd.append("--resume")
    elif args.get("resume") is False:
        cmd.append("--no-resume")
    return cmd


def _build_al_screen_argv(args: dict[str, Any]) -> list[str]:
    cmd = [
        "al-screen",
        "--receptor",
        str(args["receptor_path"]),
        "--library",
        str(args["library_path"]),
        f"--box-center={args['box_center']}",
        "--out",
        str(args["out_dir"]),
        "--json",
    ]
    if args.get("box_size"):
        cmd.extend(["--box-size", str(args["box_size"])])
    if args.get("engine"):
        cmd.extend(["--engine", str(args["engine"])])
    if args.get("init_batch_size") is not None:
        cmd.extend(["--init-batch", str(int(args["init_batch_size"]))])
    if args.get("batch_per_round") is not None:
        cmd.extend(["--batch-size", str(int(args["batch_per_round"]))])
    if args.get("max_rounds") is not None:
        cmd.extend(["--rounds", str(int(args["max_rounds"]))])
    if args.get("acquisition"):
        cmd.extend(["--acquisition", str(args["acquisition"])])
    if args.get("target"):
        cmd.extend(["--target", str(args["target"])])
    if args.get("surrogate_model"):
        cmd.extend(["--surrogate", str(args["surrogate_model"])])
    if args.get("kappa") is not None:
        cmd.extend(["--kappa", str(float(args["kappa"]))])
    if args.get("seed") is not None:
        cmd.extend(["--seed", str(int(args["seed"]))])
    if not args.get("tcm_mode", True):
        cmd.append("--no-tcm-mode")
    if args.get("cpu") is not None:
        cmd.extend(["--cpu", str(int(args["cpu"]))])
    if args.get("cpu_per_job") is not None:
        cmd.extend(["--cpu-per-job", str(int(args["cpu_per_job"]))])
    if args.get("prep_workers") is not None:
        cmd.extend(["--prep-workers", str(int(args["prep_workers"]))])
    if args.get("posecheck_gate"):
        cmd.extend(["--posecheck-gate", str(args["posecheck_gate"])])
    if args.get("plateau_patience") is not None:
        cmd.extend(["--plateau-patience", str(int(args["plateau_patience"]))])
    if args.get("resume"):
        cmd.append("--resume")
    return cmd


def _build_ensemble_screen_argv(args: dict[str, Any]) -> list[str]:
    cmd = ["ensemble-screen"]
    for spec in args.get("receptors") or []:
        cmd.extend(["--receptor", str(spec)])
    cmd.extend(
        [
            "--library",
            str(args["library_path"]),
            f"--box-center={args['box_center']}",
            "--out",
            str(args["out_dir"]),
            "--json",
        ]
    )
    if args.get("box_size"):
        cmd.extend(["--box-size", str(args["box_size"])])
    if args.get("mode"):
        cmd.extend(["--mode", str(args["mode"])])
    if args.get("weights"):
        cmd.extend(["--weights", str(args["weights"])])
    if args.get("temperature_k") is not None:
        cmd.extend(["--temperature", str(float(args["temperature_k"]))])
    if args.get("align_receptors") is False:
        cmd.append("--no-align")
    if args.get("keep_waters"):
        cmd.extend(["--keep-waters", str(args["keep_waters"])])
    if args.get("water_max_bfactor") is not None:
        cmd.extend(["--water-max-bfactor", str(float(args["water_max_bfactor"]))])
    if args.get("water_min_hbonds") is not None:
        cmd.extend(["--water-min-hbonds", str(int(args["water_min_hbonds"]))])
    if args.get("keep_metals"):
        cmd.extend(["--keep-metals", str(args["keep_metals"])])
    if args.get("engine"):
        cmd.extend(["--engine", str(args["engine"])])
    if args.get("seed") is not None:
        cmd.extend(["--seed", str(int(args["seed"]))])
    if args.get("cpu") is not None:
        cmd.extend(["--cpu", str(int(args["cpu"]))])
    if args.get("cpu_per_job") is not None:
        cmd.extend(["--cpu-per-job", str(int(args["cpu_per_job"]))])
    if args.get("prep_workers") is not None:
        cmd.extend(["--prep-workers", str(int(args["prep_workers"]))])
    if not args.get("tcm_mode", True):
        cmd.append("--no-tcm-mode")
    if args.get("tiered"):
        cmd.append("--tiered")
    if args.get("posecheck_gate"):
        cmd.extend(["--posecheck-gate", str(args["posecheck_gate"])])
    if args.get("resume"):
        cmd.append("--resume")
    if args.get("init_batch_size") is not None:
        cmd.extend(["--init-batch", str(int(args["init_batch_size"]))])
    if args.get("batch_per_round") is not None:
        cmd.extend(["--batch-size", str(int(args["batch_per_round"]))])
    if args.get("max_rounds") is not None:
        cmd.extend(["--rounds", str(int(args["max_rounds"]))])
    if args.get("acquisition"):
        cmd.extend(["--acquisition", str(args["acquisition"])])
    if args.get("target"):
        cmd.extend(["--target", str(args["target"])])
    if args.get("surrogate_model"):
        cmd.extend(["--surrogate", str(args["surrogate_model"])])
    return cmd


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    pkg_root = str(Path(__file__).resolve().parents[1])
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    if pkg_root not in parts:
        parts.insert(0, pkg_root)
        env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _pid_is_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _tail_lines(path: Path, n_lines: int) -> list[str]:
    if n_lines <= 0 or not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-n_lines:]
    except OSError:
        return []


def _parse_xyz_triplet(raw: str | list[float] | tuple[float, ...]) -> tuple[float, float, float]:
    if isinstance(raw, (list, tuple)):
        if len(raw) != 3:
            raise ValueError(f"Expected 3 coordinates, got {raw!r}")
        return (float(raw[0]), float(raw[1]), float(raw[2]))
    parts = [float(p.strip()) for p in str(raw).split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected 'x,y,z' coordinates, got {raw!r}")
    return (parts[0], parts[1], parts[2])


def _hetatm_centroid(pdb_path: Path, resname: str) -> tuple[float, float, float]:
    target = resname.strip().upper()
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("HETATM") or len(line) < 54:
            continue
        if line[17:20].strip().upper() != target:
            continue
        try:
            xs.append(float(line[30:38]))
            ys.append(float(line[38:46]))
            zs.append(float(line[46:54]))
        except ValueError:
            continue
    if not xs:
        raise ValueError(f"未在 {pdb_path.name} 中找到配体残基 {target!r} 的 HETATM 坐标")
    n = float(len(xs))
    return (sum(xs) / n, sum(ys) / n, sum(zs) / n)


def _resolve_remediation_overrides(
    prev_run_dir: Path, target_out_dir: Path
) -> tuple[list[str], dict[str, Any]]:
    prev_resolved = Path(prev_run_dir).expanduser().resolve()
    target_resolved = Path(target_out_dir).expanduser().resolve()
    diag = diagnose_screening_run(prev_resolved, pocket_probe=False)
    findings = list(diag.get("findings") or [])
    requires_clean = any(
        bool((f.get("remediation") or {}).get("requires_clean_out_dir")) for f in findings
    )
    if requires_clean and target_resolved == prev_resolved:
        raise ValueError(
            "诊断处方要求使用全新的输出目录 (requires_clean_out_dir=true)，不能覆盖原失败目录"
        )
    merged: dict[str, Any] = {}
    ignored: dict[str, Any] = {}
    for finding in findings:
        rem = finding.get("remediation") or {}
        overrides = rem.get("cli_overrides") or {}
        if not isinstance(overrides, dict):
            continue
        for flag, val in overrides.items():
            if flag in _SAFE_REMEDIATION_FLAGS:
                merged[flag] = val
            else:
                ignored[flag] = val

    extra_argv: list[str] = []
    for flag, val in merged.items():
        if isinstance(val, bool):
            if val:
                extra_argv.append(flag)
        elif val is not None and str(val).strip() != "":
            extra_argv.extend([flag, str(val)])

    return extra_argv, {
        "source_run_dir": str(prev_resolved),
        "health_status": diag.get("health_status"),
        "applied_overrides": merged,
        "ignored_overrides": ignored,
    }


def _render_prompt_messages(name: str, arguments: dict[str, Any]) -> list[dict[str, Any]]:
    if name == "kinase_dual_crystal_sop":
        return [
            {
                "role": "user",
                "content": {
                    "type": "text",
                    "text": (
                        "Execute DockStudio kinase dual-crystal ensemble workflow with strict QC:\n"
                        f"1. Call `dockstudio_doctor` and `dockstudio_estimate` for library={arguments.get('library_path', '<library_path>')} "
                        f"and receptor={arguments.get('receptor_a', '<receptor_a>')}.\n"
                        f"2. Run D9 co-crystal self-redocking on {arguments.get('receptor_a', '<receptor_a>')} and require in-place RMSD <= 2.0 Å.\n"
                        f"3. Launch `dockstudio_ensemble_screen_start` across [{arguments.get('receptor_a', '<receptor_a>')}, "
                        f"{arguments.get('receptor_b', '<receptor_b>')}] at box_center={arguments.get('box_center', '<box_center>')} with `gpu_id='auto'`.\n"
                        "4. Poll `dockstudio_task_status`, inspect top hits via `dockstudio_inspect`, verify via `dockstudio_verify`, "
                        "and generate offline review bundle via `dockstudio_report`. Remember: never treat null PLIP/CNN fields as 0."
                    ),
                },
            }
        ]
    if name == "tcm_dual_track_screening_sop":
        return [
            {
                "role": "user",
                "content": {
                    "type": "text",
                    "text": (
                        "Execute DockStudio TCM dual-track (parent glycoside + derived aglycone) virtual screening:\n"
                        f"1. Run `dockstudio_estimate` with `tcm_mode=true` on library={arguments.get('library_path', '<library_path>')}, "
                        f"receptor={arguments.get('receptor_path', '<receptor_path>')}.\n"
                        f"2. If pool > 300 choose `dockstudio_al_screen_start`, else `dockstudio_screen_start` with `tcm_mode=true` and "
                        f"box_center={arguments.get('box_center', '<box_center>')}.\n"
                        "3. Check `funnel_by_chemotype` in `dockstudio_inspect(view='chemotypes')` and keep parent vs aglycone tracks separated.\n"
                        "4. Verify top candidates with `dockstudio_verify`, `dockstudio_interaction_tanimoto`, and avoid ranking solely within the 0.40 kcal/mol Vina noise band."
                    ),
                },
            }
        ]
    if name == "diagnose_and_recover_sop":
        return [
            {
                "role": "user",
                "content": {
                    "type": "text",
                    "text": (
                        "Diagnose and recover a DockStudio screening run safely:\n"
                        f"1. Call `dockstudio_inspect(run_dir={arguments.get('failed_run_dir', '<failed_run_dir>')!r}, view='diagnostics')`.\n"
                        "2. Report observed `facts` separately from `diagnosis` and check `requires_clean_out_dir`.\n"
                        f"3. Launch `dockstudio_screen_start` with `out_dir={arguments.get('clean_out_dir', '<clean_out_dir>')!r}` "
                        f"and `apply_remediation_from={arguments.get('failed_run_dir', '<failed_run_dir>')!r}` — never overwrite the failed directory.\n"
                        "4. Compare before/after funnel conservation via `dockstudio_verify`."
                    ),
                },
            }
        ]
    if name == "homologous_site_transfer_sop":
        return [
            {
                "role": "user",
                "content": {
                    "type": "text",
                    "text": (
                        "Transfer a curated binding site from a homologous crystal structure:\n"
                        f"1. Call `dockstudio_transfer_site(ref_receptor_path={arguments.get('ref_receptor_path', '<ref>')!r}, "
                        f"target_receptor_path={arguments.get('target_receptor_path', '<target>')!r})`.\n"
                        "2. Require `accepted == true` (pocket Cα RMSD <= 2.0 Å and coverage >= 0.70).\n"
                        "3. Call `dockstudio_evaluate_tier` with the resulting evidence grade ('A' when accepted, 'C' if falling back to `dockstudio_detect_pockets`).\n"
                        "4. Report the exact transferred box center/size and confidence tier."
                    ),
                },
            }
        ]
    raise KeyError(f"Unknown prompt: {name}")


class McpTaskManager:
    """Thread-safe async CLI task manager backed by SQLite ``agent_jobs.db`` + ``mcp_task.json``."""

    META_FILENAME = "mcp_task.json"
    LOG_FILENAME = "mcp_task.log"

    def __init__(self, db_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}
        self._registry = AgentRegistry(db_path=db_path)

    @property
    def registry(self) -> AgentRegistry:
        return self._registry

    def _write_meta(self, meta_path: Path, meta: dict[str, Any]) -> None:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(meta_path)

    def _persist(self, meta_path: Path, meta: dict[str, Any]) -> None:
        with contextlib.suppress(OSError):
            self._write_meta(meta_path, meta)
        with contextlib.suppress(Exception):
            self._registry.upsert_task(meta)

    def start_cli_task(
        self,
        command: str,
        cli_argv: list[str],
        run_dir: Path,
        *,
        gpu_id: str | None = None,
    ) -> dict[str, Any]:
        run_dir = Path(run_dir).expanduser().resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        task_id = uuid.uuid4().hex[:12]

        acquired_gpu: str | None = None
        if gpu_id is not None and str(gpu_id).strip() != "":
            ok_lease, chosen, holder = self._registry.acquire_gpu_lease(
                str(gpu_id).strip(), task_id, os.getpid()
            )
            if not ok_lease or chosen is None:
                return {
                    "ok": False,
                    "code": "GPU_LEASE_BUSY",
                    "error": f"GPU 租约忙，无法启动任务 (requested gpu_id={gpu_id!r})",
                    "lease_holder": holder,
                }
            acquired_gpu = chosen

        meta_path = run_dir / self.META_FILENAME
        log_path = run_dir / self.LOG_FILENAME
        log_fh = log_path.open("wb")
        child_env = _subprocess_env()
        if acquired_gpu is not None:
            child_env["CUDA_VISIBLE_DEVICES"] = acquired_gpu
        full_cmd = [
            sys.executable,
            "-c",
            "import sys; from dockstudio.cli import main; raise SystemExit(main(sys.argv[1:]))",
            *cli_argv,
        ]
        try:
            proc = subprocess.Popen(
                full_cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=child_env,
                start_new_session=(os.name == "posix"),
            )
        except Exception:
            log_fh.close()
            if acquired_gpu is not None:
                self._registry.release_gpu_lease(task_id)
            raise

        if acquired_gpu is not None:
            self._registry.update_gpu_lease_pid(acquired_gpu, task_id, proc.pid)

        meta = {
            "task_id": task_id,
            "command": command,
            "argv": cli_argv,
            "pid": proc.pid,
            "status": "running",
            "run_dir": str(run_dir),
            "meta_path": str(meta_path),
            "log_path": str(log_path),
            "gpu_id": acquired_gpu,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ended_at": None,
            "exit_code": None,
        }
        self._persist(meta_path, meta)
        with self._lock:
            self._tasks[task_id] = {
                "proc": proc,
                "log_fh": log_fh,
                "run_dir": run_dir,
                "meta_path": meta_path,
                "log_path": log_path,
                "meta": meta,
            }
        return {"ok": True, **meta}

    def _resolve_entry(
        self, task_id: str | None = None, run_dir: str | None = None
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, Path | None]:
        with self._lock:
            if task_id and task_id in self._tasks:
                entry = self._tasks[task_id]
                return entry, dict(entry["meta"]), entry["run_dir"]
            if run_dir:
                resolved = Path(run_dir).expanduser().resolve()
                for entry in self._tasks.values():
                    if entry["run_dir"] == resolved:
                        return entry, dict(entry["meta"]), resolved
        # Persistent SQLite lookup (survives server restarts!)
        if task_id:
            db_meta = self._registry.get_task(task_id)
            if db_meta is not None and db_meta.get("run_dir"):
                return None, db_meta, Path(db_meta["run_dir"]).expanduser().resolve()
        if run_dir:
            resolved = Path(run_dir).expanduser().resolve()
            db_meta = self._registry.find_by_run_dir(resolved)
            if db_meta is not None:
                return None, db_meta, resolved
            meta = _read_json_if_exists(resolved / self.META_FILENAME)
            if meta is not None:
                return None, meta, resolved
        return None, None, None

    def _reconcile_status(
        self,
        entry: dict[str, Any] | None,
        meta: dict[str, Any],
        resolved_dir: Path,
    ) -> dict[str, Any]:
        meta_path = resolved_dir / self.META_FILENAME
        if entry is not None:
            proc: subprocess.Popen[bytes] = entry["proc"]
            rc = proc.poll()
            if rc is not None and entry["meta"]["status"] == "running":
                entry["meta"]["exit_code"] = rc
                entry["meta"]["status"] = "completed" if rc == 0 else "failed"
                entry["meta"]["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                try:
                    entry["log_fh"].close()
                except OSError:
                    pass
                self._persist(meta_path, entry["meta"])
                self._registry.release_gpu_lease(str(entry["meta"]["task_id"]))
            return dict(entry["meta"])

        if meta.get("status") == "running" and not _pid_is_alive(meta.get("pid")):
            has_done = (
                (resolved_dir / "al_manifest.json").is_file()
                or (resolved_dir / "agent_manifest.json").is_file()
                or (resolved_dir / "ensemble_manifest.json").is_file()
            )
            meta["status"] = "completed" if has_done else "exited"
            meta["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self._persist(meta_path, meta)
            if meta.get("task_id"):
                self._registry.release_gpu_lease(str(meta["task_id"]))
        return meta

    def get_status(
        self,
        *,
        task_id: str | None = None,
        run_dir: str | None = None,
        tail_lines: int = 20,
    ) -> tuple[bool, dict[str, Any]]:
        if not task_id and not run_dir:
            return False, {"ok": False, "error": "必须提供 task_id 或 run_dir 参数"}
        entry, meta, resolved_dir = self._resolve_entry(task_id=task_id, run_dir=run_dir)
        if meta is None or resolved_dir is None:
            return False, {
                "ok": False,
                "error": f"未找到任务 (task_id={task_id!r}, run_dir={run_dir!r})",
            }

        meta = self._reconcile_status(entry, meta, resolved_dir)
        log_path = resolved_dir / self.LOG_FILENAME

        al_ckpt_path = resolved_dir / "al_checkpoint.jsonl"
        al_progress: dict[str, Any] | None = None
        if al_ckpt_path.is_file():
            ckpt_lines = [
                ln
                for ln in al_ckpt_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            ]
            if ckpt_lines:
                try:
                    last = json.loads(ckpt_lines[-1])
                    al_progress = {
                        "completed_rounds": len(ckpt_lines),
                        "last_round": last.get("round"),
                        "last_summary": last.get("r_summary"),
                    }
                except json.JSONDecodeError:
                    al_progress = {"completed_rounds": len(ckpt_lines)}

        telemetry = _read_json_if_exists(resolved_dir / "live_telemetry.json")
        manifest = (
            _read_json_if_exists(resolved_dir / "al_manifest.json")
            or _read_json_if_exists(resolved_dir / "agent_manifest.json")
            or _read_json_if_exists(resolved_dir / "ensemble_manifest.json")
        )
        return True, {
            "ok": True,
            **meta,
            "live_telemetry": telemetry,
            "al_progress": al_progress,
            "manifest_summary": manifest,
            "log_tail": _tail_lines(log_path, int(tail_lines)),
        }

    def list_tasks(
        self,
        *,
        status: str | None = None,
        limit: int = 50,
    ) -> tuple[bool, dict[str, Any]]:
        rows = self._registry.list_tasks(status=status, limit=limit)
        reconciled: list[dict[str, Any]] = []
        for row in rows:
            tid = str(row.get("task_id") or "")
            rdir = Path(str(row.get("run_dir") or "")).expanduser().resolve()
            with self._lock:
                entry = self._tasks.get(tid)
            updated = self._reconcile_status(entry, dict(row), rdir)
            if status and updated.get("status") != status:
                continue
            reconciled.append(updated)
        return True, {
            "ok": True,
            "db_path": str(self._registry.db_path),
            "n_tasks": len(reconciled),
            "tasks": reconciled,
            "gpu_leases": self._registry.list_gpu_leases(),
        }

    def cancel(
        self,
        *,
        task_id: str | None = None,
        run_dir: str | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        if not task_id and not run_dir:
            return False, {"ok": False, "error": "必须提供 task_id 或 run_dir 参数"}
        entry, meta, resolved_dir = self._resolve_entry(task_id=task_id, run_dir=run_dir)
        if meta is None or resolved_dir is None:
            return False, {
                "ok": False,
                "error": f"未找到任务 (task_id={task_id!r}, run_dir={run_dir!r})",
            }

        pid = int(meta.get("pid") or 0)
        already_done = meta.get("status") in ("completed", "failed", "cancelled", "exited")
        if entry is not None:
            proc: subprocess.Popen[bytes] = entry["proc"]
            if proc.poll() is None:
                self._terminate_group(proc, pid)
                already_done = False
            exit_code = proc.poll()
            try:
                entry["log_fh"].close()
            except OSError:
                pass
            if not already_done:
                entry["meta"]["status"] = "cancelled"
                entry["meta"]["exit_code"] = exit_code
                entry["meta"]["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                self._persist(resolved_dir / self.META_FILENAME, entry["meta"])
            meta = dict(entry["meta"])
        elif not already_done and pid > 0 and _pid_is_alive(pid):
            self._terminate_pid_group(pid)
            meta["status"] = "cancelled"
            meta["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self._persist(resolved_dir / self.META_FILENAME, meta)

        if meta.get("task_id"):
            self._registry.release_gpu_lease(str(meta["task_id"]))
        return True, {"ok": True, "already_finished": already_done, **meta}

    @staticmethod
    def _terminate_group(proc: subprocess.Popen[bytes], pid: int) -> None:
        if os.name == "posix" and pid > 0:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pid, signal.SIGTERM)
        else:
            with contextlib.suppress(OSError):
                proc.terminate()
        try:
            proc.wait(timeout=3.0)
            return
        except subprocess.TimeoutExpired:
            pass
        if os.name == "posix" and pid > 0:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pid, signal.SIGKILL)
        else:
            with contextlib.suppress(OSError):
                proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)

    @staticmethod
    def _terminate_pid_group(pid: int) -> None:
        if os.name == "posix":
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pid, signal.SIGTERM)
        else:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if not _pid_is_alive(pid):
                return
            time.sleep(0.05)
        if os.name == "posix":
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pid, signal.SIGKILL)
        else:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(pid, signal.SIGKILL)


TASK_MANAGER = McpTaskManager()


def _run_cli_json_captured(argv: list[str]) -> tuple[int, dict[str, Any]]:
    """Invoke ``dockstudio.cli.main(argv)`` capturing stdout/stderr cleanly in-process."""
    from .cli import main as cli_main

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        try:
            rc = cli_main(argv)
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else 1
    raw_out = out_buf.getvalue().strip()
    if raw_out:
        try:
            return rc, json.loads(raw_out)
        except json.JSONDecodeError:
            pass
    return rc, {
        "ok": rc == 0,
        "exit_code": rc,
        "stdout": raw_out,
        "stderr": err_buf.getvalue().strip(),
    }


def dispatch_mcp_tool(
    name: str, arguments: dict[str, Any] | None = None
) -> tuple[bool, dict[str, Any]]:
    """Execute one DockStudio MCP tool and return ``(ok, structured_dict)``."""
    args = dict(arguments or {})
    err_sink = io.StringIO()

    try:
        validate_tool_arguments(name, args)
    except PathSandboxError as exc:
        return False, {"ok": False, "code": "PATH_SANDBOX_VIOLATION", "error": str(exc)}

    try:
        with contextlib.redirect_stdout(err_sink), contextlib.redirect_stderr(err_sink):
            if name == "dockstudio_doctor":
                report = collect_doctor_checks()
                report["accelerator"] = accel_status()
                return True, {"ok": True, **report}

            if name == "dockstudio_estimate":
                est = estimate_screening_plan(
                    library_path=Path(str(args["library_path"])).expanduser().resolve(),
                    receptor_path=Path(str(args["receptor_path"])).expanduser().resolve()
                    if args.get("receptor_path")
                    else None,
                    box_size=str(args.get("box_size", "22.5,22.5,22.5")),
                    engine=str(args.get("engine", "auto")),
                    tcm_mode=bool(args.get("tcm_mode", True)),
                    cpu=int(args.get("cpu", 4)),
                )
                return bool(est.get("ready", True)), est

            if name == "dockstudio_transfer_site":
                ref_p = Path(str(args["ref_receptor_path"])).expanduser().resolve()
                tgt_p = Path(str(args["target_receptor_path"])).expanduser().resolve()
                if not ref_p.is_file():
                    return False, {"ok": False, "error": f"参考受体文件不存在: {ref_p}"}
                if not tgt_p.is_file():
                    return False, {"ok": False, "error": f"目标受体文件不存在: {tgt_p}"}
                if args.get("ref_center"):
                    ref_center = _parse_xyz_triplet(args["ref_center"])
                elif args.get("ref_ligand_resname"):
                    ref_center = _hetatm_centroid(ref_p, str(args["ref_ligand_resname"]))
                else:
                    return False, {
                        "ok": False,
                        "error": "必须提供 ref_center 或 ref_ligand_resname",
                    }
                ref_size = _parse_xyz_triplet(args.get("ref_size", "22.5,22.5,22.5"))
                tr = transfer_site_from_reference(
                    tgt_p,
                    ref_p,
                    ref_center,
                    ref_size=ref_size,
                    pocket_radius=float(args.get("pocket_radius", 12.0)),
                    max_ca_rmsd=float(args.get("max_ca_rmsd", 2.0)),
                    min_coverage=float(args.get("min_coverage", 0.70)),
                )
                if tr.get("box") is not None:
                    tr["box"] = tr["box"].model_dump(mode="json")
                return True, {"ok": True, **tr}

            if name == "dockstudio_evaluate_tier":
                metrics = dict(args.get("metrics") or {})
                for alias in (
                    "protocol_rmsd",
                    "seed_max_rmsd",
                    "cross_score_rmsd",
                    "pose_valid",
                    "pocket_best_is_rank1",
                    "pocket_lead_kcal",
                ):
                    if alias in args and args[alias] is not None:
                        metrics[alias] = args[alias]
                tier = evaluate_docking_tier(args["evidence"], metrics=metrics)
                return True, {"ok": True, **tier}

            if name == "dockstudio_interaction_tanimoto":
                rec_p = Path(str(args["receptor_path"])).expanduser().resolve()
                pose_p = Path(str(args["pose_sdf"])).expanduser().resolve()
                ref_p = Path(str(args["ref_sdf"])).expanduser().resolve()
                use_plip = bool(args.get("use_plip", True))
                if args.get("work_dir"):
                    wd = Path(str(args["work_dir"])).expanduser().resolve()
                    wd.mkdir(parents=True, exist_ok=True)
                    ov = compare_pose_to_reference_interactions(
                        rec_p, pose_p, ref_p, wd, use_plip=use_plip
                    )
                else:
                    with tempfile.TemporaryDirectory(prefix="dockstudio_itan_") as tmp:
                        ov = compare_pose_to_reference_interactions(
                            rec_p, pose_p, ref_p, Path(tmp), use_plip=use_plip
                        )
                return True, {"ok": True, **ov}

            if name == "dockstudio_detect_pockets":
                rec_p = Path(str(args["receptor_path"])).expanduser().resolve()
                if not rec_p.is_file():
                    return False, {"ok": False, "error": f"受体文件不存在: {rec_p}"}
                top_n = int(args.get("top_n", 5))
                pockets = detect_pockets(rec_p, top_n=top_n)
                return True, {
                    "ok": True,
                    "receptor_path": str(rec_p),
                    "n_pockets": len(pockets),
                    "pockets": [p.model_dump(mode="json") for p in pockets],
                }

            if name == "dockstudio_inspect":
                payload = inspect_screening_run(
                    Path(str(args["run_dir"])).expanduser().resolve(),
                    view=str(args.get("view", "overview")),
                    ligand_id=args.get("ligand_id"),
                    chemotype=args.get("chemotype"),
                    track=args.get("track"),
                    eliminated_by=args.get("eliminated_by"),
                    only_clean=bool(args.get("only_clean", False)),
                    cluster_reps_only=bool(args.get("cluster_reps_only", False)),
                    from_full_library=bool(args.get("from_full_library", False)),
                    sort_by=str(args.get("sort_by", "ecr")),
                    limit=int(args.get("limit", 20)),
                    pocket_probe=bool(args.get("pocket_probe", True)),
                )
                return True, {"ok": True, **payload}

            if name == "dockstudio_refine":
                summary = refine_screening_run(
                    Path(str(args["target_path"])).expanduser().resolve(),
                    out_dir=Path(str(args["out_dir"])).expanduser().resolve()
                    if args.get("out_dir")
                    else None,
                    receptor_path=Path(str(args["receptor_path"])).expanduser().resolve()
                    if args.get("receptor_path")
                    else None,
                    boltz_dir=Path(str(args["boltz_dir"])).expanduser().resolve()
                    if args.get("boltz_dir")
                    else None,
                    top_n=int(args.get("top_n", 10)),
                    enable_relax=bool(args.get("enable_relax", True)),
                    backend=str(args.get("backend", "auto")),
                    max_steps=int(args.get("max_steps", 150)),
                    restraint_k=float(args.get("restraint_k", 2.0)),
                    rescore_vina=bool(args.get("rescore_vina", False)),
                )
                return True, {"ok": True, **summary}

        # Tools backed by `--json` CLI commands
        if name == "dockstudio_engines":
            rc, data = _run_cli_json_captured(["engines", "--json"])
            return rc == 0, data

        if name == "dockstudio_prep_receptor":
            cmd = ["prep", "receptor", "-i", str(args["input_path"]), "--non-interactive", "--json"]
            if args.get("out_dir"):
                cmd.extend(["--out", str(args["out_dir"])])
            if args.get("chain"):
                cmd.extend(["--chain", str(args["chain"])])
            if args.get("his_states"):
                cmd.extend(["--his-states", str(args["his_states"])])
            if args.get("keep_metals"):
                cmd.extend(["--keep-metals", str(args["keep_metals"])])
            if args.get("keep_waters"):
                cmd.extend(["--keep-waters", str(args["keep_waters"])])
            if args.get("water_max_bfactor") is not None:
                cmd.extend(["--water-max-bfactor", str(float(args["water_max_bfactor"]))])
            rc, data = _run_cli_json_captured(cmd)
            return rc == 0, data

        if name == "dockstudio_prep_ligand":
            cmd = ["prep", "ligand", "--non-interactive", "--json"]
            if args.get("input_path"):
                cmd.extend(["-i", str(args["input_path"])])
            if args.get("smiles"):
                cmd.extend(["--smiles", str(args["smiles"])])
            if args.get("name"):
                cmd.extend(["--name", str(args["name"])])
            if args.get("out_dir"):
                cmd.extend(["--out", str(args["out_dir"])])
            rc, data = _run_cli_json_captured(cmd)
            return rc == 0, data

        if name == "dockstudio_dock":
            cmd = ["dock", "-r", str(args["receptor_path"]), "--non-interactive", "--json"]
            if args.get("ligand_path"):
                cmd.extend(["-l", str(args["ligand_path"])])
            if args.get("smiles"):
                cmd.extend(["--smiles", str(args["smiles"])])
            if args.get("name"):
                cmd.extend(["--name", str(args["name"])])
            if args.get("box_center"):
                cmd.extend(["--box-center", str(args["box_center"])])
            if args.get("box_size"):
                cmd.extend(["--box-size", str(args["box_size"])])
            if args.get("autobox_cocrystal"):
                cmd.append("--autobox-cocrystal")
            if args.get("autobox_pocket"):
                cmd.append("--autobox-pocket")
            if args.get("engine"):
                cmd.extend(["-e", str(args["engine"])])
            if args.get("exhaustiveness") is not None:
                cmd.extend(["--exhaustiveness", str(int(args["exhaustiveness"]))])
            if args.get("num_modes") is not None:
                cmd.extend(["--num-modes", str(int(args["num_modes"]))])
            if args.get("seed") is not None:
                cmd.extend(["--seed", str(int(args["seed"]))])
            if args.get("cpu") is not None:
                cmd.extend(["-c", str(int(args["cpu"]))])
            if args.get("out_dir"):
                cmd.extend(["-o", str(args["out_dir"])])
            if args.get("bundle"):
                cmd.append("--bundle")
            rc, data = _run_cli_json_captured(cmd)
            return rc == 0, data

        if name == "dockstudio_screen":
            cmd = _build_screen_argv(args)
            remediation_info: dict[str, Any] | None = None
            if args.get("apply_remediation_from"):
                extra, remediation_info = _resolve_remediation_overrides(
                    Path(str(args["apply_remediation_from"])), Path(str(args["out_dir"]))
                )
                cmd.extend(extra)
            rc, data = _run_cli_json_captured(cmd)
            if remediation_info is not None and isinstance(data, dict):
                data["applied_remediation"] = remediation_info
            return rc == 0, data

        if name == "dockstudio_al_screen":
            cmd = _build_al_screen_argv(args)
            rc, data = _run_cli_json_captured(cmd)
            return rc == 0, data

        if name == "dockstudio_ensemble_screen":
            cmd = _build_ensemble_screen_argv(args)
            rc, data = _run_cli_json_captured(cmd)
            return rc == 0, data

        if name == "dockstudio_ensemble_screen_start":
            cmd = _build_ensemble_screen_argv(args)
            info = TASK_MANAGER.start_cli_task(
                "ensemble-screen",
                cmd,
                Path(str(args["out_dir"])),
                gpu_id=args.get("gpu_id"),
            )
            return bool(info.get("ok", False)), info

        if name == "dockstudio_screen_start":
            cmd = _build_screen_argv(args)
            remediation_info = None
            if args.get("apply_remediation_from"):
                extra, remediation_info = _resolve_remediation_overrides(
                    Path(str(args["apply_remediation_from"])), Path(str(args["out_dir"]))
                )
                cmd.extend(extra)
            info = TASK_MANAGER.start_cli_task(
                "screen",
                cmd,
                Path(str(args["out_dir"])),
                gpu_id=args.get("gpu_id"),
            )
            if remediation_info is not None:
                info["applied_remediation"] = remediation_info
            return bool(info.get("ok", False)), info

        if name == "dockstudio_al_screen_start":
            cmd = _build_al_screen_argv(args)
            info = TASK_MANAGER.start_cli_task(
                "al-screen",
                cmd,
                Path(str(args["out_dir"])),
                gpu_id=args.get("gpu_id"),
            )
            return bool(info.get("ok", False)), info

        if name == "dockstudio_task_list":
            return TASK_MANAGER.list_tasks(
                status=args.get("status"),
                limit=int(args.get("limit", 50)),
            )

        if name == "dockstudio_audit":
            rc, data = _run_cli_json_captured(["audit", str(args["path"]), "--json"])
            return rc == 0, data

        if name == "dockstudio_cross_validate":
            cmd = ["cross-validate"]
            for spec in args.get("runs") or []:
                cmd.extend(["--run", str(spec)])
            cmd.extend(["--out", str(args["out_dir"]), "--json"])
            if args.get("top_n") is not None:
                cmd.extend(["--top-n", str(int(args["top_n"]))])
            if args.get("max_spread") is not None:
                cmd.extend(["--max-spread", str(float(args["max_spread"]))])
            rc, data = _run_cli_json_captured(cmd)
            return rc == 0, data

        if name == "dockstudio_export_md":
            cmd = ["export-md", "--receptor", str(args["receptor_path"]), "--ligands"]
            cmd.extend(str(p) for p in (args.get("ligand_paths") or []))
            cmd.extend(["--out", str(args["out_dir"]), "--json"])
            if args.get("chain"):
                cmd.extend(["--chain", str(args["chain"])])
            if args.get("posecheck_gate"):
                cmd.extend(["--posecheck-gate", str(args["posecheck_gate"])])
            rc, data = _run_cli_json_captured(cmd)
            return rc == 0, data

        if name == "dockstudio_md_analyze":
            cmd = ["md-analyze", "--rmsf", str(args["rmsf_path"]), "--json"]
            if args.get("timeseries_path"):
                cmd.extend(["--timeseries", str(args["timeseries_path"])])
            if args.get("core"):
                cmd.extend(["--core", str(args["core"])])
            if args.get("exclude"):
                cmd.extend(["--exclude", str(args["exclude"])])
            if args.get("hinge"):
                cmd.extend(["--hinge", str(args["hinge"])])
            if args.get("window"):
                cmd.extend(["--window", str(args["window"])])
            if args.get("mapping_path"):
                cmd.extend(["--mapping", str(args["mapping_path"])])
            rc, data = _run_cli_json_captured(cmd)
            return rc == 0, data

        if name == "dockstudio_report":
            cmd = ["report", str(args["run_dir"]), "--json"]
            if args.get("out_dir"):
                cmd.extend(["--out", str(args["out_dir"])])
            if args.get("top_n") is not None:
                cmd.extend(["--top-n", str(int(args["top_n"]))])
            if args.get("cocrystal_path"):
                cmd.extend(["--cocrystal", str(args["cocrystal_path"])])
            if args.get("receptor_path"):
                cmd.extend(["--receptor", str(args["receptor_path"])])
            if args.get("cross_val_path"):
                cmd.extend(["--cross-val", str(args["cross_val_path"])])
            if args.get("boltz_csv"):
                cmd.extend(["--boltz-csv", str(args["boltz_csv"])])
            if args.get("boltz_dir"):
                cmd.extend(["--boltz-dir", str(args["boltz_dir"])])
            if args.get("no_plip"):
                cmd.append("--no-plip")
            if args.get("no_2d"):
                cmd.append("--no-2d")
            if args.get("pse"):
                cmd.append("--pse")
            rc, data = _run_cli_json_captured(cmd)
            return rc == 0, data

        if name == "dockstudio_task_status":
            return TASK_MANAGER.get_status(
                task_id=args.get("task_id"),
                run_dir=args.get("run_dir"),
                tail_lines=int(args.get("tail_lines", 20)),
            )

        if name == "dockstudio_task_cancel":
            return TASK_MANAGER.cancel(
                task_id=args.get("task_id"),
                run_dir=args.get("run_dir"),
            )

        if name == "dockstudio_verify":
            cmd = ["verify", str(args["path"]), "--json"]
            if args.get("recalculate"):
                cmd.append("--recalculate")
            rc, data = _run_cli_json_captured(cmd)
            return rc == 0, data

        return False, {"ok": False, "error": f"Unknown MCP tool: {name!r}"}
    except Exception as exc:
        return False, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _read_dynamic_resource(uri: str) -> tuple[bool, dict[str, Any] | str]:
    if uri == "dockstudio://schema/data-dictionary":
        return True, {
            "delivery_bundle_dictionary": DATA_DICTIONARY,
            "screening_funnel_dictionary": SCREENING_DATA_DICTIONARY,
        }
    if uri == "dockstudio://system/accel-status":
        return True, accel_status()

    m_manifest = re.match(r"^dockstudio://tasks/([^/]+)/manifest$", uri)
    if m_manifest:
        task_id = m_manifest.group(1)
        ok, st = TASK_MANAGER.get_status(task_id=task_id, tail_lines=0)
        if not ok:
            return False, str(st.get("error") or f"Task not found: {task_id}")
        try:
            validate_mcp_path(str(st["run_dir"]))
        except PathSandboxError as exc:
            return False, str(exc)
        return True, {
            "task_id": task_id,
            "status": st.get("status"),
            "run_dir": st.get("run_dir"),
            "manifest": st.get("manifest_summary"),
        }

    m_top = re.match(r"^dockstudio://tasks/([^/]+)/top/(\d+)$", uri)
    if m_top:
        task_id, n_str = m_top.group(1), m_top.group(2)
        ok, st = TASK_MANAGER.get_status(task_id=task_id, tail_lines=0)
        if not ok:
            return False, str(st.get("error") or f"Task not found: {task_id}")
        try:
            rdir = validate_mcp_path(str(st["run_dir"]))
        except PathSandboxError as exc:
            return False, str(exc)
        limit = max(1, min(int(n_str), 200))
        return True, inspect_screening_run(rdir, view="top", limit=limit, pocket_probe=False)

    m_lig = re.match(r"^dockstudio://tasks/([^/]+)/ligand/([^/]+)$", uri)
    if m_lig:
        task_id, lig_id = m_lig.group(1), m_lig.group(2)
        ok, st = TASK_MANAGER.get_status(task_id=task_id, tail_lines=0)
        if not ok:
            return False, str(st.get("error") or f"Task not found: {task_id}")
        try:
            rdir = validate_mcp_path(str(st["run_dir"]))
        except PathSandboxError as exc:
            return False, str(exc)
        return True, inspect_screening_run(
            rdir, view="ligand", ligand_id=lig_id, pocket_probe=False
        )

    return False, f"Unknown resource URI: {uri}"


def handle_jsonrpc_message(
    msg: dict[str, Any],
    *,
    progress_cb: Callable[[Any, float, float, str], None] | None = None,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request/notification and return response dict (or None for notifications)."""
    method = str(msg.get("method") or "")
    msg_id = msg.get("id")
    is_notification = "id" not in msg

    if is_notification:
        return None

    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

    if method == "initialize":
        client_ver = str(params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION)
        negotiated = (
            client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
        )
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "prompts": {"listChanged": False},
                },
                "serverInfo": {
                    "name": "dockstudio-mcp",
                    "version": __version__,
                },
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": list(MCP_TOOLS)}}

    if method == "tools/call":
        tool_name = str(params.get("name") or "")
        known_names = {t["name"] for t in MCP_TOOLS}
        if tool_name not in known_names:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32602, "message": f"Unknown tool: {tool_name}"},
            }
        tool_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        progress_token = meta.get("progressToken")
        if progress_token is not None and progress_cb is not None:
            progress_cb(progress_token, 0.0, 100.0, f"starting {tool_name}")
        ok, result_obj = dispatch_mcp_tool(tool_name, tool_args)
        if progress_token is not None and progress_cb is not None:
            progress_cb(
                progress_token,
                100.0,
                100.0,
                f"finished {tool_name} ({'ok' if ok else 'error'})",
            )
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(result_obj, ensure_ascii=False, indent=2),
                    }
                ],
                "structuredContent": result_obj,
                "isError": not ok,
            },
        }

    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"resources": list(MCP_RESOURCES)}}

    if method == "resources/templates/list":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"resourceTemplates": list(MCP_RESOURCE_TEMPLATES)},
        }

    if method == "resources/read":
        uri = str(params.get("uri") or "")
        ok_res, payload_or_err = _read_dynamic_resource(uri)
        if not ok_res:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32602, "message": str(payload_or_err)},
            }
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(payload_or_err, ensure_ascii=False, indent=2),
                    }
                ]
            },
        }

    if method == "prompts/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"prompts": list(MCP_PROMPTS)}}

    if method == "prompts/get":
        pname = str(params.get("name") or "")
        pargs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        spec = next((p for p in MCP_PROMPTS if p["name"] == pname), None)
        if spec is None:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32602, "message": f"Unknown prompt: {pname}"},
            }
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "description": spec["description"],
                "messages": _render_prompt_messages(pname, pargs),
            },
        }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_next_rpc(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    """Read one JSON-RPC message supporting both newline-delimited JSON and Content-Length framing."""
    while True:
        line = stream.readline()
        if not line:
            return None, "eof"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            # Consume remaining headers until blank line
            while True:
                hline = stream.readline()
                if not hline or not hline.strip():
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf-8")), "content-length"
        return json.loads(stripped.decode("utf-8")), "newline"


def _write_rpc(stream: BinaryIO, payload: dict[str, Any], framing: str) -> None:
    if framing == "content-length":
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stream.write(header + raw)
    else:
        raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        stream.write(raw)
    stream.flush()


def serve_mcp_stdio(
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
) -> int:
    """Run the MCP JSON-RPC 2.0 server loop over `stdio`."""
    reader = in_stream if in_stream is not None else sys.stdin.buffer
    writer = out_stream if out_stream is not None else sys.stdout.buffer
    write_lock = threading.Lock()

    while True:
        try:
            msg, framing = _read_next_rpc(reader)
        except json.JSONDecodeError as exc:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            with write_lock:
                _write_rpc(writer, err_resp, "newline")
            continue
        if msg is None:
            break

        def _emit_progress(
            token: Any,
            progress: float,
            total: float,
            message: str,
            _framing: str = framing,
        ) -> None:
            note = {
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {
                    "progressToken": token,
                    "progress": progress,
                    "total": total,
                    "message": message,
                },
            }
            with write_lock:
                _write_rpc(writer, note, _framing)

        resp = handle_jsonrpc_message(msg, progress_cb=_emit_progress)
        if resp is not None:
            with write_lock:
                _write_rpc(writer, resp, framing)
    return 0


def run_mcp_command(
    *,
    list_tools: bool = False,
    call_tool: str | None = None,
    args_json: str | None = None,
    json_output: bool = False,
) -> int:
    """CLI handler for ``dockstudio mcp``."""
    if list_tools:
        payload = {
            "server": "dockstudio-mcp",
            "version": __version__,
            "protocol_versions": list(SUPPORTED_PROTOCOL_VERSIONS),
            "n_tools": len(MCP_TOOLS),
            "tools": list(MCP_TOOLS),
            "resources": list(MCP_RESOURCES),
            "resourceTemplates": list(MCP_RESOURCE_TEMPLATES),
            "prompts": list(MCP_PROMPTS),
            "accelerator": accel_status(),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if call_tool:
        try:
            parsed_args = json.loads(args_json) if args_json else {}
            if not isinstance(parsed_args, dict):
                raise TypeError("--args JSON 顶层必须为对象 (object)")
        except (ValueError, TypeError) as exc:
            err = {"ok": False, "exit_code": 2, "error": f"非法 --args JSON: {exc}"}
            if json_output:
                print(json.dumps(err, ensure_ascii=False))
            else:
                print(err["error"], file=sys.stderr)
            return 2
        ok, res = dispatch_mcp_tool(call_tool, parsed_args)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    return serve_mcp_stdio()

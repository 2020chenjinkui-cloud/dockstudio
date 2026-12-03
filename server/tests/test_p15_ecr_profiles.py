"""P1.5 §9.2.3: Natural-product / large-scaffold OOD-aware ECR profile rebalancing."""

from __future__ import annotations

import pytest

from dockstudio.analysis.scoring_rigor import (
    DEFAULT_ECR_WEIGHTS,
    ECR_PROFILE_WEIGHTS,
    compute_exponential_consensus_ranking,
    resolve_ecr_profile_weights,
)
from dockstudio.cli.commands.screen import resolve_ecr_profile, resolve_ecr_weights
from dockstudio.core.screen_runner import ScreeningRunner
from dockstudio.models import (
    ECR_PROFILE_DEFAULT,
    ECR_PROFILE_KINASE,
    ECR_PROFILE_NATURAL_PRODUCT,
    ScreeningCandidateRow,
    ScreeningConfig,
)


def test_ecr_profile_presets_and_overrides() -> None:
    p_def, w_def = resolve_ecr_profile_weights(ECR_PROFILE_DEFAULT)
    assert p_def == ECR_PROFILE_DEFAULT
    assert w_def == DEFAULT_ECR_WEIGHTS

    p_np, w_np = resolve_ecr_profile_weights(ECR_PROFILE_NATURAL_PRODUCT)
    assert p_np == ECR_PROFILE_NATURAL_PRODUCT
    assert w_np["cnn_score"] == pytest.approx(0.10)
    assert w_np["plip_motif_score"] == pytest.approx(0.30)
    assert sum(w_np.values()) == pytest.approx(1.0)

    p_kin, w_kin = resolve_ecr_profile_weights(ECR_PROFILE_KINASE)
    assert p_kin == ECR_PROFILE_KINASE
    assert w_kin["plip_motif_score"] == pytest.approx(0.35)
    assert sum(w_kin.values()) == pytest.approx(1.0)

    # Explicit custom weights override the profile weights while keeping profile name.
    p_ov, w_ov = resolve_ecr_profile_weights(ECR_PROFILE_NATURAL_PRODUCT, "sile=1")
    assert p_ov == ECR_PROFILE_NATURAL_PRODUCT
    assert w_ov == {"sile": 1.0}


def test_cli_ecr_profile_auto_selects_natural_product_under_tcm_mode() -> None:
    assert resolve_ecr_profile(None, tcm_mode=True) == ECR_PROFILE_NATURAL_PRODUCT
    assert resolve_ecr_profile(None, tcm_mode=False) == ECR_PROFILE_DEFAULT
    assert resolve_ecr_profile("kinase", tcm_mode=True) == ECR_PROFILE_KINASE
    assert resolve_ecr_weights(None) == {}


def test_natural_product_profile_fixes_hecogenin_vs_cafestol_ood_cnn_bias() -> None:
    """Real MKK4 20ns MD data: (+)-Hecogenin (bidentate, CNN=0.3749) > Cafestol (monodentate, CNN=0.9139)."""
    hecogenin = ScreeningCandidateRow(
        ligand_id="hecogenin",
        ligand_name="(+)-Hecogenin",
        affinity_mean=-9.872,
        affinity_corrected=-9.872,
        sile=3.17,
        lle=2.7,
        cnn_score=0.3749,
        anchor_match_ratio=0.75,
        plip_motif_score=1.0,
        plip_bidentate_hit=True,
    )
    cafestol = ScreeningCandidateRow(
        ligand_id="cafestol",
        ligand_name="Cafestol",
        affinity_mean=-8.888,
        affinity_corrected=-8.888,
        sile=3.33,
        lle=3.5,
        cnn_score=0.9139,
        anchor_match_ratio=0.50,
        plip_motif_score=0.35,
        plip_bidentate_hit=False,
    )

    runner = ScreeningRunner.__new__(ScreeningRunner)
    runner.config = ScreeningConfig(ecr_profile=ECR_PROFILE_NATURAL_PRODUCT)
    assert runner._ecr_weights() == ECR_PROFILE_WEIGHTS[ECR_PROFILE_NATURAL_PRODUCT]

    ranked = compute_exponential_consensus_ranking(
        [cafestol, hecogenin],
        weights=runner._ecr_weights(),
    )
    assert [c.ligand_id for c in ranked] == ["hecogenin", "cafestol"]
    assert ranked[0].ecr_rank == 1

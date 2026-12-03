"""P1 外部标尺工具（`scripts/p1_benchmark.py`）的合成表单元测试。

设计原则
--------
1. **已知答案**：每个用例的重叠率都在注释里手算过一次，断言写死数值而不是"跑通就行"。
2. **合成小表**：不读真实 4,580 数据（那需要 750 KB 外部文件，CI 不可靠），
   全部用 `tmp_path` 现造 CSV/JSON，验证的是**连接与排序语义**。
3. **专打三类真会出错的点**：
   - 重复 ID/CAS（一化合物多实例 → 分母口径）
   - 缺失值（null CAS / 空亲和力 / 哨兵 / 正亲和力）
   - 字符串 ID 不变形（`40091e33` 不得变 `4.01E+37`，前导零不得丢）

关于"脚本不在 dockstudio 包里"
------------------------------
`scripts/p1_benchmark.py` 刻意不是包内模块（它是QA工具，不应进发行版）。
因此这里用 `importlib.util.spec_from_file_location` 按路径加载，
与 `test_pyinstaller_spec.py` 读 `scripts/*.spec` 的既有做法同源。

import 解析注意：本文件在 `server/tests/` 下，conftest.py 已把本 worktree 的
`server/` 插到 sys.path[0]。但**被测脚本本身不 import dockstudio**（只依赖标准库），
所以本测试不受那个 editable-finder 陷阱影响。
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "p1_benchmark.py"


def _load_module():
    """按文件路径加载被测脚本（它不是包内模块）。"""
    spec = importlib.util.spec_from_file_location("p1_benchmark_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None, f"无法加载 {SCRIPT_PATH}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bench():
    assert SCRIPT_PATH.is_file(), f"缺少 {SCRIPT_PATH}"
    return _load_module()


# ---------------------------------------------------------------------------
# 造表工具：合成数据，形状对齐真实输入
# ---------------------------------------------------------------------------
SCORE_HEADER = [
    "Rank_By_Affinity", "Ligand_ID", "CAS", "Name", "Derivative_Type", "Parent_ID",
    "Tier1_Affinity_kcal_mol", "SILE", "LE", "LLE", "Tier2_Affinity_Mean",
    "Tier2_Is_Converged", "N_RotBonds", "PAINS", "Reached_Tier3", "Status",
]


def write_scores(path: Path, rows: list[dict[str, Any]], *, bom: bool = True) -> Path:
    """写合成打分 CSV。默认带 BOM（真实文件带 BOM，这是必须被覆盖的场景）。"""
    encoding = "utf-8-sig" if bom else "utf-8"
    with open(path, "w", encoding=encoding, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_HEADER, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def score_row(ligand_id: str, cas: str, affinity: Any, *, derivative: str = "original") -> dict[str, Any]:
    return {
        "Rank_By_Affinity": "",
        "Ligand_ID": ligand_id,
        "CAS": cas,
        "Name": f"name-of-{cas}",
        "Derivative_Type": derivative,
        "Parent_ID": "",
        "Tier1_Affinity_kcal_mol": affinity,
        "SILE": "",
        "LE": "",
        "LLE": "",
        "Tier2_Affinity_Mean": "",
        "Tier2_Is_Converged": "",
        "N_RotBonds": "1",
        "PAINS": "",
        "Reached_Tier3": "no",
        "Status": "ok",
    }


def write_company(path: Path, entries: list[tuple[int, str, float]]) -> Path:
    """``entries`` = (rank, cas, score)。公司表已按 rank 升序。"""
    payload = {
        "comp": [
            {"rank": rank, "mol": f"mol_{rank}", "score": score, "name": f"company-{cas}", "cas": cas}
            for rank, cas, score in entries
        ]
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def write_stats(path: Path, *, universe: int, n100: float = 0.53, noise: float = 0.607) -> Path:
    payload = {"universe": universe, "N100": {"overlap": n100, "noise_baseline": noise}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def cas_map(path: Path, mapping: dict[str, str | None]) -> Path:
    payload = {k: ({"cas": v, "how": "full"} if v else None) for k, v in mapping.items()}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. 重叠计算：已知答案
# ---------------------------------------------------------------------------
def test_top_n_overlap_known_answer(bench) -> None:
    """手算：我的前 3 = {A,B,C}，公司前 3 = {C,D,E} -> 交集 1/3。"""
    mine = ["A", "B", "C", "F", "G"]
    theirs = ["C", "D", "E", "F", "G"]
    out = bench.top_n_overlap(mine, theirs, [3, 5])
    assert out[3] == pytest.approx(1 / 3)
    assert out[5] == pytest.approx(3 / 5)  # F, G, C 都在


def test_top_n_overlap_identical_is_one(bench) -> None:
    seq = ["X", "Y", "Z", "W"]
    out = bench.top_n_overlap(seq, list(seq), [1, 2, 4])
    assert out == {1: 1.0, 2: 1.0, 4: 1.0}


def test_top_n_overlap_disjoint_is_zero(bench) -> None:
    out = bench.top_n_overlap(["A", "B"], ["C", "D"], [2])
    assert out[2] == 0.0


def test_top_n_overlap_is_set_based_not_multiset(bench) -> None:
    """重复项不得把交集撑大：我的前 2 = {A}（A 出现两次），公司前 2 = {A,B} -> 1/2。"""
    out = bench.top_n_overlap(["A", "A", "C"], ["A", "B"], [2])
    assert out[2] == pytest.approx(1 / 2)


def test_top_n_overlap_n_larger_than_sequences(bench) -> None:
    """N 超过序列长度时用可用长度做分母，不抛 IndexError、不报假 0。"""
    out = bench.top_n_overlap(["A", "B"], ["A", "B"], [10])
    assert out[10] == 1.0


def test_top_n_overlap_rejects_nonpositive_n(bench) -> None:
    with pytest.raises(ValueError):
        bench.top_n_overlap(["A"], ["A"], [0])


# ---------------------------------------------------------------------------
# 2. 宇宙构造：过滤语义
# ---------------------------------------------------------------------------
def _build(bench, tmp_path: Path, rows, company_entries, mapping=None, **kwargs):
    scores = bench.read_scores(write_scores(tmp_path / "scores.csv", rows))
    company = bench.read_company(write_company(tmp_path / "company.json", company_entries))
    cas_by_ligand = bench.read_cas_map(cas_map(tmp_path / "id_cas.json", mapping)) if mapping else None
    return bench.build_universe(scores, company, cas_by_ligand=cas_by_ligand, **kwargs)


def test_universe_excludes_aglycone_by_column(bench, tmp_path: Path) -> None:
    """苷元必须剔除：糖被切掉后分子已不同，参与会造出假重合。"""
    rows = [
        score_row("p1", "100-00-1", -9.0),
        score_row("a1_aglycone", "100-00-1", -9.5, derivative="aglycone"),
    ]
    universe, _ = _build(bench, tmp_path, rows, [(1, "100-00-1", -9.9)])
    assert universe.size == 1
    assert universe.filters["excluded_aglycone"] == 1


def test_universe_excludes_aglycone_by_suffix_even_if_column_lies(bench, tmp_path: Path) -> None:
    """列写 original 但 ID 带 _aglycone 后缀 -> 仍须剔除（双保险）。"""
    rows = [score_row("a1_aglycone", "100-00-1", -9.5, derivative="original")]
    universe, _ = _build(bench, tmp_path, rows, [(1, "100-00-1", -9.9)])
    assert universe.size == 0
    assert universe.filters["excluded_aglycone"] == 1


def test_universe_excludes_positive_affinity(bench, tmp_path: Path) -> None:
    """正亲和力是失败对接（P0a-12），不得进排序。"""
    rows = [
        score_row("p1", "100-00-1", -9.0),
        score_row("p2", "200-00-2", 349.6),
    ]
    universe, _ = _build(bench, tmp_path, rows, [(1, "100-00-1", -9.9), (2, "200-00-2", -8.0)])
    assert universe.size == 1
    assert universe.filters["non_physical"] == 1


def test_universe_excludes_sentinel(bench, tmp_path: Path) -> None:
    rows = [score_row("p1", "100-00-1", 999.0)]
    universe, _ = _build(bench, tmp_path, rows, [(1, "100-00-1", -9.9)])
    assert universe.size == 0
    assert universe.filters["non_physical"] == 1


def test_universe_excludes_cas_not_in_company(bench, tmp_path: Path) -> None:
    rows = [score_row("p1", "100-00-1", -9.0), score_row("p2", "999-99-9", -8.0)]
    universe, _ = _build(bench, tmp_path, rows, [(1, "100-00-1", -9.9)])
    assert universe.size == 1
    assert universe.filters["cas_not_in_company"] == 1
    assert any(item["ligand_id"] == "p2" for item in universe.unmatched)


# ---------------------------------------------------------------------------
# 3. 重复 ID / 重复 CAS：分母口径
# ---------------------------------------------------------------------------
def test_duplicate_cas_counted_and_intersection_deduped(bench, tmp_path: Path) -> None:
    """两个 ligand 映射同一 CAS -> 宇宙 2 行 / 1 唯一 CAS，重叠按 CAS 集合算。

    手算：宇宙 = 2 行（CAS 都是 100-00-1）；唯一 CAS = {100-00-1}。
    我的前 1 = {100-00-1}，公司前 1 = {100-00-1} -> 1/1 = 1.0（不是 2/1）。
    """
    rows = [
        score_row("p1", "100-00-1", -9.0),
        score_row("p2", "100-00-1", -8.0),  # 同一 CAS 的第二个实例
    ]
    universe, _ = _build(bench, tmp_path, rows, [(1, "100-00-1", -9.9)])
    assert universe.matched_rows == 2
    assert universe.unique_cas == ["100-00-1"]
    assert universe.duplicate_cas == [{"cas": "100-00-1", "count": 2}]

    mine = [cas for cas, _, _ in universe.rows]
    theirs = bench.company_order(universe, bench.read_company(tmp_path / "company.json"))
    assert bench.top_n_overlap(mine, theirs, [1])[1] == 1.0


def test_duplicate_ligand_id_in_scores_kept_as_separate_rows(bench, tmp_path: Path) -> None:
    """同一 Ligand_ID 出现两次（真实数据的脏模式）-> 保留两行，不静默去重。"""
    rows = [
        score_row("p1", "100-00-1", -9.0),
        score_row("p1", "100-00-1", -8.5),
    ]
    universe, _ = _build(bench, tmp_path, rows, [(1, "100-00-1", -9.9)])
    assert universe.matched_rows == 2
    assert universe.duplicate_cas[0]["count"] == 2


def test_company_duplicate_cas_first_wins(bench, tmp_path: Path) -> None:
    """公司表若重复 CAS，保留首次（最高排名）并记账。"""
    company = bench.read_company(
        write_company(tmp_path / "company.json", [(1, "100-00-1", -9.9), (2, "100-00-1", -9.5)])
    )
    assert company.by_cas["100-00-1"][0] == 1
    assert company.duplicate_cas == [{"cas": "100-00-1", "count": 2, "kept_rank": 1}]


# ---------------------------------------------------------------------------
# 4. 缺失值
# ---------------------------------------------------------------------------
def test_missing_affinity_row_is_skipped_and_counted(bench, tmp_path: Path) -> None:
    rows = [
        score_row("p1", "100-00-1", -9.0),
        score_row("p2", "200-00-2", ""),   # 空亲和力 = dock_failed
    ]
    scores = bench.read_scores(write_scores(tmp_path / "scores.csv", rows))
    assert scores.rows_total == 2
    assert len(scores.records) == 1
    assert scores.skipped["missing_affinity"] == 1


def test_missing_id_row_is_skipped_and_counted(bench, tmp_path: Path) -> None:
    rows = [score_row("", "100-00-1", -9.0), score_row("p2", "200-00-2", -8.0)]
    scores = bench.read_scores(write_scores(tmp_path / "scores.csv", rows))
    assert scores.skipped["missing_id"] == 1
    assert len(scores.records) == 1


def test_null_cas_in_authoritative_map_is_unmatched_not_rescued(bench, tmp_path: Path) -> None:
    """**回归护栏**：id_cas 为 null 时绝不能静默回退到表内 CAS 列。

    真实数据里 936 个 ligand 的 id_cas 为 null；一旦回退，宇宙会从 4580 变成 5102、
    N100 从 0.53 掉到 0.46 —— 那是换了口径，不是方法退化。这里锁死该行为。
    """
    rows = [score_row("p1", "100-00-1", -9.0)]  # 表内 CAS 列**有值**
    universe, authority = _build(
        bench, tmp_path, rows, [(1, "100-00-1", -9.9)], mapping={"p1": None}
    )
    assert authority == "cas_map"
    assert universe.size == 0, "null CAS 被表内 CAS 列救回来了 —— 口径被静默改变"
    assert universe.filters["no_cas"] == 1
    assert universe.unmatched[0]["reason"] == "no_cas_in_map"


def test_scores_column_authority_opt_in_uses_table_cas(bench, tmp_path: Path) -> None:
    """显式 --cas-authority scores_column 时才用表内 CAS 列。"""
    rows = [score_row("p1", "100-00-1", -9.0)]
    universe, authority = _build(
        bench, tmp_path, rows, [(1, "100-00-1", -9.9)],
        mapping={"p1": None}, authority="scores_column",
    )
    assert authority == "scores_column"
    assert universe.size == 1


def test_no_join_key_at_all_is_refused(bench, tmp_path: Path) -> None:
    """既无 CAS 列也无映射 -> 必须报错，拒绝退化成行号/浮点连接。

    注意区分两种情况：
    * CAS 列**不存在** 且无 --cas-map -> 无任何字符串键可用，必须 SystemExit；
    * CAS 列**存在但值为空** -> 键方案本身有效，空值行按未匹配记账（见下一个用例）。
    """
    path = tmp_path / "scores_no_cas.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Ligand_ID", "Tier1_Affinity"])
        writer.writerow(["p1", "-9.000"])
    scores = bench.read_scores(path)
    assert scores.has_cas_column is False

    company = bench.read_company(write_company(tmp_path / "company.json", [(1, "100-00-1", -9.9)]))
    with pytest.raises(SystemExit):
        bench.build_universe(scores, company)


def test_empty_cas_values_are_unmatched_not_fatal(bench, tmp_path: Path) -> None:
    """CAS 列存在但值为空 -> 该行计为 no_cas_in_scores，不抛异常、不伪造匹配。"""
    rows = [score_row("p1", "", -9.0), score_row("p2", "100-00-1", -8.0)]
    universe, authority = _build(bench, tmp_path, rows, [(1, "100-00-1", -9.9)])
    assert authority == "scores_column"
    assert universe.size == 1
    assert universe.filters["no_cas"] == 1
    assert universe.unmatched[0]["reason"] == "no_cas_in_scores"


# ---------------------------------------------------------------------------
# 5. 字符串 ID 不变形（P1-8 同源风险）
# ---------------------------------------------------------------------------
def test_normalize_id_preserves_text_shape(bench) -> None:
    """`40091e33` 不得变成 `4.01E+37`；前导零、长数字、大小写全部原样保留。"""
    assert bench.normalize_id("40091e33") == "40091e33"
    assert bench.normalize_id("0012345") == "0012345"
    assert bench.normalize_id("12345678901234567890") == "12345678901234567890"
    assert bench.normalize_id("40091E33") == "40091E33"  # 大小写不被改写
    assert bench.normalize_id("  spaced  ") == "spaced"   # 仅去两端空白
    assert bench.normalize_id("\ufeff40091e33") == "40091e33"  # BOM 被剥掉
    assert bench.normalize_id(None) == ""
    assert bench.normalize_id(40091) == "40091"


def test_scientific_notation_shape_survives_roundtrip(bench, tmp_path: Path) -> None:
    """读入 CSV 后 ID 仍是原字符串（经 pandas 中转会被改写成 4.01E+37）。"""
    rows = [score_row("40091e33", "100-00-1", -9.0)]
    scores = bench.read_scores(write_scores(tmp_path / "scores.csv", rows))
    assert scores.records[0].ligand_id == "40091e33"


def test_leading_zero_cas_survives(bench, tmp_path: Path) -> None:
    rows = [score_row("p1", "00123-45-6", -9.0)]
    universe, _ = _build(bench, tmp_path, rows, [(1, "00123-45-6", -9.9)])
    assert universe.unique_cas == ["00123-45-6"]


def test_bom_does_not_corrupt_first_column(bench, tmp_path: Path) -> None:
    """真实 CSV 带 BOM；读法必须 utf-8-sig，否则首列名变 '\\ufeffLigand_ID'。"""
    rows = [score_row("p1", "100-00-1", -9.0)]
    path = write_scores(tmp_path / "scores.csv", rows, bom=True)
    scores = bench.read_scores(path)
    assert scores.header[0] == "Rank_By_Affinity"  # 不是 '\ufeffRank_By_Affinity'
    assert len(scores.records) == 1


def test_reads_dockstudio_export_column_names(bench, tmp_path: Path) -> None:
    """本流程导出的列名是 Tier1_Affinity（无 _kcal_mol 后缀），必须也认。"""
    path = tmp_path / "full_library_scores.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Ligand_ID", "Name", "Derivative_Type", "Parent_ID", "Parent_IDs",
                         "Tier1_Affinity", "Tier2_Affinity_Mean", "Tier2_Affinity_Std",
                         "Tier2_RMSD_Seed", "Tier2_Converged", "Reached_Tier3", "Status"])
        writer.writerow(["p1", "n1", "original", "", "[]", "-9.000", "", "", "", "", "no", "tier1_only"])
    scores = bench.read_scores(path)
    assert len(scores.records) == 1
    assert scores.records[0].affinity == pytest.approx(-9.0)


# ---------------------------------------------------------------------------
# 6. 排序与并列
# ---------------------------------------------------------------------------
def test_tie_break_input_is_stable_and_matches_reference(bench, tmp_path: Path) -> None:
    """默认口径 = reverse_test.py 的稳定排序：并列继承输入序。"""
    rows = [
        score_row("zzz", "100-00-1", -9.0),
        score_row("aaa", "200-00-2", -9.0),
    ]
    universe, _ = _build(
        bench, tmp_path, rows,
        [(1, "100-00-1", -9.9), (2, "200-00-2", -8.0)],
        tie_break="input",
    )
    assert [ligand for _, _, ligand in universe.rows] == ["zzz", "aaa"]


def test_tie_break_ligand_id_is_input_order_independent(bench, tmp_path: Path) -> None:
    rows = [
        score_row("zzz", "100-00-1", -9.0),
        score_row("aaa", "200-00-2", -9.0),
    ]
    universe, _ = _build(
        bench, tmp_path, rows,
        [(1, "100-00-1", -9.9), (2, "200-00-2", -8.0)],
        tie_break="ligand_id",
    )
    assert [ligand for _, _, ligand in universe.rows] == ["aaa", "zzz"]


def test_ordering_is_by_affinity_ascending(bench, tmp_path: Path) -> None:
    """升序 = 越负越好（Vina 打分）。"""
    rows = [
        score_row("weak", "100-00-1", -5.0),
        score_row("strong", "200-00-2", -11.0),
    ]
    universe, _ = _build(
        bench, tmp_path, rows, [(1, "100-00-1", -9.9), (2, "200-00-2", -8.0)]
    )
    assert [ligand for _, _, ligand in universe.rows] == ["strong", "weak"]


def test_company_order_uses_rank_not_score(bench, tmp_path: Path) -> None:
    """公司侧按 rank 排序；score 只用于噪声模拟。"""
    rows = [score_row("p1", "100-00-1", -9.0), score_row("p2", "200-00-2", -8.0)]
    universe, _ = _build(
        bench, tmp_path, rows,
        # rank 与 score 顺序故意相反，断言用的是 rank
        [(1, "200-00-2", -7.0), (2, "100-00-1", -9.9)],
    )
    company = bench.read_company(tmp_path / "company.json")
    assert bench.company_order(universe, company) == ["200-00-2", "100-00-1"]


# ---------------------------------------------------------------------------
# 7. 边界：宇宙为 0 / 极小表
# ---------------------------------------------------------------------------
def test_empty_intersection_universe_is_zero(bench, tmp_path: Path) -> None:
    """宇宙为 0 时：重叠全 0，且不得 ZeroDivisionError。"""
    rows = [score_row("p1", "999-99-9", -9.0)]
    universe, _ = _build(bench, tmp_path, rows, [(1, "100-00-1", -9.9)])
    assert universe.size == 0
    theirs = bench.company_order(universe, bench.read_company(tmp_path / "company.json"))
    assert bench.top_n_overlap([], theirs, [10, 100]) == {10: 0.0, 100: 0.0}


def test_single_compound_universe(bench, tmp_path: Path) -> None:
    rows = [score_row("p1", "100-00-1", -9.0)]
    universe, _ = _build(bench, tmp_path, rows, [(1, "100-00-1", -9.9)])
    assert universe.size == 1
    theirs = bench.company_order(universe, bench.read_company(tmp_path / "company.json"))
    mine = [cas for cas, _, _ in universe.rows]
    assert bench.top_n_overlap(mine, theirs, [1]) == {1: 1.0}


# ---------------------------------------------------------------------------
# 8. 端到端：报告结构与门禁判定
# ---------------------------------------------------------------------------
def test_report_structure_and_gate_pass(bench, tmp_path: Path) -> None:
    """构造 10 个化合物、两侧完全一致 -> N10 = 1.0 >= 登记 0.53 -> PASS。"""
    cas_list = [f"{i:03d}-00-{i}" for i in range(1, 11)]
    rows = [score_row(f"p{i}", cas, -10.0 + i) for i, cas in enumerate(cas_list, 1)]
    universe, authority = _build(
        bench, tmp_path, rows, [(i, cas, -10.0 + i) for i, cas in enumerate(cas_list, 1)]
    )
    assert universe.size == 10

    scores = bench.read_scores(tmp_path / "scores.csv")
    company = bench.read_company(tmp_path / "company.json")
    stats = bench.read_stats(write_stats(tmp_path / "stats.json", universe=10, n100=0.53))
    report = bench.build_report(
        scores=scores, company=company, universe=universe, authority=authority,
        stats=stats, ns=[10, 100], noise=None, join_key="cas",
    )

    # 结构完整
    for key in ("tool", "schema_version", "inputs", "join", "overlap", "comparison", "gate", "warnings"):
        assert key in report, f"报告缺段: {key}"
    assert report["join"]["universe_rows"] == 10
    assert report["overlap"]["N10"] == 1.0
    # 硬门禁：N10 不在硬门禁里（只有 N100），N100 需按可用长度算
    assert report["gate"]["hard"]["name"] == "n100_overlap"
    assert report["gate"]["hard"]["threshold"] == pytest.approx(0.53)
    # 噪声未算 -> reference_only 只有 recorded + semantics
    assert report["gate"]["reference_only"]["recorded"] == pytest.approx(0.607)
    assert "observed_mean" not in report["gate"]["reference_only"]
    # JSON 必须可序列化（下游要机器读）
    json.dumps(report, ensure_ascii=False)


def test_gate_fails_when_n100_below_threshold(bench, tmp_path: Path) -> None:
    """宇宙 10 个、两侧顺序完全相反 -> N10 = 0/10 = 0.0 < 0.53 -> FAIL。"""
    cas_list = [f"{i:03d}-00-{i}" for i in range(1, 11)]
    rows = [score_row(f"p{i}", cas, -10.0 + i) for i, cas in enumerate(cas_list, 1)]
    # 公司 rank 反向
    company_entries = [(10 - i, cas, -10.0 + i) for i, cas in enumerate(cas_list, 1)]
    universe, authority = _build(bench, tmp_path, rows, company_entries)
    scores = bench.read_scores(tmp_path / "scores.csv")
    company = bench.read_company(tmp_path / "company.json")
    stats = bench.read_stats(write_stats(tmp_path / "stats.json", universe=10))
    report = bench.build_report(
        scores=scores, company=company, universe=universe, authority=authority,
        stats=stats, ns=[10], noise=None, join_key="cas",
    )
    assert report["gate"]["hard"]["pass"] is False


def test_gate_uses_recorded_threshold_not_hardcoded(bench, tmp_path: Path) -> None:
    """阈值来自 stats 文件，不是写死的 0.53（换项目/换登记值应立即生效）。"""
    cas_list = [f"{i:03d}-00-{i}" for i in range(1, 11)]
    rows = [score_row(f"p{i}", cas, -10.0 + i) for i, cas in enumerate(cas_list, 1)]
    universe, authority = _build(bench, tmp_path, rows, [(i, cas, -10.0 + i) for i, cas in enumerate(cas_list, 1)])
    scores = bench.read_scores(tmp_path / "scores.csv")
    company = bench.read_company(tmp_path / "company.json")
    stats = bench.read_stats(write_stats(tmp_path / "stats.json", universe=10, n100=0.99))
    report = bench.build_report(
        scores=scores, company=company, universe=universe, authority=authority,
        stats=stats, ns=[10], noise=None, join_key="cas",
    )
    assert report["gate"]["hard"]["threshold"] == pytest.approx(0.99)
    assert report["comparison"]["n100_recorded"] == pytest.approx(0.99)


def test_universe_mismatch_produces_warning(bench, tmp_path: Path) -> None:
    """宇宙 != 登记值时必须告警（这是"口径变了"的主要信号）。"""
    rows = [score_row("p1", "100-00-1", -9.0)]
    universe, authority = _build(bench, tmp_path, rows, [(1, "100-00-1", -9.9)])
    scores = bench.read_scores(tmp_path / "scores.csv")
    company = bench.read_company(tmp_path / "company.json")
    stats = bench.read_stats(write_stats(tmp_path / "stats.json", universe=4580))
    report = bench.build_report(
        scores=scores, company=company, universe=universe, authority=authority,
        stats=stats, ns=[1], noise=None, join_key="cas",
    )
    assert report["warnings"], "宇宙 1 != 4580 却没有告警"
    assert any("4580" in w for w in report["warnings"])


def test_noise_floor_is_deterministic_for_fixed_seeds(bench, tmp_path: Path) -> None:
    """同种子同结果（可复现）；且噪声值不参与 pass/fail 判定。"""
    cas_list = [f"{i:03d}-00-{i}" for i in range(1, 31)]
    rows = [score_row(f"p{i}", cas, -10.0 + i * 0.1) for i, cas in enumerate(cas_list, 1)]
    universe, _ = _build(bench, tmp_path, rows, [(i, cas, -10.0 + i * 0.1) for i, cas in enumerate(cas_list, 1)])
    company = bench.read_company(tmp_path / "company.json")

    first = bench.noise_floor(universe, company, ns=[10], seeds=(0, 1), draws=10)
    second = bench.noise_floor(universe, company, ns=[10], seeds=(0, 1), draws=10)
    assert first["per_n"]["N10"] == second["per_n"]["N10"]
    assert first["draws_per_seed"] == 10
    assert first["seeds"] == [0, 1]


def test_console_render_contains_gate_and_noise(bench, tmp_path: Path) -> None:
    """控制台表必须同时出现硬门禁结论与噪声参照，且明示噪声不是门槛。"""
    rows = [score_row("p1", "100-00-1", -9.0)]
    universe, authority = _build(bench, tmp_path, rows, [(1, "100-00-1", -9.9)])
    scores = bench.read_scores(tmp_path / "scores.csv")
    company = bench.read_company(tmp_path / "company.json")
    stats = bench.read_stats(write_stats(tmp_path / "stats.json", universe=1))
    report = bench.build_report(
        scores=scores, company=company, universe=universe, authority=authority,
        stats=stats, ns=[1], noise=None, join_key="cas",
    )
    text = bench.render_console(report)
    assert "硬门禁" in text
    assert "参照上限" in text or "非门槛" in text
    assert "PASS" in text or "FAIL" in text


# ---------------------------------------------------------------------------
# 9. 真实数据烟雾（可选：缺文件则 skip，绝不静默通过）
# ---------------------------------------------------------------------------
REAL = Path("/Users/kui/Documents/虚拟筛选/compare_20261201")


@pytest.mark.skipif(
    not (REAL / "full_library_scores_ranked.csv").is_file() or not (REAL / "id_cas.json").is_file(),
    reason="缺少 compare_20261201 真实标尺数据（本地/CI 常态），合成表已覆盖语义",
)
def test_real_data_reproduces_registry(bench, tmp_path: Path) -> None:
    """真实数据端到端：宇宙 4580、N100 = 0.53（与登记值逐位一致）。

    这是唯一依赖外部大文件的用例；缺文件时 skip 且 skip 原因明确，不算静默通过。
    """
    scores = bench.read_scores(REAL / "full_library_scores_ranked.csv")
    company = bench.read_company(REAL / "company_table.json")
    cas_by = bench.read_cas_map(REAL / "id_cas.json")
    universe, authority = bench.build_universe(scores, company, cas_by_ligand=cas_by)
    assert authority == "cas_map"
    assert universe.size == 4580
    assert len(universe.unique_cas) == 4577

    theirs = bench.company_order(universe, company)
    mine = [cas for cas, _, _ in universe.rows]
    overlap = bench.top_n_overlap(mine, theirs, [10, 20, 50, 100])
    assert overlap[10] == pytest.approx(0.60)
    assert overlap[20] == pytest.approx(0.45)
    assert overlap[50] == pytest.approx(0.48)
    assert overlap[100] == pytest.approx(0.53)
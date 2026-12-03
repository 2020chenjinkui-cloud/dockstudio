#!/usr/bin/env python
"""P1 外部标尺工具：4,580 共同化合物宇宙的 Top-N 重叠与噪声地板（只读，不进 dockstudio 包）。

背景
----
P1-8..P1-12 改的是**排序逻辑**，因此验收不能用"自我感觉更合理"，只能用外部标尺：
拿本流程自己的全库打分表，与公司交付的排名表，限制在**同一批化合物**上比 Top-N 重叠。

    compare_20261201/reverse_test_stats.json
        universe = 4580
        N100     = 0.53   <- 唯一硬门禁（确定性，无随机项）
        噪声地板  = 0.607  <- 参照上限，**不是**硬线（见下）

为什么噪声地板不能当硬线
------------------------
噪声地板的构造是「公司自己的分数 + Gaussian(sd=0.475) 后重排、200 次取平均」——
它天然是**随机量**。本脚本按 10 个种子 × 200 次复算，实测 N100 = 0.605 ± 0.036，
10 个种子的极差是 0.480–0.740。把 0.607 当硬线会让"同一份代码"随机地通过或失败。
所以：

    * 硬门禁只有一个：N100 观测重叠 >= 0.53（给定同一份输入，它是确定性的）。
    * 噪声地板只作参照：脚本同时报 mean / sd / min / max，从不据此判定 pass/fail。

连接键纪律（这是本工具最容易出错的地方）
----------------------------------------
**禁止**用行号、行序、浮点分数或"第 N 行对第 N 行"连接——两侧行序毫无关系。
连接键只能是**字符串**：

    cas       化合物 CAS 号（默认；`reverse_test.py` 的口径）
    ligand_id 本流程的 Ligand_ID（只能做自连接/报告，不能跨表）
    inchikey  InChIKey（需要两侧都提供；当前 company_table.json 没有该列，
              故在本仓库的真实数据上报告为 "unavailable" 而不是伪造匹配）

CAS 的**权威来源**必须显式指定，因为同一个化合物有两个不同的 CAS 字段，二者不等价：

    --cas-map id_cas.json   ← 结构推导（SMILES→骨架/全结构匹配），**4580 / N100=0.53 用的是这个**
    scores 表自带的 CAS 列   ← 注册表名字前缀（build_full_table.py: name.split("|")[0]）

实测差异（同一份真实数据）：

    authority            universe  N10    N20    N50    N100
    id_cas（结构推导）     4580      0.600  0.450  0.480  0.530   <- 与 reverse_test_stats.json 一致
    CSV CAS 列（注册表）    5102      0.600  0.450  0.460  0.460   <- 不可比，会假报倒退

570 个 ligand 的 CSV CAS 与 id_cas 不一致（CSV 侧往往是空或另一个编号），
用 CSV 列会把宇宙从 4580 撑到 5102 并把 N100 压到 0.46 —— **不是**方法退化，是连接键错了。
脚本因此把 authority 写进 JSON（`join.authority`），并在宇宙 != 4580 时告警。

用法
----
    cd /Volumes/e-pan/分子对接/dockstudio-p1/server     # 见下方 import 警告
    /Volumes/e-pan/分子对接/dockstudio/.venv/bin/python ../scripts/p1_benchmark.py \
        --scores "/Users/kui/Documents/虚拟筛选/compare_20261201/full_library_scores_ranked.csv" \
        --company "/Users/kui/Documents/虚拟筛选/compare_20261201/company_table.json" \
        --cas-map "/Users/kui/Documents/虚拟筛选/compare_20261201/id_cas.json" \
        --stats   "/Users/kui/Documents/虚拟筛选/compare_20261201/reverse_test_stats.json" \
        --json-out /tmp/p1_benchmark.json

退出码：0 = 硬门禁通过；1 = 硬门禁未通过；2 = 输入/结构错误（含宇宙不等于登记值）。

只读保证：本脚本**不写**任何输入文件；唯一的写入是 `--json-out` 指定的路径（可选）。

import 警告（P1 worktree 特有）
-------------------------------
仓库 `.venv` 用 setuptools editable 安装，其 finder 的 MAPPING 硬编码指向**主树**
`/…/dockstudio/server/dockstudio`。因此：
    * 在 worktree **根**裸跑 `python -c "import dockstudio"` 会静默加载主树 P0 代码；
    * 在 `server/` 下、或设 `PYTHONPATH=<worktree>/server`、或经 pytest（conftest.py 把本树
      `server/` 插到 sys.path[0]）都正确。
本脚本**刻意不 import dockstudio**（只依赖标准库），所以上述陷阱不影响它；
但任何需要 dockstudio 的手工脚本仍须遵守该纪律并打印 `dockstudio.__file__` 自证。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

#: 登记值（`reverse_test_stats.json`）。缺失时用这些兜底，但一定会写进 JSON。
RECORDED_UNIVERSE = 4580
RECORDED_N100 = 0.53
RECORDED_N100_NOISE = 0.607

#: 噪声模拟参数，与 `compare_20261201/reverse_fig.py` 一致。
NOISE_SD = 0.475
#: 复算默认规模：10 种子 × 200 次。种子越多 sd 估计越稳，耗时线性增长。
DEFAULT_NOISE_SEEDS = tuple(range(10))
DEFAULT_NOISE_DRAWS = 200

DEFAULT_NS = (10, 20, 50, 100, 200, 500, 1000)

#: tier-1 分数列的可能名字（本流程导出 vs 外部整理表）。
AFFINITY_COLUMNS = ("Tier1_Affinity", "Tier1_Affinity_kcal_mol")
CAS_COLUMNS = ("CAS", "Cas", "cas")
LIGAND_ID_COLUMNS = ("Ligand_ID", "LigandId", "ligand_id")
DERIVATIVE_COLUMNS = ("Derivative_Type", "derivative_type")

#: 与 DockStudio `screen_runner.FULL_LIBRARY_AFFINITY_SENTINEL` 同义。
AFFINITY_SENTINEL = 900.0
#: 苷元后缀（导出层的分轨标记）。
AGLYCONE_SUFFIX = "_aglycone"


# ---------------------------------------------------------------------------
# 字符串纪律：ID 一律按字符串处理，绝不经过 float()
# ---------------------------------------------------------------------------
def normalize_id(value: Any) -> str:
    """把 ID 单元格规整成**字符串**，且不改写数值形态。

    关键约束（P1-8 的 CSV 加固与之同源）：`40091e33` 不能被读成 `4.01E+37`，
    `0012345` 不能丢前导零，`12345678901234567890` 不能掉精度。
    因此：只做 strip + 去 BOM，**不做** float/int 转换，也不做任何数值格式化。

    ``None`` 与空串都归一为 ``""``（调用方据此判缺失，不要用 Truthy 判断数字 0）。
    """
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    return text.replace("\ufeff", "").strip()


def _pick(header: Sequence[str], candidates: Iterable[str]) -> str | None:
    """按候选名挑一列（大小写敏感优先，再退化到 casefold 匹配）。"""
    present = list(header)
    for name in candidates:
        if name in present:
            return name
    folded = {h.casefold(): h for h in present}
    for name in candidates:
        hit = folded.get(name.casefold())
        if hit is not None:
            return hit
    return None


def _to_float(value: Any) -> float | None:
    """解析分数字段；**仅**用于数值比较，不参与任何连接键。"""
    text = normalize_id(value)
    if not text:
        return None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 打分表读取
# ---------------------------------------------------------------------------
@dataclass
class ScoreRow:
    """一条 tier-1 记录。CAS 留到 join 阶段解析（authority 不同结果不同）。"""

    ligand_id: str
    derivative_type: str
    affinity: float
    cas_in_table: str = ""


@dataclass
class ScoreTable:
    path: Path
    rows_total: int
    header: list[str]
    records: list[ScoreRow] = field(default_factory=list)
    has_cas_column: bool = False
    skipped: dict[str, int] = field(default_factory=dict)


def read_scores(path: Path) -> ScoreTable:
    """读取全库打分表，返回候选记录（尚未施加宇宙筛选）。

    * 编码必须 `utf-8-sig`：真实文件带 BOM，否则首列名会变成 `\\ufeffLigand_ID`。
    * 亲和力列兼容本流程导出（`Tier1_Affinity`）与外部整理表（`Tier1_Affinity_kcal_mol`）。
    """
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        id_col = _pick(header, LIGAND_ID_COLUMNS)
        aff_col = _pick(header, AFFINITY_COLUMNS)
        if id_col is None or aff_col is None:
            raise SystemExit(
                f"[p1_benchmark] {path}: 缺少必需列。"
                f"需要 Ligand_ID（候选 {LIGAND_ID_COLUMNS}）与亲和力列（候选 {AFFINITY_COLUMNS}）；"
                f"实际表头 = {header}"
            )
        der_col = _pick(header, DERIVATIVE_COLUMNS)
        cas_col = _pick(header, CAS_COLUMNS)

        table = ScoreTable(
            path=path,
            rows_total=0,
            header=header,
            has_cas_column=cas_col is not None,
        )
        skipped = {"missing_id": 0, "missing_affinity": 0, "unparseable_affinity": 0}
        for raw in reader:
            table.rows_total += 1
            ligand_id = normalize_id(raw.get(id_col))
            if not ligand_id:
                skipped["missing_id"] += 1
                continue
            affinity = _to_float(raw.get(aff_col))
            if affinity is None:
                if normalize_id(raw.get(aff_col)) == "":
                    skipped["missing_affinity"] += 1
                else:
                    skipped["unparseable_affinity"] += 1
                continue
            table.records.append(
                ScoreRow(
                    ligand_id=ligand_id,
                    derivative_type=normalize_id(raw.get(der_col)) if der_col else "",
                    affinity=affinity,
                    cas_in_table=normalize_id(raw.get(cas_col)) if cas_col else "",
                )
            )
        table.skipped = skipped
    return table


# ---------------------------------------------------------------------------
# 公司排名表 / CAS 权威表 / 登记统计
# ---------------------------------------------------------------------------
@dataclass
class CompanyTable:
    path: Path
    entries: int
    #: CAS -> (rank, score)
    by_cas: dict[str, tuple[int, float]] = field(default_factory=dict)
    duplicate_cas: list[dict[str, Any]] = field(default_factory=list)


def read_company(path: Path) -> CompanyTable:
    """读公司排名表。结构：``{"comp": [{"rank","mol","score","name","cas"}, ...]}``。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        entries = payload.get("comp")
        if entries is None:
            raise SystemExit(
                f"[p1_benchmark] {path}: 顶层 dict 缺少 'comp' 键（实际 = {list(payload)[:8]}）"
            )
    elif isinstance(payload, list):
        entries = payload
    else:
        raise SystemExit(f"[p1_benchmark] {path}: 结构不支持（{type(payload).__name__}）")

    table = CompanyTable(path=path, entries=len(entries))
    seen: dict[str, int] = {}
    for entry in entries:
        cas = normalize_id(entry.get("cas"))
        if not cas:
            continue
        rank = entry.get("rank")
        score = entry.get("score")
        if rank is None or score is None:
            raise SystemExit(f"[p1_benchmark] {path}: 条目缺 rank/score -> {entry}")
        seen[cas] = seen.get(cas, 0) + 1
        # first-wins：重复 CAS 保留首次出现（按 rank 已排序时即最高排名），并单独记账。
        table.by_cas.setdefault(cas, (int(rank), float(score)))
    table.duplicate_cas = [
        {"cas": cas, "count": count, "kept_rank": table.by_cas[cas][0]}
        for cas, count in sorted(seen.items())
        if count > 1
    ]
    return table


def read_cas_map(path: Path) -> dict[str, str]:
    """读 Ligand_ID -> CAS 的权威映射。

    兼容 `id_cas.json` 的两种值形态：``{"cas": ..., "how": ...}`` 与纯 ``null``。
    `null` 表示结构匹配失败（该 ligand 无法映射 CAS），必须计入未匹配，不得静默当 "" 命中。
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(
            f"[p1_benchmark] {path}: CAS 映射应为 dict（实际 {type(payload).__name__}）"
        )
    mapping: dict[str, str] = {}
    for ligand_id, value in payload.items():
        key = normalize_id(ligand_id)
        if isinstance(value, Mapping):
            mapping[key] = normalize_id(value.get("cas"))
        else:
            mapping[key] = normalize_id(value)
    return mapping


def read_inchi_map(path: Path) -> dict[str, str]:
    """读 Ligand_ID -> InChIKey。仅当两侧都有 InChIKey 时才可用于跨表连接。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "ligands" in payload:
        payload = payload["ligands"]
    if not isinstance(payload, Mapping):
        raise SystemExit(f"[p1_benchmark] {path}: InChI 映射应为 dict")
    out: dict[str, str] = {}
    for ligand_id, value in payload.items():
        key = normalize_id(ligand_id)
        if isinstance(value, Mapping):
            out[key] = normalize_id(value.get("inchikey"))
        else:
            out[key] = normalize_id(value)
    return out


def read_stats(path: Path | None) -> dict[str, Any]:
    """读登记值；缺失返回空 dict（调用方用 RECORDED_* 常量兜底并标记来源）。"""
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 宇宙构造（本工具的核心；口径必须与 reverse_test.py 一致）
# ---------------------------------------------------------------------------
@dataclass
class Universe:
    #: 按亲和力升序（升序 = 越负越好）的行。ties 用 ligand_id 兜底，保证确定性。
    rows: list[tuple[str, float, str]]
    unique_cas: list[str]
    matched_rows: int
    duplicate_cas: list[dict[str, Any]]
    unmatched: list[dict[str, str]]
    filters: dict[str, int]

    @property
    def size(self) -> int:
        return len(self.rows)


def build_universe(
    scores: ScoreTable,
    company: CompanyTable,
    *,
    cas_by_ligand: Mapping[str, str] | None = None,
    inchi_by_ligand: Mapping[str, str] | None = None,
    inchi_to_cas: Mapping[str, str] | None = None,
    join_key: str = "cas",
    authority: str = "auto",
    exclude_aglycone: bool = True,
    tie_break: str = "input",
) -> tuple[Universe, str]:
    """构造共同化合物宇宙，返回 ``(Universe, 实际使用的 CAS 权威名)``。

    口径（与 `reverse_test.py` 逐条对齐）：

    1. 排除苷元：``Derivative_Type == "aglycone"`` 或 ID 以 ``_aglycone`` 结尾
       —— 苷元不是公司的化合物空间（糖被切掉，分子已不同），参与会造出"假重合"。
    2. 只保留**物理可用的 tier-1 分数**：存在、非 999/900 哨兵、且 ``dG <= 0``。
       正亲和力是失败对接（P0a-12），必须剔除，不能进排序。
    3. CAS 可解析（按 authority）且**公司也对接过**（CAS ∈ company.by_cas）。

    连接全程只比较**字符串**；任何浮点只用于排序，绝不参与连接。
    """
    cas_authority = _resolve_authority(authority, scores, cas_by_ligand)
    rows: list[tuple[str, float, str]] = []
    unmatched: list[dict[str, str]] = []
    filters = {
        "total": scores.rows_total,
        "excluded_aglycone": 0,
        "non_physical": 0,
        "no_cas": 0,
        "cas_not_in_company": 0,
    }
    cas_counter: dict[str, int] = {}

    for record in scores.records:
        if exclude_aglycone and (
            record.derivative_type.casefold() == "aglycone"
            or record.ligand_id.endswith(AGLYCONE_SUFFIX)
        ):
            filters["excluded_aglycone"] += 1
            continue

        if not (record.affinity <= 0.0 and record.affinity < AFFINITY_SENTINEL):
            filters["non_physical"] += 1
            continue

        cas, reason = _resolve_cas(
            record,
            cas_by_ligand=cas_by_ligand,
            inchi_by_ligand=inchi_by_ligand,
            inchi_to_cas=inchi_to_cas,
            authority=cas_authority,
            join_key=join_key,
        )
        if not cas:
            filters["no_cas"] += 1
            unmatched.append({"ligand_id": record.ligand_id, "reason": reason})
            continue
        if cas not in company.by_cas:
            filters["cas_not_in_company"] += 1
            unmatched.append(
                {"ligand_id": record.ligand_id, "reason": f"cas_not_in_company:{cas}", "cas": cas}
            )
            continue

        cas_counter[cas] = cas_counter.get(cas, 0) + 1
        rows.append((cas, record.affinity, record.ligand_id))

    # 排序口径必须与 `reverse_test.py` 一致：`mine.sort(key=lambda x: x["t1"])` ——
    # **只按亲和力**，Python 稳定排序让并列项继承输入顺序（CSV 行序 = checkpoint 序）。
    # 这不是小事：真实数据里有 1,567 个并列亲和力，N≈100 之后名次完全由并列内部次序决定。
    # 默认 tie_break="input" 忠实复现登记值；tie_break="ligand_id" 给出与输入序无关的
    # 确定性替代口径（可复现但不等于登记值，二者不可混用）。
    if tie_break == "ligand_id":
        rows.sort(key=lambda item: (item[1], item[2], item[0]))
    elif tie_break == "input":
        rows.sort(key=lambda item: item[1])  # 稳定 -> 并列保序
    else:
        raise SystemExit(f"[p1_benchmark] 未知 tie_break: {tie_break!r}（可选 input|ligand_id）")

    unique_cas = sorted({cas for cas, _, _ in rows})
    duplicate_cas = [
        {"cas": cas, "count": count} for cas, count in sorted(cas_counter.items()) if count > 1
    ]
    universe = Universe(
        rows=rows,
        unique_cas=unique_cas,
        matched_rows=len(rows),
        duplicate_cas=duplicate_cas,
        unmatched=unmatched,
        filters=filters,
    )
    return universe, cas_authority


def _resolve_authority(
    authority: str, scores: ScoreTable, cas_by_ligand: Mapping[str, str] | None
) -> str:
    """决定 CAS 取哪一列，并把实际选择记进输出。"""
    has_map = bool(cas_by_ligand)
    if authority == "auto":
        # 默认优先权威映射（结构推导），因为它才是 4580/0.53 的口径。
        if has_map:
            return "cas_map"
        if scores.has_cas_column:
            return "scores_column"
        raise SystemExit(
            "[p1_benchmark] 打分表没有 CAS 列，且未提供 --cas-map。"
            "没有任何字符串键可用于跨表连接 —— 拒绝退化成行号/浮点连接。"
        )
    if authority == "cas_map":
        if not has_map:
            raise SystemExit("[p1_benchmark] --cas-authority cas_map 需要 --cas-map 文件")
        return "cas_map"
    if authority == "scores_column":
        if not scores.has_cas_column:
            raise SystemExit("[p1_benchmark] --cas-authority scores_column 但打分表没有 CAS 列")
        return "scores_column"
    raise SystemExit(
        f"[p1_benchmark] 未知 --cas-authority: {authority!r}（可选 auto|cas_map|scores_column）"
    )


def _resolve_cas(
    record: ScoreRow,
    *,
    cas_by_ligand: Mapping[str, str] | None,
    inchi_by_ligand: Mapping[str, str] | None,
    inchi_to_cas: Mapping[str, str] | None,
    authority: str,
    join_key: str,
) -> tuple[str, str]:
    """按选定口径解析一条记录的 CAS；返回 ``(cas, 失败原因)``。"""
    if join_key == "inchikey":
        key = normalize_id((inchi_by_ligand or {}).get(record.ligand_id))
        if not key:
            return "", "no_inchikey"
        if inchi_to_cas is None:
            return "", "company_inchikey_column_unavailable"
        cas = normalize_id(inchi_to_cas.get(key))
        return (cas, "") if cas else ("", "cas_not_mapped_from_inchikey")

    if join_key != "cas":
        raise SystemExit(
            f"[p1_benchmark] 未知 --join-key: {join_key!r}（可选 cas|ligand_id|inchikey）"
        )

    if authority == "cas_map":
        cas = normalize_id((cas_by_ligand or {}).get(record.ligand_id))
        if cas:
            return cas, ""
        # 权威映射为 null 表示结构匹配失败。**绝不**静默回退到表内 CAS 列：
        # 实测有 936 个 ligand 的 id_cas 为 null，回退会把宇宙从 4580 撑到 5102、
        # 把 N100 从 0.53 压到 0.46 —— 那是换了口径，不是方法退化。
        # 若要那种口径，必须显式 --cas-authority scores_column。
        return "", "no_cas_in_map"
    cas = record.cas_in_table
    return (cas, "") if cas else ("", "no_cas_in_scores")


# ---------------------------------------------------------------------------
# 重叠与噪声
# ---------------------------------------------------------------------------
def company_order(universe: Universe, company: CompanyTable) -> list[str]:
    """公司榜序，限制在同一宇宙内，按公司 rank 升序。"""
    return sorted(universe.unique_cas, key=lambda cas: (company.by_cas[cas][0], cas))


def top_n_overlap(
    my_order: Sequence[str], theirs: Sequence[str], ns: Iterable[int]
) -> dict[int, float]:
    """Top-N 重叠率 = |我的前 N ∩ 他们的前 N| / N（按集合，与 reverse_test.py 同义）。

    边界：N 超过任一序列长度时，用可用长度做分母（避免 IndexError 与虚假的 0）。
    """
    out: dict[int, float] = {}
    for n in ns:
        if n <= 0:
            raise ValueError(f"N 必须为正整数，收到 {n}")
        a = set(my_order[:n])
        b = set(theirs[:n])
        denom = min(n, len(my_order), len(theirs))
        out[n] = (len(a & b) / denom) if denom else 0.0
    return out


def noise_floor(
    universe: Universe,
    company: CompanyTable,
    *,
    ns: Iterable[int] = DEFAULT_NS,
    sd: float = NOISE_SD,
    seeds: Sequence[int] = DEFAULT_NOISE_SEEDS,
    draws: int = DEFAULT_NOISE_DRAWS,
) -> dict[str, Any]:
    """噪声地板：公司自身分数 + Gaussian(sd) 重排后的 Top-N 重叠。

    这是**参照上限**（"同一方法再跑一遍能对多一致"），不是门槛。
    返回逐 N 的 mean / sd / min / max（sd 为各种子点估计之间的离散度）。
    """
    base = company_order(universe, company)
    cas_list = list(base)
    ns_list = list(ns)
    per_seed: dict[int, list[list[float]]] = {n: [] for n in ns_list}
    all_draws: dict[int, list[float]] = {n: [] for n in ns_list}

    for seed in seeds:
        rng = random.Random(seed)
        acc: dict[int, list[float]] = {n: [] for n in ns_list}
        for _ in range(draws):
            shuffled = sorted(
                cas_list,
                key=lambda cas: (company.by_cas[cas][1] + rng.gauss(0.0, sd), cas),
            )
            for n in ns_list:
                denom = min(n, len(shuffled), len(base))
                acc[n].append(len(set(shuffled[:n]) & set(base[:n])) / denom if denom else 0.0)
        for n in ns_list:
            per_seed[n].append(statistics.mean(acc[n]))
            all_draws[n].extend(acc[n])

    summary: dict[str, Any] = {}
    for n in ns_list:
        estimates = per_seed[n]
        # 两种离散度都报，因为它们是不同的统计量、且容易被混为一谈：
        #   sd      = 种子级点估计之间的离散度（"换种子，均值会飘多少"）—— 小，约 0.002
        #   draw_sd = 全部 draws×seeds 逐次结果的离散度（"单次重跑会飘多少"）—— 大，约 0.036
        # 对外引用噪声地板区间时应使用 draw_sd / draw_min / draw_max。
        pooled = all_draws[n]
        summary[f"N{n}"] = {
            "mean": round(statistics.mean(estimates), 6),
            "sd": round(statistics.pstdev(estimates), 6) if len(estimates) > 1 else 0.0,
            "min": round(min(estimates), 6),
            "max": round(max(estimates), 6),
            "draw_mean": round(statistics.mean(pooled), 6),
            "draw_sd": round(statistics.pstdev(pooled), 6) if len(pooled) > 1 else 0.0,
            "draw_min": round(min(pooled), 6),
            "draw_max": round(max(pooled), 6),
        }
    return {
        "sd_used": sd,
        "seeds": list(seeds),
        "draws_per_seed": draws,
        "per_n": summary,
        "note": "参照上限，非硬门禁；sd 为各种子点估计之间的离散度",
    }


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def build_report(
    *,
    scores: ScoreTable,
    company: CompanyTable,
    universe: Universe,
    authority: str,
    stats: Mapping[str, Any],
    ns: Sequence[int],
    noise: Mapping[str, Any] | None,
    join_key: str,
    tie_break: str = "input",
) -> dict[str, Any]:
    """组装结构化 JSON。所有判定语义**写死在 gate 段**，便于下游机器读取。"""
    recorded_universe = int(stats.get("universe", RECORDED_UNIVERSE))
    recorded_n100 = float((stats.get("N100") or {}).get("overlap", RECORDED_N100))
    recorded_noise = float((stats.get("N100") or {}).get("noise_baseline", RECORDED_N100_NOISE))

    theirs = company_order(universe, company)
    mine = [cas for cas, _, _ in universe.rows]
    overlap = top_n_overlap(mine, theirs, ns)

    warnings: list[str] = []
    if universe.size != recorded_universe:
        warnings.append(
            f"宇宙大小 {universe.size} != 登记值 {recorded_universe}："
            f"CAS 权威 = {authority}。请核对 --cas-map；用注册表 CAS 列会得到约 5102 并把 N100 压到 ~0.46"
        )
    if universe.matched_rows != len(universe.unique_cas):
        warnings.append(
            f"宇宙 {universe.matched_rows} 行仅 {len(universe.unique_cas)} 个唯一 CAS "
            f"（{len(universe.duplicate_cas)} 个重复）：Top-N 交集按 CAS 集合计算，与 reverse_test.py 同义"
        )
    if scores.skipped.get("missing_id") or scores.skipped.get("missing_affinity"):
        warnings.append(f"打分表存在缺失/无法解析的记录：{scores.skipped}")

    n100 = overlap.get(100)
    gate_pass = (n100 is not None) and (n100 >= recorded_n100 - 1e-12)

    report: dict[str, Any] = {
        "tool": "p1_benchmark",
        "schema_version": SCHEMA_VERSION,
        "inputs": {
            "scores": {
                "path": str(scores.path),
                "sha256": sha256_file(scores.path),
                "rows": scores.rows_total,
                "candidate_rows": len(scores.records),
                "has_cas_column": scores.has_cas_column,
                "skipped": dict(scores.skipped),
            },
            "company": {
                "path": str(company.path),
                "sha256": sha256_file(company.path),
                "entries": company.entries,
                "unique_cas": len(company.by_cas),
                "duplicate_cas": company.duplicate_cas,
            },
        },
        "join": {
            "join_key": join_key,
            "cas_authority": authority,
            "tie_break": tie_break,
            "universe_rows": universe.matched_rows,
            "universe_unique_cas": len(universe.unique_cas),
            "match_rate": round(universe.matched_rows / scores.rows_total, 6)
            if scores.rows_total
            else 0.0,
            "duplicate_cas": universe.duplicate_cas,
            "unmatched": universe.unmatched,
            "unmatched_count": len(universe.unmatched),
            "filters": dict(universe.filters),
        },
        "overlap": {f"N{n}": round(value, 6) for n, value in sorted(overlap.items())},
        "comparison": {
            "universe_recorded": recorded_universe,
            "universe_delta": universe.size - recorded_universe,
            "n100_observed": round(n100, 6) if n100 is not None else None,
            "n100_recorded": recorded_n100,
            "n100_delta": round(n100 - recorded_n100, 6) if n100 is not None else None,
            "noise_n100_recorded": recorded_noise,
        },
        "gate": {
            "hard": {
                "name": "n100_overlap",
                "threshold": recorded_n100,
                "observed": round(n100, 6) if n100 is not None else None,
                "pass": gate_pass,
                "semantics": "确定性：同一份输入恒定。唯一的硬门禁。",
            },
            "reference_only": {
                "name": "noise_n100",
                "recorded": recorded_noise,
                "semantics": "随机量（公司分数 + sd=0.475 重排）。只作上限参照，**不得**当硬线判定 pass/fail。",
            },
        },
        "warnings": warnings,
    }
    if noise is not None:
        report["noise"] = noise
        n100_noise = (noise.get("per_n") or {}).get("N100")
        if n100_noise:
            report["gate"]["reference_only"].update(
                {
                    "observed_mean": n100_noise["mean"],
                    "observed_sd": n100_noise["sd"],
                    "observed_min": n100_noise["min"],
                    "observed_max": n100_noise["max"],
                    "observed_draw_mean": n100_noise["draw_mean"],
                    "observed_draw_sd": n100_noise["draw_sd"],
                    "observed_draw_min": n100_noise["draw_min"],
                    "observed_draw_max": n100_noise["draw_max"],
                    "delta_vs_recorded": round(n100_noise["mean"] - recorded_noise, 6),
                }
            )
    return report


def render_console(report: Mapping[str, Any]) -> str:
    """人读表。与 JSON 同源，数字不做二次加工。"""
    join = report["join"]
    inputs = report["inputs"]
    overlap = report["overlap"]
    gate = report["gate"]
    cmp_ = report["comparison"]
    lines: list[str] = []
    lines.append("P1 外部标尺（4,580 共同化合物宇宙）")
    lines.append("=" * 72)
    lines.append(f"打分表   : {inputs['scores']['path']}")
    lines.append(
        f"            {inputs['scores']['rows']} 行 / {inputs['scores']['candidate_rows']} 可用记录"
        f" / sha256 {inputs['scores']['sha256'][:16]}…"
    )
    lines.append(f"公司排名 : {inputs['company']['path']}")
    lines.append(
        f"            {inputs['company']['entries']} 条 / {inputs['company']['unique_cas']} 唯一 CAS"
        f" / sha256 {inputs['company']['sha256'][:16]}…"
    )
    lines.append(f"连接键   : {join['join_key']}（CAS 权威 = {join['cas_authority']}）")
    lines.append("")
    lines.append(
        f"宇宙     : {join['universe_rows']} 行 / {join['universe_unique_cas']} 唯一 CAS"
        f"（登记 {cmp_['universe_recorded']}，Δ {cmp_['universe_delta']:+d}）"
    )
    lines.append(
        f"匹配率   : {join['match_rate']:.2%}  未匹配 {join['unmatched_count']}"
        f"  重复 CAS {len(join['duplicate_cas'])}"
    )
    lines.append(f"筛除明细 : {join['filters']}")
    lines.append("")
    lines.append(f"{'Top-N':>7} {'重叠':>8} {'登记':>8} {'Δ':>9}")
    recorded_by_n = report.get("recorded_by_n") or {}
    for key, value in overlap.items():
        rec = recorded_by_n.get(key)
        rec_text = f"{rec:>8.3f}" if rec is not None else f"{'—':>8}"
        delta = f"{value - rec:>+9.3f}" if rec is not None else f"{'—':>9}"
        lines.append(f"{key:>7} {value:>8.3f} {rec_text} {delta}")
    lines.append("")
    noise = report.get("noise")
    if noise:
        n100 = noise["per_n"]["N100"]
        lines.append(
            f"噪声地板 : N100 = {n100['draw_mean']:.3f} ± {n100['draw_sd']:.3f}（单次重跑）"
            f" / {n100['mean']:.3f} ± {n100['sd']:.3f}（种子均值）"
        )
        lines.append(
            f"           {len(noise['seeds'])} 种子 × {noise['draws_per_seed']} 次；"
            f"单次范围 {n100['draw_min']:.3f}–{n100['draw_max']:.3f}；"
            f"登记 {gate['reference_only']['recorded']}"
        )
        lines.append("           参照上限，非门槛 —— 随机量不可当硬线")
    else:
        lines.append(
            f"噪声地板 : 未计算（--no-noise）；登记值 {gate['reference_only']['recorded']}"
        )
        lines.append("           参照上限，非门槛 —— 随机量不可当硬线")
    lines.append("")
    hard = gate["hard"]
    observed = hard["observed"]
    observed_text = f"{observed:.3f}" if observed is not None else "n/a"
    lines.append(
        f"硬门禁   : {hard['name']} >= {hard['threshold']:.2f} -> 实测 "
        f"{observed_text}  【{'PASS' if hard['pass'] else 'FAIL'}】"
    )
    for warning in report["warnings"]:
        lines.append(f"  ! {warning}")
    lines.append("=" * 72)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="p1_benchmark",
        description="4,580 共同化合物宇宙的 Top-N 重叠与噪声地板（只读）。",
    )
    parser.add_argument(
        "--scores",
        required=True,
        type=Path,
        help="全库打分 CSV（DockStudio full_library_scores.csv 或外部整理表）",
    )
    parser.add_argument("--company", required=True, type=Path, help="company_table.json")
    parser.add_argument(
        "--stats", type=Path, default=None, help="reverse_test_stats.json（登记值）"
    )
    parser.add_argument(
        "--cas-map",
        type=Path,
        default=None,
        dest="cas_map",
        help="Ligand_ID -> CAS 权威映射（id_cas.json）。4580/0.53 的口径。",
    )
    parser.add_argument(
        "--inchi-map",
        type=Path,
        default=None,
        dest="inchi_map",
        help="Ligand_ID -> InChIKey（id_map.json），仅 --join-key inchikey 时使用",
    )
    parser.add_argument(
        "--company-inchi",
        type=Path,
        default=None,
        dest="company_inchi",
        help="CAS -> InChIKey（当前数据不提供；缺失时 InChIKey 连接报 unavailable）",
    )
    parser.add_argument(
        "--join-key",
        choices=("cas", "ligand_id", "inchikey"),
        default="cas",
        help="连接键（默认 cas）",
    )
    parser.add_argument(
        "--cas-authority",
        choices=("auto", "cas_map", "scores_column"),
        default="auto",
        help="CAS 取哪一列（默认 auto：有 --cas-map 用映射，否则用表内 CAS 列）",
    )
    parser.add_argument(
        "--noise-seeds",
        type=int,
        default=len(DEFAULT_NOISE_SEEDS),
        help=f"噪声模拟种子数（默认 {len(DEFAULT_NOISE_SEEDS)}）",
    )
    parser.add_argument(
        "--noise-draws",
        type=int,
        default=DEFAULT_NOISE_DRAWS,
        help=f"每种子抽样次数（默认 {DEFAULT_NOISE_DRAWS}）",
    )
    parser.add_argument(
        "--tie-break",
        choices=("input", "ligand_id"),
        default="input",
        help="并列亲和力的排序口径。input（默认）= 与 reverse_test.py 的稳定排序一致；"
        "ligand_id = 与输入序无关的确定性替代",
    )
    parser.add_argument(
        "--no-noise", action="store_true", help="跳过噪声模拟（快，但 JSON 缺 noise 段）"
    )
    parser.add_argument(
        "--ns",
        default=",".join(str(n) for n in DEFAULT_NS),
        help=f"Top-N 列表，逗号分隔（默认 {','.join(str(n) for n in DEFAULT_NS)}）",
    )
    parser.add_argument(
        "--json-out", type=Path, default=None, help="JSON 输出路径（可选；不写则不落盘）"
    )
    parser.add_argument(
        "--unmatched-limit",
        type=int,
        default=50,
        help="JSON 里未匹配清单保留条数（默认 50；完整清单看 count 与筛除明细）",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    ns = tuple(int(part) for part in str(args.ns).split(",") if part.strip())

    for label, path in (
        ("--scores", args.scores),
        ("--company", args.company),
        ("--stats", args.stats),
        ("--cas-map", args.cas_map),
        ("--inchi-map", args.inchi_map),
        ("--company-inchi", args.company_inchi),
    ):
        if path is not None and not Path(path).is_file():
            print(f"[p1_benchmark] 找不到 {label}: {path}", file=sys.stderr)
            return 2

    scores = read_scores(args.scores)
    company = read_company(args.company)
    stats = read_stats(args.stats)
    cas_map = read_cas_map(args.cas_map) if args.cas_map else None
    inchi_map = read_inchi_map(args.inchi_map) if args.inchi_map else None
    company_inchi = read_inchi_map(args.company_inchi) if args.company_inchi else None

    universe, authority = build_universe(
        scores,
        company,
        cas_by_ligand=cas_map,
        inchi_by_ligand=inchi_map,
        inchi_to_cas=company_inchi,
        join_key=args.join_key,
        authority=args.cas_authority,
        tie_break=args.tie_break,
    )

    if args.join_key == "inchikey" and company_inchi is None:
        print(
            "[p1_benchmark] 注意：公司侧无 InChIKey 映射，InChIKey 连接不可用（不会退化成 CAS）",
            file=sys.stderr,
        )

    noise = None
    if not args.no_noise:
        noise = noise_floor(
            universe,
            company,
            ns=ns,
            seeds=tuple(range(args.noise_seeds)),
            draws=args.noise_draws,
        )

    report = build_report(
        scores=scores,
        company=company,
        universe=universe,
        authority=authority,
        stats=stats,
        ns=ns,
        noise=noise,
        join_key=args.join_key,
        tie_break=args.tie_break,
    )
    # 逐 N 的登记值只用于控制台对照，不进 JSON 的判定面。
    if stats:
        report["recorded_by_n"] = {f"N{n}": (stats.get(f"N{n}") or {}).get("overlap") for n in ns}

    report["join"]["unmatched_total"] = report["join"]["unmatched_count"]
    report["join"]["unmatched"] = report["join"]["unmatched"][: max(0, args.unmatched_limit)]

    print(render_console(report))

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nJSON 已写出: {args.json_out}")

    if universe.size != int(
        stats.get("universe", RECORDED_UNIVERSE) if stats else RECORDED_UNIVERSE
    ):
        return 2
    return 0 if report["gate"]["hard"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

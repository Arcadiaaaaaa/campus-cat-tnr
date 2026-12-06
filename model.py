"""校园流浪猫种群动力学模型核心模块（严格依据《模型规格 v1》第 2–5 节实现）。

状态变量（仅追踪雌猫，时间步长 1 年）：
    K(t): 当年出生并存活到普查时的雌幼猫数
    A(t): 可育雌成猫数
    S(t): 已绝育雌成猫数
    N(t) = K(t) + A(t) + S(t)

年度事件顺序：先绝育 -> 再繁殖 -> 最后死亡。
参数唯一来源：仓库根目录下的 params.csv。
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import warnings

import numpy as np

PLACEHOLDERS = {"", "MISSING", "TODO", "NA", "N/A", "NAN", "NONE"}
DECISION_SYMBOLS = {"s", "a", "φ", "phi"}

# 跨模块共享的建模口径常量（单一定义处；optimize / main / 测试均由此引用，避免各处默认值漂移）
DEFAULT_SEX_COST_SCALE = 2.0  # 雌猫口径 -> 全种群成本：按 1:1 性别比乘 2
DEFAULT_S_MAX = 0.85  # 年绝育比例现实可行上界
DEFAULT_A_MAX = 0.50  # 幼猫年领养比例现实可行上界
DEFAULT_PHI_MAX = 0.80  # 限制投喂强度现实可行上界
DEFAULT_GRID_STEP = 0.05  # 决策网格搜索默认步长
MANIFEST_NAME = "run_manifest.json"  # main.py 成功运行后写入 outputs/，供下游（如 build_ppt.py）校验结果来源


def params_sha256(csv_path: str | Path) -> str:
    """params.csv 原始字节的 SHA-256；用于确认 outputs/ 中的结果确由当前参数表产生。"""
    return hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()


class ParameterMissingWarning(UserWarning):
    """当 params.csv 中存在缺失/占位符参数时发出的运行时警告。"""


@dataclass(frozen=True)
class ParamEntry:
    """参数表单行记录。"""

    symbol: str
    meaning: str
    baseline: float | None
    low: float | None
    high: float | None
    source: str
    status: str
    note: str
    is_decision: bool


@dataclass
class ParamTable:
    """从 params.csv 解析得到的完整参数集合。"""

    entries: dict[str, ParamEntry]
    missing_baselines: list[str]

    def get_baseline(self, symbol: str) -> float:
        """获取指定参数的基线数值；若缺失则抛出明确异常（绝不编造默认值）。"""
        if symbol not in self.entries:
            raise KeyError(f"参数表中不存在符号 '{symbol}'")
        val = self.entries[symbol].baseline
        if val is None:
            raise ValueError(
                f"参数 '{symbol}' 的基线值缺失（当前为占位符），请先在 params.csv 中填写真实数值。"
            )
        return val

    def has_baselines(self, symbols: Iterable[str]) -> tuple[bool, list[str]]:
        """检查给定参数列表是否均已填写基线值。"""
        missing = [
            sym
            for sym in symbols
            if sym not in self.entries or self.entries[sym].baseline is None
        ]
        return (len(missing) == 0, missing)

    def check_ranges(self, symbols: Iterable[str]) -> tuple[bool, list[str]]:
        """检查给定参数列表是否均已填写低值与高值（用于蒙特卡洛或情景分档），缺失时报警。"""
        missing: list[str] = []
        for sym in symbols:
            if sym not in self.entries:
                missing.append(sym)
                continue
            entry = self.entries[sym]
            if entry.low is None or entry.high is None:
                missing.append(sym)
        if missing:
            warnings.warn(
                f"参数表中以下参数的[低值/高值]区间尚未填写完整: {', '.join(missing)}",
                ParameterMissingWarning,
                stacklevel=2,
            )
        return (len(missing) == 0, missing)


def _parse_optional_float(raw: str | None, symbol: str, col_name: str) -> float | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if cleaned.upper() in PLACEHOLDERS:
        return None
    try:
        val = float(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"params.csv 中参数 '{symbol}' 的 '{col_name}' 列无法解析为浮点数: {raw!r}"
        ) from exc
    if np.isnan(val):
        return None
    return val


def load_params(csv_path: str | Path = "params.csv") -> ParamTable:
    """从 params.csv 读取全部参数；发现缺失基线值时立即发出 ParameterMissingWarning。"""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"未找到参数文件: {path}")

    entries: dict[str, ParamEntry] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            symbol = (row.get("符号") or "").strip()
            if not symbol or symbol.startswith("示例"):
                continue

            meaning = (row.get("含义") or "").strip()
            source = (
                row.get("来源（作者 年份 表号 页码）")
                or row.get("来源")
                or ""
            ).strip()
            status = (row.get("状态") or "").strip()
            note = (row.get("备注") or "").strip()

            is_decision = (symbol in DECISION_SYMBOLS) or ("决策变量" in meaning)
            baseline = _parse_optional_float(row.get("基线值"), symbol, "基线值")
            low = _parse_optional_float(row.get("低值"), symbol, "低值")
            high = _parse_optional_float(row.get("高值"), symbol, "高值")
            if low is not None and high is not None and low > high:
                raise ValueError(
                    f"params.csv 中参数 '{symbol}' 的低值 ({low}) 大于高值 ({high})"
                )

            entries[symbol] = ParamEntry(
                symbol=symbol,
                meaning=meaning,
                baseline=baseline,
                low=low,
                high=high,
                source=source,
                status=status,
                note=note,
                is_decision=is_decision,
            )

    missing_baselines = [
        sym
        for sym, entry in entries.items()
        if (not entry.is_decision) and (entry.baseline is None)
    ]
    if missing_baselines:
        warnings.warn(
            "params.csv 中以下参数的基线值缺失（占位符），请在核对文献或组内确认后填写: "
            + ", ".join(missing_baselines),
            ParameterMissingWarning,
            stacklevel=2,
        )

    unverified_without_source = [
        sym
        for sym, entry in entries.items()
        if (not entry.is_decision)
        and (entry.baseline is not None)
        and (entry.status not in {"假设", "约定"})
        and (not entry.source or entry.source.upper() in PLACEHOLDERS)
    ]
    if unverified_without_source:
        warnings.warn(
            "以下参数已填数值但缺少文献来源且未标为'假设': "
            + ", ".join(unverified_without_source),
            ParameterMissingWarning,
            stacklevel=2,
        )

    return ParamTable(entries=entries, missing_baselines=missing_baselines)


def _validate_probabilities_and_rates(
    F: float,
    g0: float,
    p_A: float,
    p_S: float = 0.0,
    s: float = 0.0,
    a: float = 0.0,
    phi: float = 0.0,
    N0: float = 0.0,
    I: float = 0.0,
    c_T: float = 0.0,
    c_a: float = 0.0,
    c_f: float = 0.0,
    sex_cost_scale: float = DEFAULT_SEX_COST_SCALE,
) -> None:
    if F < 0.0:
        raise ValueError(f"繁殖参数 F 不能为负: {F}")
    if not (0.0 <= g0 <= 1.0):
        raise ValueError(f"幼猫存活率 g0 必须在 [0, 1] 内: {g0}")
    if not (0.0 <= p_A <= 1.0):
        raise ValueError(f"可育成猫存活率 p_A 必须在 [0, 1] 内: {p_A}")
    if not (0.0 <= p_S <= 1.0):
        raise ValueError(f"绝育成猫存活率 p_S 必须在 [0, 1] 内: {p_S}")
    if not (0.0 <= s <= 1.0):
        raise ValueError(f"绝育比例 s 必须在 [0, 1] 内: {s}")
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"领养比例 a 必须在 [0, 1] 内: {a}")
    if not (0.0 <= phi <= 1.0):
        raise ValueError(f"投喂限制强度 φ 必须在 [0, 1] 内: {phi}")
    if N0 < 0.0:
        raise ValueError(f"初始种群数 N0 不能为负: {N0}")
    if I < 0.0:
        raise ValueError(f"年迁入成猫数 I 不能为负: {I}")
    if c_T < 0.0 or c_a < 0.0 or c_f < 0.0:
        raise ValueError(f"成本参数不能为负: c_T={c_T}, c_a={c_a}, c_f={c_f}")
    if sex_cost_scale <= 0.0:
        raise ValueError(f"两性成本折算系数 sex_cost_scale 必须为正: {sex_cost_scale}")


def transition_matrix(F: float, g: float, p_A: float, s: float) -> np.ndarray:
    """构造 (K, A) 子系统的转移矩阵 M(s) = [[0, F(1-s)], [g, p_A(1-s)]]（规格 2.4 节）。"""
    _validate_probabilities_and_rates(F=F, g0=g, p_A=p_A, s=s)
    return np.array(
        [
            [0.0, F * (1.0 - s)],
            [g, p_A * (1.0 - s)],
        ],
        dtype=float,
    )


def max_eigenvalue(M: np.ndarray) -> float:
    """使用 numpy 计算转移矩阵 M 的最大实特征值（规格第 3 节）。"""
    eigvals = np.linalg.eigvals(M)
    return float(np.max(np.real(eigvals)))


def critical_sterilization_rate(F: float, g0: float, p_A: float) -> dict[str, float]:
    """计算无迁入、无密度制约下的解析临界绝育比例 s* 并用 numpy 验证最大特征值（规格第 3 节）。

    当 p_A + g0 * F > 1 时，s* = 1 - 1 / (p_A + g0 * F)；否则取 s* = 0。
    """
    _validate_probabilities_and_rates(F=F, g0=g0, p_A=p_A)
    growth_potential = p_A + g0 * F
    if growth_potential > 1.0:
        s_star = 1.0 - 1.0 / growth_potential
    else:
        s_star = 0.0

    M_star = transition_matrix(F=F, g=g0, p_A=p_A, s=s_star)
    lam_max = max_eigenvalue(M_star)
    return {
        "s_star": float(s_star),
        "lambda_max": float(lam_max),
        "growth_potential": float(growth_potential),
    }


def initial_state(
    F: float, g0: float, p_A: float, N0: float
) -> tuple[float, float, float]:
    """按规格 2.4 节补充定义生成初始状态：S(0)=0，(K(0), A(0)) 取 M(0) 的稳定年龄分布并按 N0 缩放。"""
    _validate_probabilities_and_rates(F=F, g0=g0, p_A=p_A, N0=N0)
    if N0 == 0.0:
        return (0.0, 0.0, 0.0)

    M0 = transition_matrix(F=F, g=g0, p_A=p_A, s=0.0)
    eigvals, eigvecs = np.linalg.eig(M0)
    dom_idx = int(np.argmax(np.real(eigvals)))
    vec = np.abs(np.real(eigvecs[:, dom_idx]))
    vec_sum = float(np.sum(vec))
    if vec_sum <= 0.0:
        return (0.0, float(N0), 0.0)

    K0 = float(N0 * vec[0] / vec_sum)
    A0 = float(N0 * vec[1] / vec_sum)
    return (K0, A0, 0.0)


def effective_kitten_survival(
    g0: float, N: float, Kc: float | None = None, phi: float = 0.0
) -> float:
    """计算考虑密度制约（4.1 节）与限制投喂（4.4 节）后的幼猫年存活率 g(N)。

    规格 4.1 & 4.4：g(N) = g0 / (1 + N / (Kc * (1 - φ)))。
    采用代数等价形式 g0 * Kc_eff / (Kc_eff + N)，避免 φ = 1 时发生除零错误。
    """
    if Kc is None:
        return float(g0)
    if Kc <= 0.0:
        raise ValueError(f"容纳量参数 Kc 必须为正数: {Kc}")
    Kc_eff = Kc * (1.0 - phi)
    if Kc_eff <= 0.0:
        return 0.0
    return float(g0 * Kc_eff / (Kc_eff + N))


@dataclass
class SimulationResult:
    """单次确定性模拟轨迹与成本汇总。"""

    years: np.ndarray
    K: np.ndarray
    A: np.ndarray
    S: np.ndarray
    N: np.ndarray
    annual_neutered: np.ndarray
    annual_adopted: np.ndarray
    annual_cost: np.ndarray
    total_cost: float
    N_year5: float | None
    N_year10: float | None


def simulate_baseline(
    F: float,
    g0: float,
    p_A: float,
    p_S: float,
    N0: float,
    T: int = 10,
    I: float = 0.0,
    Kc: float | None = None,
) -> SimulationResult:
    """无干预基线模拟（s = 0, a = 0, φ = 0），用于研究问题 1 及验证清单第 2 项对照。"""
    _validate_probabilities_and_rates(F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, I=I)
    if T < 1:
        raise ValueError(f"模拟年数 T 必须 >= 1: {T}")

    years = np.arange(T + 1, dtype=int)
    K = np.zeros(T + 1, dtype=float)
    A = np.zeros(T + 1, dtype=float)
    S = np.zeros(T + 1, dtype=float)

    K[0], A[0], S[0] = initial_state(F=F, g0=g0, p_A=p_A, N0=N0)

    for t in range(T):
        N_t = K[t] + A[t] + S[t]
        g_t = effective_kitten_survival(g0=g0, N=N_t, Kc=Kc, phi=0.0)
        K[t + 1] = F * A[t]
        A[t + 1] = g_t * K[t] + p_A * A[t] + I
        S[t + 1] = p_S * S[t]

    N = K + A + S
    zeros_T = np.zeros(T, dtype=float)
    return SimulationResult(
        years=years,
        K=K,
        A=A,
        S=S,
        N=N,
        annual_neutered=zeros_T.copy(),
        annual_adopted=zeros_T.copy(),
        annual_cost=zeros_T.copy(),
        total_cost=0.0,
        N_year5=float(N[5]) if T >= 5 else None,
        N_year10=float(N[10]) if T >= 10 else None,
    )


def simulate(
    F: float,
    g0: float,
    p_A: float,
    p_S: float,
    N0: float,
    T: int = 10,
    s: float = 0.0,
    a: float = 0.0,
    phi: float = 0.0,
    I: float = 0.0,
    Kc: float | None = None,
    c_T: float = 1.0,
    c_a: float = 0.0,
    c_f: float = 0.0,
    sex_cost_scale: float = DEFAULT_SEX_COST_SCALE,
) -> SimulationResult:
    """通用种群动力学与干预模拟（涵盖规格 2.2、4.1–4.4 及第 6 节成本计算）。

    方程（雌猫口径，当年新绝育个体首年按 p_A 存活）：
        K(t+1) = F * (1 - s) * A(t)
        A(t+1) = g(N(t); φ) * (1 - a) * K(t) + p_A * (1 - s) * A(t) + I
        S(t+1) = p_A * s * A(t) + p_S * S(t)
    年成本（全校园统一量纲，默认 sex_cost_scale = DEFAULT_SEX_COST_SCALE（2.0）按 1:1 性别比覆盖公猫）：
        Cost(t) = sex_cost_scale * (c_T * s * A(t) + c_a * a * K(t)) + c_f * φ
    """
    _validate_probabilities_and_rates(
        F=F,
        g0=g0,
        p_A=p_A,
        p_S=p_S,
        s=s,
        a=a,
        phi=phi,
        N0=N0,
        I=I,
        c_T=c_T,
        c_a=c_a,
        c_f=c_f,
        sex_cost_scale=sex_cost_scale,
    )
    if T < 1:
        raise ValueError(f"模拟年数 T 必须 >= 1: {T}")
    if phi > 0.0 and Kc is None:
        raise ValueError("启用限制投喂（φ > 0）时必须提供容纳量参数 Kc")

    years = np.arange(T + 1, dtype=int)
    K = np.zeros(T + 1, dtype=float)
    A = np.zeros(T + 1, dtype=float)
    S = np.zeros(T + 1, dtype=float)
    annual_neutered = np.zeros(T, dtype=float)
    annual_adopted = np.zeros(T, dtype=float)
    annual_cost = np.zeros(T, dtype=float)

    K[0], A[0], S[0] = initial_state(F=F, g0=g0, p_A=p_A, N0=N0)

    for t in range(T):
        N_t = K[t] + A[t] + S[t]
        g_t = effective_kitten_survival(g0=g0, N=N_t, Kc=Kc, phi=phi)

        annual_neutered[t] = s * A[t]
        annual_adopted[t] = a * K[t]
        annual_cost[t] = (
            sex_cost_scale * (c_T * annual_neutered[t] + c_a * annual_adopted[t])
            + c_f * phi
        )

        K[t + 1] = F * (1.0 - s) * A[t]
        A[t + 1] = g_t * (1.0 - a) * K[t] + p_A * (1.0 - s) * A[t] + I
        S[t + 1] = p_A * s * A[t] + p_S * S[t]

    N = K + A + S
    return SimulationResult(
        years=years,
        K=K,
        A=A,
        S=S,
        N=N,
        annual_neutered=annual_neutered,
        annual_adopted=annual_adopted,
        annual_cost=annual_cost,
        total_cost=float(np.sum(annual_cost)),
        N_year5=float(N[5]) if T >= 5 else None,
        N_year10=float(N[10]) if T >= 10 else None,
    )


def numerical_critical_s(
    F: float,
    g0: float,
    p_A: float,
    p_S: float,
    N0: float,
    T: int = 10,
    I: float = 0.0,
    Kc: float | None = None,
    num_grid: int = 201,
) -> float | None:
    """数值扫描临界绝育比例（规格 4.2 节补充定义）：使第 T 年总猫数 N(T) <= N0 的最小 s。

    若 s = 0 时已满足 N(T) <= N0，返回 0.0；
    若即使 s = 1.0 仍有 N(T) > N0（例如迁入量过高仅靠绝育无法压回 N0），返回 None。
    """
    grid = np.linspace(0.0, 1.0, num_grid)
    prev_s = 0.0
    for s_val in grid:
        res = simulate(
            F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, T=T, s=float(s_val), I=I, Kc=Kc
        )
        if res.N[-1] <= N0 + 1e-12:
            if s_val == 0.0:
                return 0.0
            lo, hi = prev_s, float(s_val)
            for _ in range(35):
                mid = 0.5 * (lo + hi)
                mid_res = simulate(
                    F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, T=T, s=mid, I=I, Kc=Kc
                )
                if mid_res.N[-1] <= N0:
                    hi = mid
                else:
                    lo = mid
            return float(hi)
        prev_s = float(s_val)
    return None

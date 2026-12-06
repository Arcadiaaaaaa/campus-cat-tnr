"""三套干预策略网格搜索与优化求解模块（严格依据《模型规格 v1》第 6 节实现）。

三套策略（默认采用现实可行上界，避免极端 1.0 角点解）：
    策略 A（仅 TNR）：a = 0, φ = 0，扫描 s ∈ [0, s_max]
    策略 B（TNR + 领养）：φ = 0，对 (s, a) ∈ [0, s_max] × [0, a_max] 网格搜索
    策略 C（TNR + 限制投喂）：a = 0，对 (s, φ) ∈ [0, s_max] × [0, phi_max] 网格搜索

优化问题：
    问题一：预算固定（T 年累计总成本 <= B，且可选年度上限 <= B_annual），求使第 T 年雌猫数最小
    问题二：第 T 年雌猫数达到目标（N(T) <= N_target），求总成本最小
"""

from __future__ import annotations

from typing import Any

import numpy as np

from model import (
    DEFAULT_A_MAX,
    DEFAULT_GRID_STEP,
    DEFAULT_PHI_MAX,
    DEFAULT_S_MAX,
    DEFAULT_SEX_COST_SCALE,
    simulate,
)


STRATEGY_LABELS = {
    "A": "策略A：仅TNR",
    "B": "策略B：TNR+领养",
    "C": "策略C：TNR+限制投喂",
}


def make_grid(step: float = DEFAULT_GRID_STEP, upper: float = 1.0) -> np.ndarray:
    """生成 [0, upper] 闭区间等步长扫描网格，消除浮点尾差。"""
    if not (0.0 < step <= 1.0):
        raise ValueError(f"网格步长 step 必须在 (0, 1] 内: {step}")
    if not (0.0 <= upper <= 1.0):
        raise ValueError(f"网格上界 upper 必须在 [0, 1] 内: {upper}")
    if upper == 0.0:
        return np.array([0.0], dtype=float)
    # 严格按 step 步长递进；上界不是 step 整数倍时补上界端点（最后一格变窄），而非悄悄改步长
    n_full = int(np.floor(upper / step + 1e-9))
    grid = np.round(step * np.arange(n_full + 1, dtype=float), 10)
    if upper - grid[-1] > 1e-9:
        grid = np.append(grid, upper)
    return np.clip(grid, 0.0, upper)


def evaluate_strategies(
    F: float,
    g0: float,
    p_A: float,
    p_S: float,
    N0: float,
    T: int = 10,
    I: float = 0.0,
    Kc: float | None = None,
    c_T: float = 1.0,
    c_a: float = 0.0,
    c_f: float = 0.0,
    step: float = DEFAULT_GRID_STEP,
    s_max: float = DEFAULT_S_MAX,
    a_max: float = DEFAULT_A_MAX,
    phi_max: float = DEFAULT_PHI_MAX,
    sex_cost_scale: float = DEFAULT_SEX_COST_SCALE,
) -> dict[str, Any]:
    """对策略 A、B、C 执行网格搜索，返回各策略网格矩阵与统一候选解列表。"""
    s_grid = make_grid(step=step, upper=s_max)
    a_grid = make_grid(step=step, upper=a_max)
    phi_grid = make_grid(step=step, upper=phi_max if Kc is not None else 0.0)

    candidates: list[dict[str, Any]] = []
    by_strategy: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": []}

    def _eval(strategy: str, s_val: float, a_val: float, phi_val: float) -> dict[str, Any]:
        sim = simulate(
            F=F,
            g0=g0,
            p_A=p_A,
            p_S=p_S,
            N0=N0,
            T=T,
            s=s_val,
            a=a_val,
            phi=phi_val,
            I=I,
            Kc=Kc,
            c_T=c_T,
            c_a=c_a,
            c_f=c_f,
            sex_cost_scale=sex_cost_scale,
        )
        rec = {
            "strategy": strategy,
            "strategy_label": STRATEGY_LABELS[strategy],
            "s": s_val,
            "a": a_val,
            "phi": phi_val,
            "N_T": float(sim.N[-1]),
            "N_year5": sim.N_year5,
            "total_cost": float(sim.total_cost),
            "mean_annual_cost": float(sim.total_cost / T),
            "max_annual_cost": float(np.max(sim.annual_cost)),
        }
        candidates.append(rec)
        by_strategy[strategy].append(rec)
        return rec

    # 策略 A: (s, a=0, φ=0)
    A_N_T = np.zeros(len(s_grid), dtype=float)
    A_cost = np.zeros(len(s_grid), dtype=float)
    for i, s_val in enumerate(s_grid):
        rec = _eval("A", float(s_val), 0.0, 0.0)
        A_N_T[i] = rec["N_T"]
        A_cost[i] = rec["total_cost"]

    # 策略 B: (s, a), φ=0；矩阵行对应 a，列对应 s
    B_N_T = np.zeros((len(a_grid), len(s_grid)), dtype=float)
    B_cost = np.zeros((len(a_grid), len(s_grid)), dtype=float)
    for j, a_val in enumerate(a_grid):
        for i, s_val in enumerate(s_grid):
            rec = _eval("B", float(s_val), float(a_val), 0.0)
            B_N_T[j, i] = rec["N_T"]
            B_cost[j, i] = rec["total_cost"]

    # 策略 C: (s, φ), a=0；矩阵行对应 φ，列对应 s
    C_N_T = np.zeros((len(phi_grid), len(s_grid)), dtype=float)
    C_cost = np.zeros((len(phi_grid), len(s_grid)), dtype=float)
    for j, phi_val in enumerate(phi_grid):
        for i, s_val in enumerate(s_grid):
            rec = _eval("C", float(s_val), 0.0, float(phi_val))
            C_N_T[j, i] = rec["N_T"]
            C_cost[j, i] = rec["total_cost"]

    return {
        "grid": s_grid,
        "s_grid": s_grid,
        "a_grid": a_grid,
        "phi_grid": phi_grid,
        "A": {"N_T": A_N_T, "total_cost": A_cost},
        "B": {"N_T": B_N_T, "total_cost": B_cost},
        "C": {"N_T": C_N_T, "total_cost": C_cost},
        "by_strategy": by_strategy,
        "candidates": candidates,
    }


def solve_fixed_budget(
    candidates: list[dict[str, Any]],
    budget: float,
    annual_budget: float | None = None,
) -> dict[str, Any] | None:
    """问题一：总成本 <= budget（且可选峰值年成本 <= annual_budget），求第 T 年雌猫数最小方案。"""
    feasible = [
        c
        for c in candidates
        if c["total_cost"] <= budget + 1e-12
        and (annual_budget is None or c["max_annual_cost"] <= annual_budget + 1e-12)
    ]
    if not feasible:
        return None
    return min(feasible, key=lambda c: (c["N_T"], c["total_cost"]))


def solve_target_population(
    candidates: list[dict[str, Any]],
    target_N: float,
    annual_budget: float | None = None,
) -> dict[str, Any] | None:
    """问题二：第 T 年雌猫数 <= target_N（且可选峰值年成本 <= annual_budget），求总成本最小方案。"""
    feasible = [
        c
        for c in candidates
        if c["N_T"] <= target_N + 1e-12
        and (annual_budget is None or c["max_annual_cost"] <= annual_budget + 1e-12)
    ]
    if not feasible:
        return None
    return min(feasible, key=lambda c: (c["total_cost"], c["N_T"]))


def pareto_frontier(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """提取成本—效果帕累托前沿（成本非递减、第 T 年雌猫数严格递减的非支配解集）。"""
    if not candidates:
        return []
    sorted_cands = sorted(candidates, key=lambda c: (c["total_cost"], c["N_T"]))
    frontier: list[dict[str, Any]] = []
    best_pop = float("inf")
    for cand in sorted_cands:
        if cand["N_T"] < best_pop - 1e-9:
            if frontier and abs(cand["total_cost"] - frontier[-1]["total_cost"]) <= 1e-9:
                frontier[-1] = cand
            else:
                frontier.append(cand)
            best_pop = cand["N_T"]
    return frontier

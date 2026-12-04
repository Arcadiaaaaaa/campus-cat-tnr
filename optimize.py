"""三套干预策略网格搜索与优化求解模块（严格依据《模型规格 v1》第 6 节实现）。

三套策略：
    策略 A（仅 TNR）：a = 0, φ = 0，扫描 s ∈ [0, 1]
    策略 B（TNR + 领养）：φ = 0，对 (s, a) ∈ [0, 1]^2 网格搜索
    策略 C（TNR + 限制投喂）：a = 0，对 (s, φ) ∈ [0, 1]^2 网格搜索

优化问题：
    问题一：预算固定（T 年累计总成本 <= B），求使第 T 年总猫数最小的决策变量
    问题二：第 T 年总猫数达到目标（N(T) <= N_target），求总成本最小的决策变量
"""

from __future__ import annotations

from typing import Any

import numpy as np

from model import simulate


STRATEGY_LABELS = {
    "A": "策略A：仅TNR",
    "B": "策略B：TNR+领养",
    "C": "策略C：TNR+限制投喂",
}


def make_grid(step: float = 0.05) -> np.ndarray:
    """生成 [0, 1] 闭区间等步长扫描网格，消除浮点尾差。"""
    if not (0.0 < step <= 1.0):
        raise ValueError(f"网格步长 step 必须在 (0, 1] 内: {step}")
    n_steps = int(round(1.0 / step))
    grid = np.round(np.linspace(0.0, 1.0, n_steps + 1), 10)
    return np.clip(grid, 0.0, 1.0)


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
    step: float = 0.05,
) -> dict[str, Any]:
    """对策略 A、B、C 执行网格搜索，返回各策略网格矩阵与统一候选解列表。"""
    grid = make_grid(step=step)
    n = len(grid)

    candidates: list[dict[str, Any]] = []
    by_strategy: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": []}

    # 策略 A: (s, a=0, φ=0)
    A_N_T = np.zeros(n, dtype=float)
    A_cost = np.zeros(n, dtype=float)
    for i, s_val in enumerate(grid):
        sim = simulate(
            F=F,
            g0=g0,
            p_A=p_A,
            p_S=p_S,
            N0=N0,
            T=T,
            s=float(s_val),
            a=0.0,
            phi=0.0,
            I=I,
            Kc=Kc,
            c_T=c_T,
            c_a=c_a,
            c_f=c_f,
        )
        A_N_T[i] = sim.N[-1]
        A_cost[i] = sim.total_cost
        rec = {
            "strategy": "A",
            "strategy_label": STRATEGY_LABELS["A"],
            "s": float(s_val),
            "a": 0.0,
            "phi": 0.0,
            "N_T": float(sim.N[-1]),
            "N_year5": sim.N_year5,
            "total_cost": float(sim.total_cost),
            "mean_annual_cost": float(sim.total_cost / T),
        }
        candidates.append(rec)
        by_strategy["A"].append(rec)

    # 策略 B: (s, a), φ=0；矩阵行对应 a，列对应 s
    B_N_T = np.zeros((n, n), dtype=float)
    B_cost = np.zeros((n, n), dtype=float)
    for j, a_val in enumerate(grid):
        for i, s_val in enumerate(grid):
            sim = simulate(
                F=F,
                g0=g0,
                p_A=p_A,
                p_S=p_S,
                N0=N0,
                T=T,
                s=float(s_val),
                a=float(a_val),
                phi=0.0,
                I=I,
                Kc=Kc,
                c_T=c_T,
                c_a=c_a,
                c_f=c_f,
            )
            B_N_T[j, i] = sim.N[-1]
            B_cost[j, i] = sim.total_cost
            rec = {
                "strategy": "B",
                "strategy_label": STRATEGY_LABELS["B"],
                "s": float(s_val),
                "a": float(a_val),
                "phi": 0.0,
                "N_T": float(sim.N[-1]),
                "N_year5": sim.N_year5,
                "total_cost": float(sim.total_cost),
                "mean_annual_cost": float(sim.total_cost / T),
            }
            candidates.append(rec)
            by_strategy["B"].append(rec)

    # 策略 C: (s, φ), a=0；矩阵行对应 φ，列对应 s
    C_N_T = np.zeros((n, n), dtype=float)
    C_cost = np.zeros((n, n), dtype=float)
    for j, phi_val in enumerate(grid):
        for i, s_val in enumerate(grid):
            sim = simulate(
                F=F,
                g0=g0,
                p_A=p_A,
                p_S=p_S,
                N0=N0,
                T=T,
                s=float(s_val),
                a=0.0,
                phi=float(phi_val),
                I=I,
                Kc=Kc,
                c_T=c_T,
                c_a=c_a,
                c_f=c_f,
            )
            C_N_T[j, i] = sim.N[-1]
            C_cost[j, i] = sim.total_cost
            rec = {
                "strategy": "C",
                "strategy_label": STRATEGY_LABELS["C"],
                "s": float(s_val),
                "a": 0.0,
                "phi": float(phi_val),
                "N_T": float(sim.N[-1]),
                "N_year5": sim.N_year5,
                "total_cost": float(sim.total_cost),
                "mean_annual_cost": float(sim.total_cost / T),
            }
            candidates.append(rec)
            by_strategy["C"].append(rec)

    return {
        "grid": grid,
        "A": {"N_T": A_N_T, "total_cost": A_cost},
        "B": {"N_T": B_N_T, "total_cost": B_cost},
        "C": {"N_T": C_N_T, "total_cost": C_cost},
        "by_strategy": by_strategy,
        "candidates": candidates,
    }


def solve_fixed_budget(
    candidates: list[dict[str, Any]], budget: float
) -> dict[str, Any] | None:
    """问题一：预算固定（total_cost <= budget），求使第 T 年总猫数 N_T 最小的决策方案。"""
    feasible = [c for c in candidates if c["total_cost"] <= budget + 1e-12]
    if not feasible:
        return None
    return min(feasible, key=lambda c: (c["N_T"], c["total_cost"]))


def solve_target_population(
    candidates: list[dict[str, Any]], target_N: float
) -> dict[str, Any] | None:
    """问题二：第 T 年猫数达到目标（N_T <= target_N），求总成本最小的决策方案。"""
    feasible = [c for c in candidates if c["N_T"] <= target_N + 1e-12]
    if not feasible:
        return None
    return min(feasible, key=lambda c: (c["total_cost"], c["N_T"]))


def pareto_frontier(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """提取成本—效果帕累托前沿（成本非递减、第 T 年总猫数严格递减的非支配解集）。"""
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

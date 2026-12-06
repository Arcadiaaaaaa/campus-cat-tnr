"""灵敏度分析（±20% 龙卷风图）与蒙特卡洛不确定性分析模块（《模型规格 v1》第 7 节）。"""

from __future__ import annotations

from typing import Any

import numpy as np

from model import critical_sterilization_rate, numerical_critical_s, simulate


PROBABILITY_PARAMS = {"g0", "p_A", "p_S"}
# 存活率统一上限：避免上浮至 1.0（零死亡率）造成边界畸变；龙卷风与蒙特卡洛共用同一常量
PROBABILITY_CAP = 0.99
TORNADO_PARAM_ORDER = ("F", "g0", "p_A", "p_S", "Kc", "I")
PARAM_CN_LABELS = {
    "F": "繁殖率 F",
    "g0": "幼猫存活率 g0",
    "p_A": "可育成猫存活率 p_A",
    "p_S": "绝育成猫存活率 p_S",
    "Kc": "容纳量参数 Kc",
    "I": "年迁入雌成猫数 I",
}


def _clamp_param(name: str, value: float, base: float | None = None) -> float:
    if name in PROBABILITY_PARAMS:
        # 上限 PROBABILITY_CAP；若基线本身已超过上限，则上限放宽到基线，
        # 保证“上调”端点不会反而低于基线（柱子方向不颠倒，此时上调侧摆幅为 0）
        cap = PROBABILITY_CAP if base is None else max(PROBABILITY_CAP, float(base))
        return float(np.clip(value, 0.0, cap))
    if name == "Kc":
        return float(max(1e-6, value))
    return float(max(0.0, value))


def tornado_analysis(
    F: float,
    g0: float,
    p_A: float,
    p_S: float,
    Kc: float,
    I: float,
    N0: float,
    T: int = 10,
    delta: float = 0.20,
    s_eval: float | None = None,
    I_alt_high: float | None = None,
) -> dict[str, Any]:
    """对非零基线参数各上下浮动 ±delta（默认 ±20%），计算对 s*、s*_num 与 N(T) 的影响。

    说明：
        1. 存活率参数 g0, p_A, p_S 上浮后截断至 [0, PROBABILITY_CAP=0.99]（基线已超过时上限放宽到基线）。
        2. 当基线 I = 0 时，不把 0→I_alt_high 混入 ±20% 龙卷风排序（不同扰动尺度不可混排），
           而是单独记录在 immigration_shift 中供报告参考。
        3. 若某端点仅靠绝育无法压回 N0（numerical_critical_s 返回 None），如实保留 None
           并标记 infeasible_* = True，绝不静默伪造为 1.0。
        4. 第 T 年雌猫数默认在基线数值临界比例 s_eval = base_s_num 下评估（若无解则退回 base_s_ana）。
    """
    base_params = {
        "F": float(F),
        "g0": float(g0),
        "p_A": float(p_A),
        "p_S": float(p_S),
        "Kc": float(Kc),
        "I": float(I),
    }

    base_s_ana = critical_sterilization_rate(F=F, g0=g0, p_A=p_A)["s_star"]
    base_s_num = numerical_critical_s(
        F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, T=T, I=I, Kc=Kc
    )
    if s_eval is not None:
        s_policy = float(s_eval)
    else:
        s_policy = float(base_s_num if base_s_num is not None else base_s_ana)

    def _eval_case(p: dict[str, float]) -> tuple[float, float | None, float]:
        s_ana = critical_sterilization_rate(F=p["F"], g0=p["g0"], p_A=p["p_A"])["s_star"]
        s_num = numerical_critical_s(
            F=p["F"], g0=p["g0"], p_A=p["p_A"], p_S=p["p_S"],
            N0=N0, T=T, I=p["I"], Kc=p["Kc"],
        )
        n_end = simulate(
            F=p["F"], g0=p["g0"], p_A=p["p_A"], p_S=p["p_S"],
            N0=N0, T=T, s=s_policy, I=p["I"], Kc=p["Kc"],
        ).N[-1]
        return float(s_ana), s_num, float(n_end)

    base_N_T = simulate(
        F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, T=T, s=s_policy, I=I, Kc=Kc
    ).N[-1]

    records_s_ana: list[dict[str, Any]] = []
    records_s_num: list[dict[str, Any]] = []
    records_N_T: list[dict[str, Any]] = []

    for sym in TORNADO_PARAM_ORDER:
        bval = base_params[sym]
        if sym == "I" and bval == 0.0:
            # 基线 I=0 时 ±20% 恒为 0，不混入龙卷风排序
            continue

        low_in = _clamp_param(sym, bval * (1.0 - delta), bval)
        high_in = _clamp_param(sym, bval * (1.0 + delta), bval)
        label = PARAM_CN_LABELS[sym]

        s_ana_lo, s_num_lo, n_lo = _eval_case(dict(base_params, **{sym: low_in}))
        s_ana_hi, s_num_hi, n_hi = _eval_case(dict(base_params, **{sym: high_in}))

        records_s_ana.append(
            {
                "symbol": sym,
                "label": label,
                "input_low": low_in,
                "input_high": high_in,
                "out_at_low": s_ana_lo,
                "out_at_high": s_ana_hi,
                "swing": abs(s_ana_hi - s_ana_lo),
            }
        )
        s_num_lo_sort = 1.0 if s_num_lo is None else s_num_lo
        s_num_hi_sort = 1.0 if s_num_hi is None else s_num_hi
        records_s_num.append(
            {
                "symbol": sym,
                "label": label,
                "input_low": low_in,
                "input_high": high_in,
                "out_at_low": s_num_lo,
                "out_at_high": s_num_hi,
                "infeasible_low": s_num_lo is None,
                "infeasible_high": s_num_hi is None,
                "swing": abs(s_num_hi_sort - s_num_lo_sort),
            }
        )
        records_N_T.append(
            {
                "symbol": sym,
                "label": label,
                "input_low": low_in,
                "input_high": high_in,
                "out_at_low": n_lo,
                "out_at_high": n_hi,
                "swing": abs(n_hi - n_lo),
            }
        )

    # 若基线 I=0 且给定高档迁入值，单独记录迁入情景跳变（不与 ±20% 混排）
    immigration_shift: dict[str, Any] | None = None
    if I == 0.0 and I_alt_high is not None and I_alt_high > 0.0:
        _, s_num_hi, n_hi = _eval_case(dict(base_params, I=float(I_alt_high)))
        immigration_shift = {
            "I_high": float(I_alt_high),
            "s_num_at_high": s_num_hi,
            "infeasible_at_high": s_num_hi is None,
            "N_T_at_high": n_hi,
        }

    records_s_ana.sort(key=lambda r: r["swing"])
    records_s_num.sort(key=lambda r: r["swing"])
    records_N_T.sort(key=lambda r: r["swing"])

    return {
        "s_policy": s_policy,
        "base_s_analytical": float(base_s_ana),
        "base_s_numerical": base_s_num,
        "base_N_T": float(base_N_T),
        "s_analytical_bars": records_s_ana,
        "s_numerical_bars": records_s_num,
        "N_T_bars": records_N_T,
        "immigration_shift": immigration_shift,
    }


def monte_carlo_analysis(
    param_ranges: dict[str, tuple[float, float]],
    T: int = 10,
    s: float = 0.0,
    a: float = 0.0,
    phi: float = 0.0,
    n_samples: int = 5000,
    seed: int = 42,
    fixed_params: dict[str, float] | None = None,
    use_density_dependence: bool = True,
) -> dict[str, Any]:
    """在 [低值, 高值] 范围内均匀抽样 n_samples 次，报告中位数与 90% 区间 [P5, P95]。

    使用独立随机数生成器 np.random.default_rng(seed)，保证固定随机种子时结果严格可复现。
    """
    if n_samples < 1:
        raise ValueError(f"蒙特卡洛次数 n_samples 必须 >= 1: {n_samples}")

    fixed = dict(fixed_params or {})
    rng = np.random.default_rng(seed)

    required_keys = ("F", "g0", "p_A", "p_S", "Kc", "I", "N0")
    draws: dict[str, np.ndarray] = {}
    for key in required_keys:
        if key in param_ranges:
            lo, hi = param_ranges[key]
            if lo > hi:
                raise ValueError(f"参数 '{key}' 的低值 ({lo}) 大于高值 ({hi})")
            arr = rng.uniform(lo, hi, size=n_samples)
        elif key in fixed:
            arr = np.full(n_samples, float(fixed[key]), dtype=float)
        else:
            raise KeyError(f"蒙特卡洛缺少参数 '{key}' 的抽样区间或固定值")

        if key in PROBABILITY_PARAMS:
            # 存活率上限（PROBABILITY_CAP）由调用方在构造 param_ranges 时统一施加（见 main._extract_mc_ranges）；
            # 此处仅保证落在概率合法域 [0, 1] 内
            arr = np.clip(arr, 0.0, 1.0)
        draws[key] = arr

    s_star_samples = np.zeros(n_samples, dtype=float)
    N_trajectories = np.zeros((n_samples, T + 1), dtype=float)

    for idx in range(n_samples):
        f_i = float(draws["F"][idx])
        g0_i = float(draws["g0"][idx])
        pa_i = float(draws["p_A"][idx])
        ps_i = float(draws["p_S"][idx])
        kc_i = float(draws["Kc"][idx]) if use_density_dependence else None
        im_i = float(draws["I"][idx])
        n0_i = float(draws["N0"][idx])

        s_star_samples[idx] = critical_sterilization_rate(
            F=f_i, g0=g0_i, p_A=pa_i
        )["s_star"]

        sim = simulate(
            F=f_i,
            g0=g0_i,
            p_A=pa_i,
            p_S=ps_i,
            N0=n0_i,
            T=T,
            s=s,
            a=a,
            phi=phi,
            I=im_i,
            Kc=kc_i,
        )
        N_trajectories[idx, :] = sim.N

    s_p5, s_p95 = np.percentile(s_star_samples, [5.0, 95.0])
    N_p5_traj = np.percentile(N_trajectories, 5.0, axis=0)
    N_p95_traj = np.percentile(N_trajectories, 95.0, axis=0)
    N_med_traj = np.median(N_trajectories, axis=0)

    N_y5_ci = (
        (float(N_p5_traj[5]), float(N_p95_traj[5])) if T >= 5 else None
    )
    N_y10_ci = (
        (float(N_p5_traj[10]), float(N_p95_traj[10])) if T >= 10 else None
    )

    return {
        "n_samples": n_samples,
        "seed": seed,
        "draws": draws,
        "s_star_samples": s_star_samples,
        "s_star_median": float(np.median(s_star_samples)),
        "s_star_ci90": (float(s_p5), float(s_p95)),
        "N_trajectories": N_trajectories,
        "N_median_traj": N_med_traj,
        "N_p5_traj": N_p5_traj,
        "N_p95_traj": N_p95_traj,
        "N_year5_median": float(N_med_traj[5]) if T >= 5 else None,
        "N_year5_ci90": N_y5_ci,
        "N_year10_median": float(N_med_traj[10]) if T >= 10 else None,
        "N_year10_ci90": N_y10_ci,
    }

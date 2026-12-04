"""灵敏度分析（±20% 龙卷风图）与蒙特卡洛不确定性分析模块（《模型规格 v1》第 7 节）。"""

from __future__ import annotations

from typing import Any

import numpy as np

from model import critical_sterilization_rate, numerical_critical_s, simulate


PROBABILITY_PARAMS = {"g0", "p_A", "p_S"}
TORNADO_PARAM_ORDER = ("F", "g0", "p_A", "p_S", "Kc", "I")
PARAM_CN_LABELS = {
    "F": "繁殖率 F",
    "g0": "幼猫存活率 g0",
    "p_A": "可育成猫存活率 p_A",
    "p_S": "绝育成猫存活率 p_S",
    "Kc": "容纳量参数 Kc",
    "I": "年迁入成猫数 I",
}


def _clamp_param(name: str, value: float) -> float:
    if name in PROBABILITY_PARAMS:
        return float(np.clip(value, 0.0, 1.0))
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
    """对 F, g0, p_A, p_S, Kc, I 各上下浮动 ±20%，计算对 s* 与第 T 年猫数的影响。

    边界处理约定：
        1. 存活率参数 g0, p_A, p_S 上浮后截断至 [0, 1]。
        2. 若基线 I = 0 且提供了 I_alt_high（参数表高档迁入），则用 [0, I_alt_high] 展示迁入敏感性；
           否则按 0 * (1 ± 20%) = 0 计算。
        3. 第 T 年猫数默认在基线解析临界绝育比例 s_eval = s*_base 下评估（亦可指定 s_eval=0）。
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
    s_policy = float(base_s_ana if s_eval is None else s_eval)

    base_s_num_raw = numerical_critical_s(
        F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, T=T, I=I, Kc=Kc
    )
    base_s_num = 1.0 if base_s_num_raw is None else float(base_s_num_raw)

    base_N_T = simulate(
        F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, T=T, s=s_policy, I=I, Kc=Kc
    ).N[-1]

    records_s_ana: list[dict[str, Any]] = []
    records_s_num: list[dict[str, Any]] = []
    records_N_T: list[dict[str, Any]] = []

    for sym in TORNADO_PARAM_ORDER:
        bval = base_params[sym]
        if sym == "I" and bval == 0.0 and I_alt_high is not None and I_alt_high > 0.0:
            low_in, high_in = 0.0, float(I_alt_high)
            label = f"{PARAM_CN_LABELS[sym]} (0→{I_alt_high:g})"
        else:
            low_in = _clamp_param(sym, bval * (1.0 - delta))
            high_in = _clamp_param(sym, bval * (1.0 + delta))
            label = PARAM_CN_LABELS[sym]

        p_low = dict(base_params, **{sym: low_in})
        p_high = dict(base_params, **{sym: high_in})

        s_ana_lo = critical_sterilization_rate(
            F=p_low["F"], g0=p_low["g0"], p_A=p_low["p_A"]
        )["s_star"]
        s_ana_hi = critical_sterilization_rate(
            F=p_high["F"], g0=p_high["g0"], p_A=p_high["p_A"]
        )["s_star"]

        s_num_lo_raw = numerical_critical_s(
            F=p_low["F"],
            g0=p_low["g0"],
            p_A=p_low["p_A"],
            p_S=p_low["p_S"],
            N0=N0,
            T=T,
            I=p_low["I"],
            Kc=p_low["Kc"],
        )
        s_num_hi_raw = numerical_critical_s(
            F=p_high["F"],
            g0=p_high["g0"],
            p_A=p_high["p_A"],
            p_S=p_high["p_S"],
            N0=N0,
            T=T,
            I=p_high["I"],
            Kc=p_high["Kc"],
        )
        s_num_lo = 1.0 if s_num_lo_raw is None else float(s_num_lo_raw)
        s_num_hi = 1.0 if s_num_hi_raw is None else float(s_num_hi_raw)

        N_lo = simulate(
            F=p_low["F"],
            g0=p_low["g0"],
            p_A=p_low["p_A"],
            p_S=p_low["p_S"],
            N0=N0,
            T=T,
            s=s_policy,
            I=p_low["I"],
            Kc=p_low["Kc"],
        ).N[-1]
        N_hi = simulate(
            F=p_high["F"],
            g0=p_high["g0"],
            p_A=p_high["p_A"],
            p_S=p_high["p_S"],
            N0=N0,
            T=T,
            s=s_policy,
            I=p_high["I"],
            Kc=p_high["Kc"],
        ).N[-1]

        records_s_ana.append(
            {
                "symbol": sym,
                "label": label,
                "input_low": low_in,
                "input_high": high_in,
                "out_at_low": float(s_ana_lo),
                "out_at_high": float(s_ana_hi),
                "swing": float(abs(s_ana_hi - s_ana_lo)),
            }
        )
        records_s_num.append(
            {
                "symbol": sym,
                "label": label,
                "input_low": low_in,
                "input_high": high_in,
                "out_at_low": float(s_num_lo),
                "out_at_high": float(s_num_hi),
                "swing": float(abs(s_num_hi - s_num_lo)),
            }
        )
        records_N_T.append(
            {
                "symbol": sym,
                "label": label,
                "input_low": low_in,
                "input_high": high_in,
                "out_at_low": float(N_lo),
                "out_at_high": float(N_hi),
                "swing": float(abs(N_hi - N_lo)),
            }
        )

    records_s_ana.sort(key=lambda r: r["swing"])
    records_s_num.sort(key=lambda r: r["swing"])
    records_N_T.sort(key=lambda r: r["swing"])

    return {
        "s_policy": s_policy,
        "base_s_analytical": float(base_s_ana),
        "base_s_numerical": float(base_s_num),
        "base_N_T": float(base_N_T),
        "s_analytical_bars": records_s_ana,
        "s_numerical_bars": records_s_num,
        "N_T_bars": records_N_T,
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

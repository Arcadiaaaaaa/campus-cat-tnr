"""验证清单测试（覆盖模型规格第 7 节验证清单第 1 至 4 项）。

注意：本文件中的数值仅为检验数学性质与不变量的合成测试夹具（synthetic fixtures），
不代表任何文献参数或真实校园数据。生产代码只从 params.csv 读取参数。
"""

from __future__ import annotations

import numpy as np
import pytest

from model import (
    critical_sterilization_rate,
    initial_state,
    max_eigenvalue,
    numerical_critical_s,
    simulate,
    simulate_baseline,
    transition_matrix,
)
from sensitivity import monte_carlo_analysis


# ---------------------------------------------------------------------------
# 验证清单第 1 项：无迁入、无密度制约时，s = s* 的转移矩阵最大特征值等于 1
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("F", "g0", "p_A"),
    [
        (2.0, 0.4, 0.7),   # p_A + g0*F = 1.5 > 1 -> s* = 1/3
        (3.0, 0.5, 0.6),   # p_A + g0*F = 2.1 > 1 -> s* = 11/21
        (1.2, 0.35, 0.8),  # p_A + g0*F = 1.22 > 1
        (4.5, 0.25, 0.5),  # p_A + g0*F = 1.625 > 1
    ],
)
def test_checklist_1_eigenvalue_at_s_star_equals_one(
    F: float, g0: float, p_A: float
) -> None:
    """当 p_A + g0*F > 1 时，解析 s* 在 (0, 1) 内，且 numpy 算得的 M(s*) 最大特征值等于 1。"""
    res = critical_sterilization_rate(F=F, g0=g0, p_A=p_A)
    s_star = res["s_star"]

    expected_s_star = 1.0 - 1.0 / (p_A + g0 * F)
    assert 0.0 < s_star < 1.0
    assert s_star == pytest.approx(expected_s_star, rel=1e-12, abs=1e-12)

    M_star = transition_matrix(F=F, g=g0, p_A=p_A, s=s_star)
    eig_max = max_eigenvalue(M_star)
    assert eig_max == pytest.approx(1.0, abs=1e-10)
    assert res["lambda_max"] == pytest.approx(1.0, abs=1e-10)

    # 验证当 s < s* 时最大特征值 > 1，当 s > s* 时最大特征值 < 1
    assert max_eigenvalue(transition_matrix(F, g0, p_A, s_star * 0.5)) > 1.0
    assert max_eigenvalue(transition_matrix(F, g0, p_A, min(1.0, s_star + 0.1))) < 1.0


@pytest.mark.parametrize(
    ("F", "g0", "p_A"),
    [
        (1.0, 0.3, 0.7),   # p_A + g0*F = 1.0 -> 恰好不增长，s* = 0
        (0.8, 0.2, 0.6),   # p_A + g0*F = 0.76 < 1 -> 自然衰减，s* = 0
    ],
)
def test_checklist_1_non_growing_population_gives_zero_s_star(
    F: float, g0: float, p_A: float
) -> None:
    """当 p_A + g0*F <= 1 时，不干预种群也不增长，s* 取 0，且 M(0) 最大特征值 <= 1。"""
    res = critical_sterilization_rate(F=F, g0=g0, p_A=p_A)
    assert res["s_star"] == 0.0
    assert max_eigenvalue(transition_matrix(F, g0, p_A, 0.0)) <= 1.0 + 1e-12


# ---------------------------------------------------------------------------
# 验证清单第 2 项：s = 0 时，结果与无干预基线完全一致
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("Kc", [None, 80.0])
@pytest.mark.parametrize("I", [0.0, 5.0])
@pytest.mark.parametrize("N0", [30.0, 60.0, 100.0])
def test_checklist_2_zero_sterilization_matches_baseline_identically(
    Kc: float | None, I: float, N0: float
) -> None:
    """在有无密度制约、有无迁入、不同 N0 下，s=0（且 a=0, φ=0）与无干预基线完全一致。"""
    F, g0, p_A, p_S = 2.2, 0.4, 0.7, 0.8
    T = 10

    base = simulate_baseline(
        F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, T=T, I=I, Kc=Kc
    )
    intervened_zero = simulate(
        F=F,
        g0=g0,
        p_A=p_A,
        p_S=p_S,
        N0=N0,
        T=T,
        s=0.0,
        a=0.0,
        phi=0.0,
        I=I,
        Kc=Kc,
        c_T=1.0,
        c_a=0.5,
        c_f=10.0,
    )

    np.testing.assert_allclose(intervened_zero.K, base.K, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(intervened_zero.A, base.A, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(intervened_zero.S, base.S, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(intervened_zero.N, base.N, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(intervened_zero.S, 0.0, rtol=0.0, atol=1e-14)
    assert intervened_zero.total_cost == 0.0


# ---------------------------------------------------------------------------
# 验证清单第 3 项：任何时刻种群数都不为负
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("s", [0.0, 0.35, 0.8, 1.0])
@pytest.mark.parametrize("a", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("phi", [0.0, 0.6, 1.0])
@pytest.mark.parametrize("I", [0.0, 3.0])
@pytest.mark.parametrize("N0", [0.0, 30.0, 100.0])
def test_checklist_3_population_never_negative(
    s: float, a: float, phi: float, I: float, N0: float
) -> None:
    """遍历边界与极端合法策略（含 s=1, a=1, φ=1, N0=0），任何时刻 K, A, S, N 均不为负。"""
    F, g0, p_A, p_S, Kc = 2.5, 0.45, 0.65, 0.8, 60.0

    K0, A0, S0 = initial_state(F=F, g0=g0, p_A=p_A, N0=N0)
    assert K0 >= 0.0 and A0 >= 0.0 and S0 == 0.0
    assert (K0 + A0 + S0) == pytest.approx(N0, abs=1e-10)

    sim = simulate(
        F=F,
        g0=g0,
        p_A=p_A,
        p_S=p_S,
        N0=N0,
        T=15,
        s=s,
        a=a,
        phi=phi,
        I=I,
        Kc=Kc,
    )

    assert np.all(np.isfinite(sim.K))
    assert np.all(np.isfinite(sim.A))
    assert np.all(np.isfinite(sim.S))
    assert np.all(np.isfinite(sim.N))
    assert np.all(sim.K >= 0.0)
    assert np.all(sim.A >= 0.0)
    assert np.all(sim.S >= 0.0)
    assert np.all(sim.N >= 0.0)


# ---------------------------------------------------------------------------
# 验证清单第 4 项：固定随机种子，结果可复现
# ---------------------------------------------------------------------------
def test_checklist_4_fixed_seed_reproducibility() -> None:
    """相同随机种子下蒙特卡洛抽样及 90% 区间完全一致；不同种子结果不同。"""
    ranges = {
        "F": (1.5, 3.0),
        "g0": (0.25, 0.55),
        "p_A": (0.55, 0.80),
        "p_S": (0.65, 0.90),
        "Kc": (40.0, 120.0),
        "I": (0.0, 6.0),
        "N0": (30.0, 100.0),
    }

    mc_run1 = monte_carlo_analysis(
        param_ranges=ranges, T=10, s=0.5, a=0.0, phi=0.0, n_samples=200, seed=20261204
    )
    mc_run2 = monte_carlo_analysis(
        param_ranges=ranges, T=10, s=0.5, a=0.0, phi=0.0, n_samples=200, seed=20261204
    )
    mc_diff_seed = monte_carlo_analysis(
        param_ranges=ranges, T=10, s=0.5, a=0.0, phi=0.0, n_samples=200, seed=99999
    )

    # 相同种子必须逐元素严格相等
    np.testing.assert_array_equal(mc_run1["s_star_samples"], mc_run2["s_star_samples"])
    np.testing.assert_array_equal(mc_run1["N_trajectories"], mc_run2["N_trajectories"])
    assert mc_run1["s_star_ci90"] == mc_run2["s_star_ci90"]
    assert mc_run1["N_year10_ci90"] == mc_run2["N_year10_ci90"]

    # 不同种子结果应当不同
    assert not np.array_equal(
        mc_run1["s_star_samples"], mc_diff_seed["s_star_samples"]
    )


def test_numerical_critical_s_matches_or_bounds_properly() -> None:
    """有迁入时数值临界比例使第 T 年总猫数不超过 N0，且随迁入增加而单调不减。"""
    F, g0, p_A, p_S, Kc, N0 = 2.0, 0.4, 0.7, 0.75, 80.0, 60.0
    s_num_0 = numerical_critical_s(F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, T=10, I=0.0, Kc=Kc)
    s_num_low = numerical_critical_s(F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, T=10, I=3.0, Kc=Kc)

    assert s_num_0 is not None and s_num_low is not None
    assert 0.0 <= s_num_0 <= s_num_low <= 1.0

    sim_check = simulate(
        F=F, g0=g0, p_A=p_A, p_S=p_S, N0=N0, T=10, s=s_num_low, I=3.0, Kc=Kc
    )
    assert sim_check.N[-1] <= N0 + 1e-4

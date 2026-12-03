# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""SMM performance data (alpha_RUS, C_smm) shown in the appendix of Kanasugi et al., arXiv:2603.22778v3, and their interpolation."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

_THETA = np.array([1.000000000e-07, 1.832980711e-07, 3.359818286e-07, 6.158482111e-07, 1.128837892e-06,
             2.069138081e-06, 3.792690191e-06, 6.951927962e-06, 1.274274986e-05, 2.335721469e-05,
             4.281332399e-05, 7.847599704e-05, 1.438449888e-04, 2.636650899e-04, 4.832930239e-04,
             8.858667904e-04, 1.623776739e-03, 2.976351442e-03, 5.455594781e-03, 1.000000000e-02,
             1.832980711e-02, 3.359818286e-02, 6.158482111e-02, 1.000000000e-01])

_DATA = {
    (0.001, 'accuracy'): dict(
        runtime=np.array([ 2.001113892,  2.002227783,  2.004516602,  2.009155273,  2.018554688,  2.037109375,  2.075195312,
              2.15234375 ,  2.142578125,  2.2890625  ,  2.578125   ,  3.171875   ,  4.375      ,  6.8125     ,
             11.75       , 21.75       , 20.75       , 40.5        , 87.         , 87.         , 87.         ,
             87.         , 87.         , 87.         ]),
        alpha=np.array([0.081612199, 0.079779351, 0.078763128, 0.078261113, 0.078280492, 0.07835598 , 0.079398524,
             0.080982384, 0.08098524 , 0.079220755, 0.07743998 , 0.076252928, 0.075177532, 0.073983704,
             0.072293732, 0.069488207, 0.062211186, 0.049336659, 0.032260461, 0.0176     , 0.009601847,
             0.005238379, 0.002857847, 0.00176    ])),
    (0.001, 'speed'): dict(
        runtime=np.array([ 2.001113892,  2.002227783,  2.004516602,  2.009155273,  2.018554688,  2.037109375,  2.075195312,
              2.15234375 ,  2.142578125,  2.2890625  ,  2.578125   ,  3.171875   ,  4.375      ,  4.21875    ,
              4.0625     ,  3.9375     ,  3.78125    ,  3.625      ,  3.46875    ,  3.3125     ,  3.15625    ,
              4.375      ,  6.875      , 12.5        ]),
        alpha=np.array([0.081612199, 0.079779351, 0.078763128, 0.078261113, 0.078280492, 0.07835598 , 0.079398524,
             0.080982384, 0.08098524 , 0.079220755, 0.07743998 , 0.076252928, 0.075177532, 0.084063662,
             0.117568851, 0.183261838, 0.298757994, 0.497744083, 0.839688736, 1.422386083, 2.36563883 ,
             2.109838568, 1.804090141, 1.27037057 ])),
    (0.0005, 'accuracy'): dict(
        runtime=np.array([  2.011230469,   2.022460938,   2.045410156,   2.091796875,   2.086914062,   2.17578125 ,
               2.35546875 ,   2.7109375  ,   3.4375     ,   4.90625    ,   7.875      ,  13.875      ,
              13.25       ,  25.         ,  49.         , 104.         , 104.         , 104.         ,
             104.         , 104.         , 104.         , 104.         , 104.         , 104.         ]),
        alpha=np.array([2.092408478e-02, 2.099897938e-02, 2.131074492e-02, 2.176485875e-02, 2.148889184e-02,
             2.110380510e-02, 2.082138098e-02, 2.053805932e-02, 2.040374711e-02, 2.030198601e-02,
             2.017642729e-02, 1.993682916e-02, 1.843689749e-02, 1.637213190e-02, 1.338925708e-02,
             9.482238290e-03, 5.173124973e-03, 2.822247360e-03, 1.539703797e-03, 8.400000000e-04,
             4.582699616e-04, 2.500135211e-04, 1.363972461e-04, 8.400000000e-05])),
    (0.0005, 'speed'): dict(
        runtime=np.array([ 2.011230469,  2.022460938,  2.045410156,  2.091796875,  2.086914062,  2.17578125 ,  2.35546875 ,
              2.7109375  ,  3.4375     ,  3.359375   ,  3.296875   ,  3.21875    ,  3.140625   ,  3.078125   ,
              3.         ,  2.921875   ,  2.84375    ,  2.765625   ,  2.6875     ,  2.625      ,  3.25       ,
              4.5625     ,  7.25       , 13.25       ]),
        alpha=np.array([0.020924085, 0.020998979, 0.021310745, 0.021764859, 0.021488892, 0.021103805, 0.020821381,
             0.020538059, 0.020403747, 0.02253144 , 0.030858419, 0.046864961, 0.074392036, 0.120524514,
             0.197751163, 0.327944024, 0.549387867, 0.928202717, 1.570575951, 2.59508678 , 2.365511578,
             2.109696149, 1.803930849, 1.27015997 ])),
}

# segment indices: accuracy (i_dig, i_step), speed (i_fix, i_cap)
_SEGMENTS = {
    (0.001, "accuracy"): dict(i_dig=17, i_step=12),
    (0.0005, "accuracy"): dict(i_dig=14, i_step=9),
    (0.001, "speed"): dict(i_fix=12, i_cap=20),
    (0.0005, "speed"): dict(i_fix=8, i_cap=19),
}


def _piecewise(x_nodes, y_nodes, pieces):
    """Interpolant of log10(y) on x = log10(theta): pieces = [(i0, i1, "cubic" | "pchip"), ...] (contiguous)."""
    fits = []
    for i0, i1, kind in pieces:
        xs, ys = x_nodes[i0:i1 + 1], np.log10(y_nodes[i0:i1 + 1])
        f = CubicSpline(xs, ys) if (kind == "cubic" and len(xs) >= 3) else PchipInterpolator(xs, ys)
        fits.append((x_nodes[i0], x_nodes[i1], f))

    def evaluate(x):
        x = np.asarray(x, dtype=float)
        out = np.empty_like(x)
        done = np.zeros(x.shape, dtype=bool)
        for k, (a, b, f) in enumerate(fits):
            m = (~done) & (x <= b) if k < len(fits) - 1 else ~done
            m &= x >= (a if k > 0 else -np.inf)
            if np.any(m):
                out[m] = 10.0 ** f(x[m])
                done |= m
        return out
    return evaluate


def rus_clock_starv3_modified(p_ph: float = 1e-3, mode: str = "accuracy"):
    """STAR ver. 3 (SMM) RUS performance from the logical rotation angle (fast block, d = 21)."""
    if mode not in ("accuracy", "speed"):
        raise ValueError(f"Invalid mode: {mode}. Must be 'accuracy' or 'speed'.")
    if p_ph == 1e-3:
        key_p = 0.001
    elif p_ph == 5e-4 or p_ph == 1e-4:
        key_p = 0.0005
    else:
        raise ValueError("Only p_ph=1e-3 or 5e-4/1e-4 is available")
    data, seg = _DATA[(key_p, mode)], _SEGMENTS[(key_p, mode)]
    x_nodes = np.log10(_THETA)
    alpha, runtime = data["alpha"], data["runtime"]
    x_lo, x_hi = x_nodes[0], x_nodes[-1]

    if mode == "accuracy":
        i_dig, i_step = seg["i_dig"], seg["i_step"]
        f_alpha = _piecewise(x_nodes, alpha, [(0, i_dig, "cubic")])
        f_clock = _piecewise(x_nodes, runtime, [(0, i_step, "cubic"), (i_step, i_dig, "pchip")])
        # digital stage only (n = 0): P_L and runtime do not depend on theta
        P_dig = alpha[i_dig + 1] * _THETA[i_dig + 1] * key_p
        C_dig = runtime[i_dig + 1]
        x_dig = x_nodes[i_dig]
        # beyond theta[i_dig] the last analog option is kept while its error is below P_dig
        x_star = max(x_dig, np.log10(P_dig / (alpha[i_dig] * key_p)))

        def func_alpha_rus(theta):
            th = np.abs(np.asarray(theta, dtype=float))
            x = np.log10(th)
            out = np.where(x > x_star, P_dig / (th * key_p),
                           np.where(x > x_dig, alpha[i_dig], f_alpha(np.clip(x, x_lo, x_dig))))
            return out.item() if np.ndim(theta) == 0 else out

        def func_pauli_clock(theta):
            x = np.log10(np.abs(np.asarray(theta, dtype=float)))
            out = np.where(x > x_star, C_dig, np.where(x > x_dig, runtime[i_dig], f_clock(np.clip(x, x_lo, x_dig)))) * 1e-6
            return out.item() if np.ndim(theta) == 0 else out

    else:
        i_fix, i_cap = seg["i_fix"], seg["i_cap"]
        pieces = [(0, i_fix, "cubic"), (i_fix, i_cap, "cubic"), (i_cap, len(_THETA) - 1, "pchip")]
        f_alpha = _piecewise(x_nodes, alpha, pieces)
        f_clock = _piecewise(x_nodes, runtime, pieces)

        def func_alpha_rus(theta):
            x = np.clip(np.log10(np.abs(np.asarray(theta, dtype=float))), x_lo, x_hi)
            out = f_alpha(x)
            return out.item() if np.ndim(theta) == 0 else out

        def func_pauli_clock(theta):
            x = np.clip(np.log10(np.abs(np.asarray(theta, dtype=float))), x_lo, x_hi)
            out = f_clock(x) * 1e-6
            return out.item() if np.ndim(theta) == 0 else out

    return func_alpha_rus, func_pauli_clock

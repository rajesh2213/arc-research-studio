"""Numeric ODE helpers for the physics lab ().

Uses NumPy (core dependency). SciPy ``solve_ivp`` is optional; when absent the
pack falls back to RK4 and records that fact. License posture: NumPy BSD-style
(see docs/DEPENDENCY_LICENSE_AUDIT.md); SciPy BSD when present.
"""

from __future__ import annotations

import math
import os
from typing import Any

                                                                                    
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np


def _scipy_available() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("scipy.integrate") is not None
    except Exception:
        return False


def integrate_harmonic_ode(
    *,
    x0: float,
    v0: float,
    omega: float,
    duration: float,
    sample_count: int,
    prefer_scipy: bool = False,
) -> dict[str, Any]:
    """Integrate x'' = -omega^2 x on [0, duration].

    Default solver is NumPy RK4 (deterministic, no SciPy import). Pass
    ``prefer_scipy=True`` to opt into ``scipy.solve_ivp`` when installed.
    """
    if omega <= 0 or duration < 0 or sample_count < 1:
        raise ValueError("omega must be > 0, duration >= 0, sample_count >= 1")
    if sample_count == 1 and duration != 0:
        raise ValueError("sample_count=1 requires duration=0")
    times = np.linspace(0.0, float(duration), int(sample_count))
    # Default path never imports SciPy (Windows OpenBLAS/thread teardown hangs observed).
    use_scipy = False
    if prefer_scipy:
        use_scipy = _scipy_available()
    solver = "scipy.solve_ivp" if use_scipy else "numpy_rk4"
    if use_scipy:
        from scipy.integrate import solve_ivp

        def fun(_t: float, state: np.ndarray) -> list[float]:
            x, v = float(state[0]), float(state[1])
            return [v, -(omega**2) * x]

        sol = solve_ivp(
            fun,
            (0.0, float(duration) if duration > 0 else 1e-12),
            [float(x0), float(v0)],
            t_eval=times if duration > 0 else [0.0],
            rtol=1e-8,
            atol=1e-10,
            method="RK45",
        )
        if not sol.success:
            raise RuntimeError(sol.message or "solve_ivp failed")
        xs = np.asarray(sol.y[0], dtype=float)
        vs = np.asarray(sol.y[1], dtype=float)
        times = np.asarray(sol.t, dtype=float)
    else:
        xs, vs = _rk4_harmonic(x0=x0, v0=v0, omega=omega, times=times)

                                                          
    closed_x = x0 * np.cos(omega * times) + (v0 / omega) * np.sin(omega * times)
    closed_v = -omega * x0 * np.sin(omega * times) + v0 * np.cos(omega * times)
    max_abs_x = float(np.max(np.abs(xs - closed_x))) if len(xs) else 0.0
    max_abs_v = float(np.max(np.abs(vs - closed_v))) if len(vs) else 0.0
    series = [
        {
            "index": int(i),
            "t": float(times[i]),
            "x": float(xs[i]),
            "v": float(vs[i]),
            "a": float(-(omega**2) * xs[i]),
        }
        for i in range(len(times))
    ]
    return {
        "model_id": "harmonic_ode_numeric",
        "solver": solver,
        "scipy_used": use_scipy,
        "series": series,
        "reference_error": {"max_abs_x": max_abs_x, "max_abs_v": max_abs_v},
        "parameters": {
            "x0": float(x0),
            "v0": float(v0),
            "omega": float(omega),
            "duration": float(duration),
            "sample_count": int(sample_count),
        },
        "dependencies": {
            "numpy": np.__version__,
            "scipy": "used" if use_scipy else "not_selected_default_numpy_rk4",
        },
    }


def _rk4_harmonic(*, x0: float, v0: float, omega: float, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs = np.empty_like(times, dtype=float)
    vs = np.empty_like(times, dtype=float)
    x, v = float(x0), float(v0)
    xs[0], vs[0] = x, v
    w2 = omega * omega
    for i in range(1, len(times)):
        dt = float(times[i] - times[i - 1])
        if dt <= 0:
            xs[i], vs[i] = x, v
            continue

        def deriv(xx: float, vv: float) -> tuple[float, float]:
            return vv, -w2 * xx

        k1x, k1v = deriv(x, v)
        k2x, k2v = deriv(x + 0.5 * dt * k1x, v + 0.5 * dt * k1v)
        k3x, k3v = deriv(x + 0.5 * dt * k2x, v + 0.5 * dt * k2v)
        k4x, k4v = deriv(x + dt * k3x, v + dt * k3v)
        x = x + (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        if not (math.isfinite(x) and math.isfinite(v)):
            raise OverflowError("non-finite state in RK4")
        xs[i], vs[i] = x, v
    return xs, vs


def analytic_constant_acceleration(
    *,
    x0: float,
    v0: float,
    acceleration: float,
    duration: float,
    sample_count: int,
) -> dict[str, Any]:
    times = np.linspace(0.0, float(duration), int(sample_count))
    xs = x0 + v0 * times + 0.5 * acceleration * times * times
    vs = v0 + acceleration * times
    series = [
        {"index": int(i), "t": float(times[i]), "x": float(xs[i]), "v": float(vs[i]), "a": float(acceleration)}
        for i in range(len(times))
    ]
    return {
        "model_id": "constant_acceleration",
        "solver": "analytic_closed_form",
        "scipy_used": False,
        "series": series,
        "parameters": {
            "x0": float(x0),
            "v0": float(v0),
            "acceleration": float(acceleration),
            "duration": float(duration),
            "sample_count": int(sample_count),
        },
    }


def analytic_projectile(
    *,
    x0: float,
    y0: float,
    v0: float,
    angle_deg: float,
    duration: float,
    sample_count: int,
    g: float = 9.81,
) -> dict[str, Any]:
    times = np.linspace(0.0, float(duration), int(sample_count))
    theta = math.radians(float(angle_deg))
    vx0 = v0 * math.cos(theta)
    vy0 = v0 * math.sin(theta)
    xs = x0 + vx0 * times
    ys = y0 + vy0 * times - 0.5 * g * times * times
    series = [
        {
            "index": int(i),
            "t": float(times[i]),
            "x": float(xs[i]),
            "y": float(ys[i]),
            "vx": float(vx0),
            "vy": float(vy0 - g * times[i]),
        }
        for i in range(len(times))
    ]
    return {
        "model_id": "projectile_motion",
        "solver": "analytic_closed_form",
        "scipy_used": False,
        "series": series,
        "parameters": {
            "x0": float(x0),
            "y0": float(y0),
            "v0": float(v0),
            "angle_deg": float(angle_deg),
            "duration": float(duration),
            "sample_count": int(sample_count),
            "g": float(g),
        },
    }


def analytic_simple_harmonic(
    *,
    x0: float,
    v0: float,
    omega: float,
    duration: float,
    sample_count: int,
) -> dict[str, Any]:
    if omega <= 0:
        raise ValueError("omega must be > 0")
    times = np.linspace(0.0, float(duration), int(sample_count))
    xs = x0 * np.cos(omega * times) + (v0 / omega) * np.sin(omega * times)
    vs = -omega * x0 * np.sin(omega * times) + v0 * np.cos(omega * times)
    series = [
        {
            "index": int(i),
            "t": float(times[i]),
            "x": float(xs[i]),
            "v": float(vs[i]),
            "a": float(-(omega**2) * xs[i]),
        }
        for i in range(len(times))
    ]
    return {
        "model_id": "simple_harmonic",
        "solver": "analytic_closed_form",
        "scipy_used": False,
        "series": series,
        "parameters": {
            "x0": float(x0),
            "v0": float(v0),
            "omega": float(omega),
            "duration": float(duration),
            "sample_count": int(sample_count),
        },
    }

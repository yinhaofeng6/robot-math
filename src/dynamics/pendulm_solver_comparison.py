from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp
import time
import csv
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt

g = 9.81
l = 1.0
c = 0.0

def pendulum_ode(t, y):
    theta, omega = y
    return np.array([omega, -(g / l) * np.sin(theta) - c * omega])

def energy(y):
    theta, omega = y
    return 0.5 * (l ** 2) * (omega ** 2) + g * l * (1 - np.cos(theta))

def euler(y0, h, t_end):
    n_steps = round(t_end / h)
    y = y0.copy()
    t = 0.0
    ys = [y0.copy()]
    for _ in range(n_steps):
        y = y + h * pendulum_ode(t, y)
        t = t + h
        ys.append(y.copy())
    return np.array(ys)

def rk4(y0, h, t_end):
    n_steps = round(t_end / h)
    y = y0.copy()
    t = 0.0
    ys = [y0.copy()]
    for _ in range(n_steps):
        k1 = pendulum_ode(t, y)
        k2 = pendulum_ode(t + h/2, y + h/2 * k1)
        k3 = pendulum_ode(t + h/2, y + h/2 * k2)
        k4 = pendulum_ode(t + h, y + h * k3)
        y = y + h/6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t + h
        ys.append(y.copy())

    return np.array(ys)



def scipy_solve(y0, t_end):
    sol = solve_ivp(pendulum_ode, [0, t_end], y0, rtol=1e-10, atol=1e-12)
    return sol.y.T


y0 = np.array([0.1, 0.0]); c = 0.0
sol_ref = solve_ivp(pendulum_ode, [0, 4.0], y0, rtol=1e-13, atol=1e-14)
y_ref = sol_ref.y[:, -1]

hs = [1e-3, 1e-2, 1e-1, 5e-1, 1.0]
errs_e, errs_r, drifts_e, drifts_r = [], [], [], []
for h in hs:
    te, tr = euler(y0, h, 4.0), rk4(y0, h, 4.0)
    errs_e.append(np.linalg.norm(te[-1] - y_ref))
    errs_r.append(np.linalg.norm(tr[-1] - y_ref))
    drifts_e.append(abs(energy(te[-1]) - energy(te[0])) / energy(te[0]))
    drifts_r.append(abs(energy(tr[-1]) - energy(tr[0])) / energy(tr[0]))

out = Path("experiments/results/pendulum_h_sweep.csv")
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["h", "euler_err", "rk4_err", "euler_drift", "rk4_drift"])
    w.writerows(zip(hs, errs_e, errs_r, drifts_e, drifts_r))

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.loglog(hs, errs_e, "-o", color="#1f77b4", label="Euler O(h)")
ax.loglog(hs, errs_r, "-s", color="#ff7f0e", label="RK4 O(h⁴)")
ax.set_xlabel("step size h"); ax.set_ylabel("trajectory error")
ax.set_title("ODE solver error vs step size", loc="left", fontsize=11)
ax.grid(True, which="both", alpha=0.3); ax.legend(frameon=False, fontsize=9)
fig.savefig("experiments/figures/pendulum_error_vs_h.png", dpi=180, facecolor="white")

fig, ax = plt.subplots(figsize=(8, 5.5))
for c_val, color in zip([0.0, 0.5, 6.26, 15.0],
                        ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]):
    c = c_val
    sol = solve_ivp(pendulum_ode, [0, 10.0], [0.5, 0.0], rtol=1e-10, atol=1e-12)
    ax.plot(sol.t, sol.y[0], color=color, label=f"c={c_val}")
ax.set_xlabel("time t (s)"); ax.set_ylabel("θ (rad)")
ax.set_title("Pendulum angle vs time for different damping", loc="left", fontsize=11)
ax.grid(True, alpha=0.3); ax.legend(frameon=False, fontsize=9)
fig.savefig("experiments/figures/pendulum_damping.png", dpi=180, facecolor="white")
c = 0.0   # 复位
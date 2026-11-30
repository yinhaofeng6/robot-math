import sympy as sp
import numpy as np
from scipy.integrate import solve_ivp 
from scipy.linalg import expm
import csv
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt

g, l, m = 9.81, 1.0, 1.0


A = np.array([[0.0, 1.0], [g / l, 0.0]])
B = np.array([[0.0], [1.0 / (m * l**2)]])
print("手推 A =\n", A, "\n手推 B =\n", B)


th, om, u = sp.symbols("theta omega u")
f = sp.Matrix([om, (g / l) * sp.sin(th) + u / (m * l**2)])
x = sp.Matrix([th, om])

A_sym = f.jacobian(x).subs({th: 0, om: 0, u: 0})
B_sym = f.jacobian(sp.Matrix([u])).subs({th: 0, om: 0, u: 0})
print("\nSymPy A =\n", sp.simplify(A_sym))
print("SymPy B =\n", sp.simplify(B_sym))

print("\nA 匹配:", np.allclose(np.array(A_sym, dtype=float), A))
print("B 匹配:", np.allclose(np.array(B_sym, dtype=float), B))


def f_nonlinear(t, x, u_val=0.0):
    theta, omega = x
    return [omega, (g / l) * np.sin(theta) + u_val / (m * l**2)]

def f_linear(t, x, u_val=0.0):
    return A @ x + (B * u_val).flatten()

theta0 = 0.1                      
x0 = np.array([theta0, 0.0])
T = 1.0

sol_nl = solve_ivp(f_nonlinear, [0, T], x0, rtol=1e-10, atol=1e-12)
sol_ln = solve_ivp(f_linear,    [0, T], x0, rtol=1e-10, atol=1e-12)

err = np.linalg.norm(sol_nl.y[:, -1] - sol_ln.y[:, -1])
print(f"θ₀={theta0}  非线性末态θ={sol_nl.y[0, -1]:+.4f}  "
      f"线性末态θ={sol_ln.y[0, -1]:+.4f}  差异={err:.3e}")

theta0s = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5]
T = 1.0
for theta0 in theta0s:
    x0 = np.array([theta0, 0.0])
    nl = solve_ivp(f_nonlinear, [0, T], x0, rtol=1e-10, atol=1e-12)
    ln = solve_ivp(f_linear,    [0, T], x0, rtol=1e-10, atol=1e-12)
    err = np.linalg.norm(nl.y[:, -1] - ln.y[:, -1])
    rel = err / np.linalg.norm(nl.y[:, -1])
    print(f"θ₀={theta0}  非线性末态θ={nl.y[0,-1]:+.3f}  "
          f"差异={err:.3e}  相对误差={rel:.3e}")


x0 = np.array([0.1, 0.0])
T = 1.0
x_cont = expm(A * T) @ x0          

dts = [0.01, 0.05, 0.1, 0.2, 0.5]
for dt in dts:
    n = round(T / dt)
    Ad_euler = np.eye(2) + dt * A                    
    Ad_exact = expm(A * dt)                          
    x_euler = np.linalg.matrix_power(Ad_euler, n) @ x0
    x_exact = np.linalg.matrix_power(Ad_exact, n) @ x0
    print(f"dt={dt}  Euler离散误差={np.linalg.norm(x_euler-x_cont):.3e}  "
          f"精确离散误差={np.linalg.norm(x_exact-x_cont):.3e}")





theta0s = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5]
rel_errs = []
for theta0 in theta0s:
    x0 = np.array([theta0, 0.0])
    nl = solve_ivp(f_nonlinear, [0, 1.0], x0, rtol=1e-10, atol=1e-12)
    ln = solve_ivp(f_linear,    [0, 1.0], x0, rtol=1e-10, atol=1e-12)
    err = np.linalg.norm(nl.y[:, -1] - ln.y[:, -1])
    rel_errs.append(err / np.linalg.norm(nl.y[:, -1]))


x0 = np.array([0.1, 0.0])               
x_cont = expm(A * 1.0) @ x0
dts = [0.01, 0.05, 0.1, 0.2, 0.5]
euler_errs, exact_errs = [], []
for dt in dts:
    n = round(1.0 / dt)
    x_euler = np.linalg.matrix_power(np.eye(2) + dt * A, n) @ x0
    x_exact = np.linalg.matrix_power(expm(A * dt), n) @ x0
    euler_errs.append(np.linalg.norm(x_euler - x_cont))
    exact_errs.append(np.linalg.norm(x_exact - x_cont))


res = Path("experiments/results"); res.mkdir(parents=True, exist_ok=True)
with (res / "pendulum_linearization.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["theta0", "rel_err"])
    w.writerows(zip(theta0s, rel_errs))
with (res / "pendulum_discretization.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["dt", "euler_err", "exact_err"])
    w.writerows(zip(dts, euler_errs, exact_errs))


fig, ax = plt.subplots(figsize=(8, 5.5))
ax.semilogy(theta0s, rel_errs, "-o", color="#1f77b4")
ax.axhline(0.1, color="0.5", ls="--", lw=1, label="10% threshold")
ax.set_xlabel("initial angle θ₀ (rad)"); ax.set_ylabel("relative error")
ax.set_title("Linearization error vs initial deviation", loc="left", fontsize=11)
ax.grid(True, alpha=0.3); ax.legend(frameon=False, fontsize=9)
fig.savefig("experiments/figures/pendulum_linearization_error.png", dpi=180, facecolor="white")


fig, ax = plt.subplots(figsize=(8, 5.5))
ax.loglog(dts, euler_errs, "-o", color="#1f77b4", label="Euler O(dt)")
ax.loglog(dts, exact_errs, "-s", color="#ff7f0e", label="exact exp(A·dt)")
ax.set_xlabel("step size dt (s)"); ax.set_ylabel("discretization error")
ax.set_title("Discretization error vs step size", loc="left", fontsize=11)
ax.grid(True, which="both", alpha=0.3); ax.legend(frameon=False, fontsize=9)
fig.savefig("experiments/figures/pendulum_discretization_error.png", dpi=180, facecolor="white")
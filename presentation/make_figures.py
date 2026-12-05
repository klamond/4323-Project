"""Run the coverage simulation from src/work.py headlessly and save the figures
used in the Milestone 3 slides (presentation/figures/*.pdf) plus a results file
(presentation/figures/results.tex) with the numbers quoted in the slides.

Usage (from the repo root):  python3 presentation/make_figures.py
"""
import ast
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

np.random.seed(4323)

# Load work.py up to (not including) its main sim loop, like gui.py does.
os.chdir(SRC)
path = os.path.join(SRC, "work.py")
tree = ast.parse(open(path).read(), path)
for i, node in enumerate(tree.body):
    if isinstance(node, ast.For):
        tree.body = tree.body[:i]
        break
wk = {"__name__": "work"}
exec(compile(tree, path, "exec"), wk)

W1, C1, wp = wk["W1"], wk["C1"], wk["wp"]
params, GAINS = wk["params"], wk["GAINS"]
Q, R, H, dt, omegaR = wk["Q"], wk["R"], wk["H"], wk["dt"], wk["omegaR"]
zd, yawd = wk["zd"], wk["yawd"]
timeArr = wk["timeArr"]
x_true, x_est, P = wk["x_true"].copy(), wk["x_est"].copy(), wk["P"].copy()

W_THRESH, P1, W_AVG = 0.90, 0.95, 0.95

n = len(timeArr)
log_t, log_true, log_est, log_Pdiag = [], [], [], []
log_conf, log_H, log_frac, log_found, log_u, log_tm = [], [], [], [], [], []
turns = []
prev_pts = None

for t in range(n):
    wp.state = x_est
    target = wp.next()
    if target is None:
        break
    if wp.points != prev_pts:
        turns.append((x_est[8], x_est[10]))
        prev_pts = list(wp.points)
    xd, yd = target
    u = wk["controller"](xd, yd, zd, yawd, x_est, params, GAINS)
    x_true = x_true + wk["update_A"](x_true, u, params, omegaR) * dt + \
        np.random.multivariate_normal(np.zeros(12), Q)
    meas = H @ x_true + np.random.multivariate_normal(np.zeros(6), R)
    x_est, P = wk["EKF"](x_est, P, u, meas, Q, R, H, params, omegaR, dt)
    wk["camera_ft"](x_est, W1, C1, P)

    log_t.append(timeArr[t])
    log_true.append(x_true.copy())
    log_est.append(x_est.copy())
    log_Pdiag.append(np.diag(P).copy())
    log_u.append(u.copy())
    if t % 10 == 0:
        log_tm.append(timeArr[t])
        log_conf.append(W1.confidence.mean())
        log_H.append(W1.shannonGrid().sum())
        log_frac.append((W1.confidence >= W_THRESH).mean())
        log_found.append(len(W1.landmarkfound))

T = np.array(log_t)
XT, XE, PD = np.array(log_true), np.array(log_est), np.array(log_Pdiag)
U = np.array(log_u)
TM = np.array(log_tm)
conf, Hs, frac = np.array(log_conf), np.array(log_H), np.array(log_frac)
mission_time = timeArr[t]

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def save(name):
    plt.savefig(os.path.join(OUT, name))
    plt.close()


def heat(data, title, label, cmap, fname, vmin=None, vmax=None, extra=None):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.set_xlim(0, W1.x_dim)
    ax.set_ylim(0, W1.y_dim)
    im = ax.imshow(data.T, extent=(0, W1.x_dim, 0, W1.y_dim), origin="lower",
                   cmap=cmap, aspect="equal", interpolation="nearest",
                   vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, label=label, fraction=0.035)
    ax.set_title(title)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(False)
    if extra:
        extra(ax)
    save(fname)


# 1. Final confidence map with flown path
heat(W1.confidence, "Final confidence map $E[W^i_t]$", "confidence", "plasma",
     "confidence_map.pdf", 0.5, 1.0)

# Flown path (first 300 s) to show the re-planned lawn-mower pattern
k = T <= 300
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot(XT[k, 8], XT[k, 10], lw=1.0, label="true path")
ax.plot(XE[k, 8], XE[k, 10], "--", lw=0.8, label="EKF estimate")
tx, ty = zip(*[p for p in turns if p[0] <= XT[k, 8].max() + 1])
ax.scatter(tx, ty, s=14, color="tab:red", zorder=3, label="re-plan / waypoint switch")
ax.set_xlim(-5, W1.x_dim)
ax.set_ylim(-10, W1.y_dim + 10)
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("Adaptive lawn-mower path (first 300 s)")
ax.legend(loc="upper right", fontsize=8)
save("path.pdf")


# 2. Visual-factor map with detected targets
def targets_overlay(ax):
    all_t = [it for it in W1.landmarkfile if it[3] == 1]
    found = W1.landmarkfound
    ax.scatter([it[1][1] for it in all_t], [it[2][1] for it in all_t], marker="o",
               s=60, facecolors="none", edgecolors="white", label="targets")
    ax.scatter([it[1][1] for it in found], [it[2][1] for it in found], marker="D",
               s=22, color="lime", label="detected")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.7)


heat(W1.confidenceVisFactor, "Confidence with land-class visual factor", "confidence",
     "plasma", "confidence_visfactor.pdf", 0.5, 1.0)


# Camera perspective (mirrors the 'Quadrotor Perspective' plot in work.py),
# with detected targets scattered by class as work.py does
def found_by_class(ax):
    by_cls = {}
    for it in W1.landmarkfound:
        by_cls.setdefault(it[0], []).append((it[1][1], it[2][1]))
    for cls, pts in by_cls.items():
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, marker="D", label=cls)
    ax.legend(fontsize=8)


heat(W1.relDist, "Quadrotor Perspective", "UAV Camera Depth (m)", "Greys",
     "perspective.pdf", extra=found_by_class)
heat(W1.zz, "Digital surface model (DSM)", "height (m)", "viridis", "dsm.pdf")

# 3. Coverage convergence: average confidence / threshold fraction / entropy
fig, ax1 = plt.subplots(figsize=(6.4, 3.6))
ax1.plot(TM, conf, label=r"mean confidence $\frac{1}{N}\sum E[W^i_t]$")
ax1.plot(TM, frac, label=rf"fraction of cells $\geq {W_THRESH}$")
ax1.axhline(W_AVG, color="k", ls="--", lw=0.8, label=rf"$w_{{avg}}={W_AVG}$")
ax1.set_xlabel("time (s)")
ax1.set_ylabel("value")
ax1.set_ylim(0, 1.02)
ax1.legend(loc="lower right", fontsize=8)
ax1.set_title("Coverage convergence")
save("coverage_convergence.pdf")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(TM, Hs / 1e3, color="tab:red")
ax.set_xlabel("time (s)")
ax.set_ylabel(r"$\sum_i H(T^i_t)$  (kbit)")
ax.set_title("Total map entropy")
save("entropy.pdf")

# 4. EKF: estimation error with 3-sigma bounds (x, y, z)
fig, axs = plt.subplots(3, 1, figsize=(6.4, 4.8), sharex=True)
for a, (name, idx) in zip(axs, [("x", 8), ("y", 10), ("z", 6)]):
    err = XE[:, idx] - XT[:, idx]
    sig = 3 * np.sqrt(PD[:, idx])
    a.plot(T, err, lw=0.7, label="error")
    a.fill_between(T, -sig, sig, color="tab:orange", alpha=0.3, label=r"$\pm3\sigma$")
    a.set_ylabel(f"{name} (m)")
axs[0].legend(loc="upper right", fontsize=8, ncol=2)
axs[0].set_title("EKF estimation error")
axs[-1].set_xlabel("time (s)")
save("ekf_error.pdf")

# 5. Altitude step response (first 20 s) and control inputs
k = T <= 20
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2))
axs[0].plot(T[k], XT[k, 6], label="true z")
axs[0].plot(T[k], XE[k, 6], "--", label="EKF z")
axs[0].axhline(zd, color="k", ls=":", lw=0.8, label="$z_d$")
axs[0].set_xlabel("time (s)")
axs[0].set_ylabel("altitude (m)")
axs[0].set_title("Altitude step 15 $\\to$ 35 m")
axs[0].legend(fontsize=8)
axs[1].plot(T[k], np.rad2deg(XT[k, 0]), label=r"roll $\phi$")
axs[1].plot(T[k], np.rad2deg(XT[k, 2]), label=r"pitch $\theta$")
axs[1].axhline(np.rad2deg(0.3), color="k", ls=":", lw=0.8)
axs[1].axhline(-np.rad2deg(0.3), color="k", ls=":", lw=0.8, label="sat. limit")
axs[1].set_xlabel("time (s)")
axs[1].set_ylabel("angle (deg)")
axs[1].set_title("Attitude (tilt saturation)")
axs[1].legend(fontsize=8)
fig.tight_layout()
save("step_response.pdf")

# 6. Camera confidence profile vs. lateral offset at several altitudes
fig, ax = plt.subplots(figsize=(6.4, 3.4))
xs = np.linspace(0, 40, 400)
for z in (20, 35, 50):
    fx, _ = wk["calcfield"](C1, z)
    m = xs <= fx / 2
    ax.plot(xs[m], wk["vis_confidence"](xs[m], 0, z, C1), label=f"z = {z} m")
ax.axhline(0.95, color="k", ls="--", lw=0.8, label="0.95 (track spacing)")
ax.set_xlabel("offset from boresight (m)")
ax.set_ylabel("$P(c^i)$ (scaled)")
ax.set_title("Camera confidence across the footprint")
ax.legend(fontsize=8)
save("camera_profile.pdf")

# Numbers for the slides
final_conf = W1.confidence.mean()
final_frac = (W1.confidence >= W_THRESH).mean()
n_targets = sum(1 for it in W1.landmarkfile if it[3] == 1)
H0 = W1.initialEntropy
Hf = W1.shannonGrid().sum()
err_xy = np.sqrt((XE[:, 8] - XT[:, 8]) ** 2 + (XE[:, 10] - XT[:, 10]) ** 2)
track_x = sorted({round(x) for x, _ in turns})
n_tracks = len(track_x)
spacing = np.median(np.diff(track_x)) if n_tracks > 1 else 0
# Altitude step metrics (15 -> 35 m)
z = XT[:, 6]
band = 0.02 * abs(zd - 15)
outside = np.where(np.abs(z - zd) > band)[0]
z_settle = T[outside[-1] + 1] if len(outside) else 0.0
z_os = max(0.0, 100 * (z.max() - zd) / (zd - 15))
k10 = np.argmax(z >= 15 + 0.1 * (zd - 15))
k90 = np.argmax(z >= 15 + 0.9 * (zd - 15))
z_rise = T[k90] - T[k10]
with open(os.path.join(OUT, "results.tex"), "w") as f:
    f.write(f"\\newcommand{{\\zsettle}}{{{z_settle:.2f}}}\n")
    f.write(f"\\newcommand{{\\zrise}}{{{z_rise:.2f}}}\n")
    f.write(f"\\newcommand{{\\zovershoot}}{{{z_os:.1f}}}\n")
    f.write(f"\\newcommand{{\\missiontime}}{{{mission_time:.0f}}}\n")
    f.write(f"\\newcommand{{\\finalconf}}{{{100*final_conf:.1f}}}\n")
    f.write(f"\\newcommand{{\\finalfrac}}{{{100*final_frac:.1f}}}\n")
    f.write(f"\\newcommand{{\\entropyred}}{{{100*(1-Hf/H0):.1f}}}\n")
    f.write(f"\\newcommand{{\\ntracks}}{{{n_tracks}}}\n")
    f.write(f"\\newcommand{{\\trackspacing}}{{{spacing:.0f}}}\n")
    f.write(f"\\newcommand{{\\nfound}}{{{len(W1.landmarkfound)}}}\n")
    f.write(f"\\newcommand{{\\ntargets}}{{{n_targets}}}\n")
    f.write(f"\\newcommand{{\\rmsxy}}{{{np.sqrt(np.mean(err_xy**2)):.3f}}}\n")
    f.write(f"\\newcommand{{\\ncells}}{{{W1.nx * W1.ny}}}\n")

print(f"mission time {mission_time:.0f}s, mean conf {final_conf:.3f}, "
      f"frac>={W_THRESH}: {final_frac:.3f}, entropy red {100*(1-Hf/H0):.1f}%, "
      f"tracks {n_tracks} @ {spacing}m, found {len(W1.landmarkfound)}/{n_targets}")

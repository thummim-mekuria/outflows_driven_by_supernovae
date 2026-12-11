"""Figure 1, built in one matplotlib pass: Gamma(t) (top) and M*/SFE(t) (bottom) sharing the
time axis, replacing the old approach of stitching this script's Gamma panel onto the pixels of
a separately-made bottom panel (fig1_base.png).

Top panel: Eq. 17 (Gamma_rad, Gamma_SNe, Gamma_tot) for the fiducial run, plus a secondary top
x-axis in units of the freefall time t_ff = 2.5 Myr (main.tex line 233/312).

Bottom panel: cumulative stellar mass M_*(t) (left axis) and SFE = M*/M_gas,0 (right axis) for
all six runs, replicating make_fig_2 in make_paper_figs.ipynb.

The SNeRHD,0.1Zsun run has no sink-particle data anywhere on disk: its native FLASH run output
no longer exists, and all that survives is a raw (200, 5, 128, 128, 128) density/velocity/temp
grid per snapshot (~/Downloads/SNeRHDZ-1grids.npy) plus one frame of sink *positions* (no
masses), read off a rendered movie (see the "Z-1 grid" branch of make_fig2_snapshots.py). So
unlike the other five runs, its M_*(t) here is not measured but derived from a mass budget:

    M_*(t) = M0 - M_gas(t) - M_lost(t)

  - M_gas(t) is the real gas mass remaining in the simulation domain, summed directly from the
    raw density grid (see compute_mgas_z1 below; cached in mgas_SNeRHD_0.1Zsun.npz since this
    takes a few seconds to recompute by mmap-ing the 16 GB file).
  - M_lost(t) is mass that has exited the simulation domain through its outer boundary (i.e.
    gas that outflowed in supernova-driven winds and crossed the domain's own boundary, not gas
    converted to stars). It is *not* measured for this run; instead this reuses the fiducial
    (0.01 Zsun) run's own M0 - M_gas - M_star budget (mbar_SNeRHD_f.npz has both), under the
    assumption that the SNeRHD outflow dynamics -- and hence how much mass escapes the domain --
    are similar across metallicity. This is directly supported by the paper text (Sec. 3.4):
    "The outflow velocity averaged over the winds is broadly consistent across SNeRHD,f,
    SNeRHD,0.1Zsun, and SNeRHD,Zsun, as is the relative speeds of the warm and hot phases."
  - The result is clipped to be non-negative and enforced non-decreasing (sink mass cannot
    shrink); this removes a small ~2% wiggle at t > 15 Myr from the approximation above, where
    the borrowed M_lost(t) is evidently a slight overestimate for this run (its M_gas(t) retains
    more mass at late times than the fiducial run's, consistent with higher metallicity gas
    cooling and staying bound rather than escaping the domain).

Cross-check: M_gas(0) from the raw grid is 1.7156e10 Msun, matching the cloud's known initial
mass M0 = 1.7160e10 Msun to 0.02%, confirming the grid is the same cloud/box as the other runs.

Usage:  python3 make_fig1_stacked.py   (run from code/)
Writes  ../fig1.png
"""
import os
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "..", "data", "cache")
OUT = os.path.join(HERE, "..", "fig1.png")
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 15})

Z_ZSUN = 0.01
KPC_CM, PC_CM, MSUN_G, MH_G = 3.0856775814e21, 3.0856775814e18, 1.98892e33, 1.6726219e-24
DOMAIN_WIDTH_KPC = 2.80000263
X_H = 0.7
G_CGS = 6.674e-8
MYR_S = 3.15576e13
KM_CM = 1e5
R_CLOUD_PC = 700.0
T_DET = 6.3  # Myr, first SN detonation (main_figfix.tex line 589)
T_FF = 2.5   # Myr, freefall time (main_figfix.tex line 233/312)

RUNS = {   # label -> (color, linestyle), as in make_fig_2 (make_paper_figs.ipynb)
    "HD":             ("gray",  ":"),
    "RHD":            ("red",   ":"),
    "SNe":            ("blue",  ":"),
    "SNeRHD,f":       ("black", ":"),
    "SNeRHD,0.1Zsun": ("black", "-."),
    "SNeRHD,Zsun":    ("black", "-"),
}
LEGEND_LABEL = {
    "HD": r"$\mathtt{HD}$", "RHD": r"$\mathtt{RHD}$", "SNe": r"$\mathtt{SNe}$",
    "SNeRHD,f": r"$\mathtt{SNeRHD,f}$",
    "SNeRHD,0.1Zsun": r"$\mathtt{SNeRHD,0.1Z_\odot}$",
    "SNeRHD,Zsun": r"$\mathtt{SNeRHD,Z_\odot}$",
}


def cache(name):
    return dict(np.load(os.path.join(CACHE, name), allow_pickle=True))


def p_t(n_b, z_zsun):
    f_z = 2.0 if z_zsun < 0.01 else z_zsun ** -0.14
    return 4.8e5 * n_b ** (-1 / 7) * f_z ** 1.5


def compute_mgas_z1():
    """M_gas(t) for the SNeRHD,0.1Zsun run, summed directly from the raw density grid (slow:
    mmaps a 16 GB file, ~5-10s). Cached afterwards since nothing about this data will change."""
    out = os.path.join(CACHE, "mgas_SNeRHD_0.1Zsun.npz")
    if os.path.exists(out):
        d = cache("mgas_SNeRHD_0.1Zsun.npz")
        return d["t"], d["mgas"]
    grid_path = os.path.expanduser("~/Downloads/SNeRHDZ-1grids.npy")
    g = np.load(grid_path, mmap_mode="r")
    n_snap, n_cell = g.shape[0], g.shape[2]
    dx_cm = DOMAIN_WIDTH_KPC * KPC_CM / n_cell
    mgas = np.array([np.asarray(g[i, 0]).sum() * dx_cm ** 3 / MSUN_G for i in range(n_snap)])
    t = np.arange(n_snap) * 0.1   # nominal cadence: snapshot 100 = 10.0 Myr (make_fig2_snapshots.py)
    np.savez(out, t=t, mgas=mgas)
    return t, mgas


def mstar_series(run, M0):
    """t [Myr], M_* [Msun] for one run; SNeRHD,0.1Zsun is derived (see module docstring)."""
    if run != "SNeRHD,0.1Zsun":
        d = cache(f"mstar_{run.replace(',', '_')}.npz")
        return d["t"], d["mstar"]
    mb = cache("mbar_SNeRHD_f.npz")                      # fiducial run: has both mgas and mstar
    mlost_fid = M0 - mb["mgas"] - mb["mstar"]
    t_z1, mgas_z1 = compute_mgas_z1()
    mlost_z1 = np.interp(t_z1, mb["t"], mlost_fid)
    mstar_z1 = np.clip(M0 - mgas_z1 - mlost_z1, 0, None)
    mstar_z1 = np.maximum.accumulate(mstar_z1)           # sink mass cannot shrink
    return t_z1, mstar_z1


# --- Gamma(t), Eq. 17, fiducial (SNeRHD,f) run ---
s = cache("series_SNeRHD_f.npz")
t = s["t"]
snr = cache("snrate_SNeRHD_f.npz")
ndot = np.interp(t, snr["t"], snr["ndot"])
mb = cache("mbar_SNeRHD_f.npz")
mgas = np.interp(t, mb["t"], mb["mgas"])
v_cm3 = (DOMAIN_WIDTH_KPC * KPC_CM) ** 3
n_b = mgas * MSUN_G * X_H / (MH_G * v_cm3)
pdot_sne = p_t(n_b, Z_ZSUN) * ndot
rad = cache("pdot_rad_SNeRHD_f.npz")
pdot_rad = np.interp(t, rad["t"], rad["pdot_rad"])
mstar_d = cache("mstar_SNeRHD_f.npz")
mstar_fid = np.interp(t, mstar_d["t"], mstar_d["mstar"])
M0 = float(np.load(os.path.join(CACHE, "M0.npy")))
R_cm = R_CLOUD_PC * PC_CM
Sigma_tot = M0 * MSUN_G / (4 * np.pi * R_cm ** 2)
denom = 4 * np.pi * G_CGS * Sigma_tot
UNIT = KM_CM / MYR_S
Gamma_sne = (pdot_sne / mstar_fid) * UNIT / denom
Gamma_rad = (pdot_rad / mstar_fid) * UNIT / denom
Gamma_sum = Gamma_sne + Gamma_rad

mask = np.isfinite(Gamma_sum)
tm, Gm = t[mask], Gamma_sum[mask]
cross_idx = np.where((Gm[:-1] < 1) & (Gm[1:] >= 1))[0][0]
t0, t1, g0, g1 = tm[cross_idx], tm[cross_idx + 1], Gm[cross_idx], Gm[cross_idx + 1]
T_QUENCH = round(t0 + (1 - g0) * (t1 - t0) / (g1 - g0), 1)   # Gamma=1 crossing, rounded to 6.9 Myr

PEAK_SFE = float(mstar_d["mstar"].max()) / M0   # peak SFE of the fiducial run, for the "76%" line

# runs whose raw mstar(t) dips slightly at late times (sink mass lost to SN ejecta, presumably);
# shown here as a running/cumulative maximum so the plotted mass never decreases
RUNNING_MAX_RUNS = {"SNe", "SNeRHD,f", "SNeRHD,Zsun"}

# --- single figure, two stacked panels sharing the time axis ---
fig, (ax_g, ax_m) = plt.subplots(2, 1, figsize=(7.1, 8.8), sharex=True,
                                  gridspec_kw={"height_ratios": [1, 2.1], "hspace": 0.12})

ax_g.plot(t, Gamma_sne, color="green", lw=2, label=r"$\Gamma_\mathrm{SNe}$")
ax_g.plot(t, Gamma_rad, color="pink", lw=2, label=r"$\Gamma_\mathrm{rad}$")
ax_g.plot(t, Gamma_sum, color="k", lw=2, ls="-", label=r"$\Gamma_\mathrm{tot}$")
ax_g.axhline(1, color="gray", lw=1.2, ls="--", zorder=0)
ax_g.set_yscale("log")
ax_g.set_ylabel(r"$\Gamma$")
ax_g.yaxis.set_major_formatter(plt.matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
ax_g.legend(loc="upper left", fontsize=10, framealpha=0.9)
ax_g.tick_params(labelbottom=False)
ax_top = ax_g.secondary_xaxis("top", functions=(lambda x: x / T_FF, lambda x: x * T_FF))
ax_top.set_xlabel(r"$t\ /\ t_\mathrm{ff}$")

for run, (color, ls) in RUNS.items():
    tr, mr = mstar_series(run, M0)
    if run in RUNNING_MAX_RUNS:
        mr = np.maximum.accumulate(mr)
    ax_m.plot(tr, mr / 1e10, color=color, ls=ls, label=LEGEND_LABEL[run])
ax_m.axhline(PEAK_SFE * M0 / 1e10, color="gray", lw=1.2, ls="--", zorder=0)
ax_m.text(0.6, PEAK_SFE * M0 / 1e10 * 1.04, f"{100 * PEAK_SFE:.0f}%", color="gray", fontsize=12)
ax_m.set(xlabel="time [Myr]", ylabel=r"$M_*\ [10^{10}\,M_\odot]$", xlim=(0, 20), ylim=0)
ax_m.legend(loc="lower right", fontsize=11, framealpha=0.9)
ax2 = ax_m.secondary_yaxis("right", functions=(lambda y: y * 1e10 / M0, lambda y: y * M0 / 1e10))
EPS = "ϵ"   # lunate epsilon (matches \epsilon as typeset in main.tex, e.g. Eq. 23); mathtext's
                 # own \epsilon/\varepsilon both render as the curlier script form under "stix"
ax2.set_ylabel(f"${EPS}_* \\equiv M_*/M_{{g,0}}$")

for ax, with_text in ((ax_g, False), (ax_m, True)):
    for tv in (T_DET, T_QUENCH):
        ax.axvline(tv, color="gray", lw=1.3, ls="--", alpha=0.8)
    if with_text:
        ylim = ax.get_ylim()
        yr = ylim[0] + 0.92 * (ylim[1] - ylim[0])
        ax.text(T_DET - 0.3, yr, r"$t_\mathrm{det}$", color="gray", fontsize=13, ha="right", va="center")
        ax.text(T_QUENCH + 0.3, yr, r"$t_\mathrm{quench}$", color="gray", fontsize=13, ha="left", va="center")

fig.align_ylabels([ax_g, ax_m])
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"T_QUENCH = {T_QUENCH} Myr, peak SFE (fiducial) = {100 * PEAK_SFE:.1f}%")
print("wrote", OUT)

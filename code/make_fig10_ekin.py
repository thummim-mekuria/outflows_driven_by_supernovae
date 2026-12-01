"""Fig 10 (outflow rainback): outflow velocity v(r) for gas launched from R_launch = 1 kpc,
through the combined stellar + NFW dark matter potential.

A parcel launched with v_init has e_init = Phi(R_launch) + v_init^2 / 2 (conserved), so along its trajectory
    v(r) = sqrt(2 (e_init - Phi(r))),
which drops to zero at R_max (bound) or tends to a positive value as r -> infinity (unbound). Potential as in
the paper text:
    Phi(r) = -G M_* / r - 4 pi G rho_0 R_s^3 / r * ln(1 + r / R_s)
with M_* = eps_term M_g0 (point mass outside the 500 pc starburst), and an NFW halo of M_200 = 1e11 Msun at z = 10
(Planck18), c = 10, R_s = r_200 / c, rho_0 = rho_c(z) (200/3) c^3 / (ln(1+c) - c/(1+c)). This gives
v_esc(1 kpc) = 663 km/s and reproduces the R_max quoted in the text (1.4 / 2 kpc for 240 / 330 km/s).

Phase bands: median +- 1 sigma over t = 6.7-20 Myr of <v_out> per phase in the fiducial run, from the cluster outflow
rates (data/outflow_rates/outflow_rates_SNeRHD.npy, r = 1 kpc, WNM/WIM split at f_ion = 0.5): these medians are the
values in the text (HIM 1830, WIM 320, WNM 250 km/s).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from scipy.optimize import brentq
from astropy.cosmology import Planck18 as cosmo

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
OUT = os.path.join(HERE, "..", "fig10.png")
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 15})

G = 4.30091e-6
Z, M200, CONC, EPS, R_LAUNCH = 10, 1e11, 10, 0.76, 1.0
T0, T1 = 6.7, 20.0
XMAX = 15.0

M0 = float(np.load(os.path.join(DATA, "cache", "M0.npy")))
MSTAR = EPS * M0
rhoc = cosmo.critical_density(Z).to(u.Msun / u.kpc ** 3).value
R200 = (3 * M200 / (4 * np.pi * 200 * rhoc)) ** (1 / 3)
RS = R200 / CONC
RHO0 = rhoc * 200 / 3 * CONC ** 3 / (np.log(1 + CONC) - CONC / (1 + CONC))


def phi(r):
    return -G * MSTAR / r - 4 * np.pi * G * RHO0 * RS ** 3 / r * np.log(1 + r / RS)


def v_of_r(r, v0):
    e = phi(R_LAUNCH) + 0.5 * v0 ** 2 - phi(r)
    return np.where(e > 0, np.sqrt(2 * e), np.nan)


cl = np.load(os.path.join(DATA, "outflow_rates", "outflow_rates_SNeRHD.npy"))[:, :, 1, :]
t = np.arange(cl.shape[-1]) / 10.0
win = (t >= T0) & (t <= T1)
stats = {}
for ph, j in dict(HIM=1, WIM=2, WNM=3).items():
    v = cl[0, j, win] * 3.0857e13
    v = v[np.isfinite(v) & (cl[1, j, win] > 0)]
    stats[ph] = (np.median(v), np.std(v))

r = np.logspace(np.log10(R_LAUNCH), np.log10(XMAX), 2000)
xfrac = lambda f: R_LAUNCH * (XMAX / R_LAUNCH) ** f
fig, ax = plt.subplots(figsize=(6.2, 5.8))

for v0 in (250, 500, 750, 1000, 1250, 1500, 1750, 2000):
    ax.plot(r, v_of_r(r, v0), color="k", lw=0.8, zorder=3)

v_esc = np.sqrt(-2 * phi(r))
ax.plot(r, v_esc, color="gray", lw=2, alpha=0.7, zorder=2)
xe = xfrac(0.45)
ax.text(xe, np.sqrt(-2 * phi(xe)) * 0.9, r"$v_{\rm esc}$", color="gray", fontsize=16)

style = dict(HIM=("crimson", "--", 0.3), WIM=("darkorange", "--", 0.3), WNM=("steelblue", "-", 0.3))
for ph in ("HIM", "WIM", "WNM"):
    c, ls, a = style[ph]
    med, sig = stats[ph]
    lo, hi = v_of_r(r, max(med - sig, 0)), v_of_r(r, med + sig)
    ax.fill_between(r, np.nan_to_num(lo, nan=0), hi, where=np.isfinite(hi), color=c, alpha=a, lw=0, zorder=1)
    ax.plot(r, v_of_r(r, med), color=c, ls=ls, lw=2.2, zorder=4, label=ph)

ax.axvline(R200, color="gray", lw=2, alpha=0.6, zorder=2)
ax.text(R200 * 1.03, 30, r"$R_{\rm vir}$", color="gray", fontsize=16)
ax.set(xlim=(R_LAUNCH, XMAX), ylim=(0, 2200),
       xlabel=r"$R$ [kpc]", ylabel=r"$v$ [km s$^{-1}$]")

fig.subplots_adjust(left=0.17, right=0.97, top=0.97, bottom=0.11)
leg = ax.legend(loc="upper right", fontsize=11)
leg.set_zorder(10)
fig.savefig(OUT, dpi=250)
print("wrote", OUT)

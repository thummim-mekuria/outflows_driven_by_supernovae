"""Stack the Gamma(t) panel (Eq. 17, fiducial run) on top of the original single-panel fig1.png -- preserved
as fig1_base.png -- pixel-aligned on the shared t=0-20 Myr x-axis, same technique as make_fig8_stacked.py:
fig1_base.png's own pixels (frame, curves, legend, the "76%" line) are reused unchanged rather than
regenerated, since make_fig_2 in make_paper_figs.ipynb (the function that actually produces the paper's
Figure 1) does not reproduce the secondary t/t_ff axis or annotation lines baked into fig1_base.png, and the
code that added those is not on this computer. The combined image replaces fig1.png, the one the paper
actually includes.

What this does to fig1_base.png's own pixels:
  - erases its pre-existing "6.7 Myr" vertical line + label (rows 115-887 col 408-411; text rows 143-179
    cols 151-394), which duplicated t_det/t_quench and gets replaced by those two lines instead.
  - crops off its own t/t_ff strip (rows 0-115), which gets redrawn at the top of the new Gamma panel
    instead (t_ff = 2.5 Myr, main_figfix.tex line 233/312; confirmed by measuring fig1.png's own old
    top-axis tick columns, which land exactly on t/t_ff = 0,2,4,6,8).
  - draws two new gray dashed vertical lines (in both panels) at t_det = 6.3 Myr (main_figfix.tex line 589,
    first SN detonation) and t_quench (the time Gamma_tot crosses 1, rounded to 6.9 Myr), labelled only in
    the bottom (fig1) panel to keep the thin top panel uncluttered.

Usage:  python3 make_fig1_stacked.py   (run from code/)
Writes  ../fig1.png
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "..", "data", "cache")
FIG1 = os.path.join(HERE, "..", "fig1_base.png")   # the original single-panel figure, preserved under this name
OUT = os.path.join(HERE, "..", "fig1.png")          # overwrites the paper's actual Figure 1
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


def p_t(n_b, z_zsun):
    f_z = 2.0 if z_zsun < 0.01 else z_zsun ** -0.14
    return 4.8e5 * n_b ** (-1 / 7) * f_z ** 1.5


def cache(name):
    return dict(np.load(os.path.join(CACHE, name)))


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
mstar = np.interp(t, mstar_d["t"], mstar_d["mstar"])
M0 = float(np.load(os.path.join(CACHE, "M0.npy")))
R_cm = R_CLOUD_PC * PC_CM
Sigma_tot = M0 * MSUN_G / (4 * np.pi * R_cm ** 2)
denom = 4 * np.pi * G_CGS * Sigma_tot
UNIT = KM_CM / MYR_S
Gamma_sne = (pdot_sne / mstar) * UNIT / denom
Gamma_rad = (pdot_rad / mstar) * UNIT / denom
Gamma_sum = Gamma_sne + Gamma_rad

mask = np.isfinite(Gamma_sum)
tm, Gm = t[mask], Gamma_sum[mask]
cross_idx = np.where((Gm[:-1] < 1) & (Gm[1:] >= 1))[0][0]
t0, t1, g0, g1 = tm[cross_idx], tm[cross_idx + 1], Gm[cross_idx], Gm[cross_idx + 1]
T_QUENCH = round(t0 + (1 - g0) * (t1 - t0) / (g1 - g0), 1)   # Gamma=1 crossing, rounded to 6.9 Myr

# --- measured frame of fig1.png (1065 x 1012 px): left spine x=150.5, right spine x=925.5,
# top spine x=116.5 (fig1's own t/t_ff axis -- ticks/numbers/label -- lives in rows 0-115 above it) ---
im1_full = mpimg.imread(FIG1)
H1_full, W1 = im1_full.shape[0], im1_full.shape[1]
assert (H1_full, W1) == (1012, 1065), "fig1.png changed size; re-measure the pixel boxes"
LEFT_PX, RIGHT_PX = 150.5, 925.5
left_frac = LEFT_PX / W1
width_frac = (RIGHT_PX - LEFT_PX) / W1

# erase fig1's own pre-existing "6.7 Myr" vertical line + label
im1_full = im1_full.copy()
im1_full[115:888, 408:412] = 1.0
im1_full[143:180, 151:395] = 1.0

# crop off fig1's own t/t_ff strip (rows 0-115) -- it gets redrawn at the top of the gamma panel instead
CROP_ROW = 116
im1 = im1_full[CROP_ROW:]
H1 = im1.shape[0]
TOP_SPINE_PX = 116.5 - CROP_ROW
BOT_SPINE_PX = 886.5 - CROP_ROW

DPI = 150
TOP_PAD_PX, BOT_PAD_PX = 110, 55    # extra top pad holds the relocated t/t_ff ticks + axis label
AXES_H_PX = (RIGHT_PX - LEFT_PX) / 3.0          # 3x as wide as tall
H2 = TOP_PAD_PX + AXES_H_PX + BOT_PAD_PX
bottom_frac = BOT_PAD_PX / H2
height_frac = AXES_H_PX / H2

fig2 = plt.figure(figsize=(W1 / DPI, H2 / DPI), dpi=DPI)
ax = fig2.add_axes([left_frac, bottom_frac, width_frac, height_frac])
ax.plot(t, Gamma_sne, color="darkorange", lw=2, alpha=0.5, label=r"$\Gamma_\mathrm{SNe}$")
ax.plot(t, Gamma_rad, color="teal", lw=2, alpha=0.5, label=r"$\Gamma_\mathrm{rad}$")
ax.plot(t, Gamma_sum, color="k", lw=2, ls="-", label=r"$\Gamma_\mathrm{tot}$")
ax.axhline(1, color="gray", lw=1.2, ls="-", zorder=0)
ax.axvline(T_DET, color="gray", lw=1.3, ls="--", alpha=0.8)
ax.axvline(T_QUENCH, color="gray", lw=1.3, ls="--", alpha=0.8)
ax.set_yscale("log")
ax.set_xlim(0, 20)
ax.set_ylabel(r"$\Gamma$")
ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
ax.set_xticklabels([])
ax.legend(loc="upper left", fontsize=10, ncol=1, framealpha=0.9)
ax_top = ax.secondary_xaxis("top", functions=(lambda x: x / T_FF, lambda x: x * T_FF))
ax_top.set_xlabel(r"$t\ /\ t_\mathrm{ff}$")

fig2.savefig("/tmp/_gamma_panel.png", dpi=DPI)
im2 = mpimg.imread("/tmp/_gamma_panel.png")
H2px, W2 = im2.shape[0], im2.shape[1]
assert W2 == W1, f"width mismatch: gamma panel {W2}px vs fig1 {W1}px"

# redraw the bottom (fig1) panel via imshow so the two lines + labels get real anti-aliased rendering,
# while fig1's own pixels pass through untouched
fig3 = plt.figure(figsize=(W1 / DPI, H1 / DPI), dpi=DPI)
ax3 = fig3.add_axes([0, 0, 1, 1])
ax3.imshow(im1, extent=[0, W1, H1, 0], interpolation="none")
ax3.set_xlim(0, W1)
ax3.set_ylim(H1, 0)
ax3.axis("off")

col_det = LEFT_PX + (T_DET / 20.0) * (RIGHT_PX - LEFT_PX)
col_quench = LEFT_PX + (T_QUENCH / 20.0) * (RIGHT_PX - LEFT_PX)
for col in (col_det, col_quench):
    ax3.plot([col, col], [TOP_SPINE_PX, BOT_SPINE_PX], color="gray", lw=1.3, ls="--", alpha=0.8)
label_row = TOP_SPINE_PX + 90   # clear of fig1's own "6.7 Myr" annotation (rows 27-63 in cropped coords)
ax3.text(col_det - 8, label_row, r"$t_\mathrm{det}$", color="gray", fontsize=13, ha="right", va="center")
ax3.text(col_quench + 8, label_row, r"$t_\mathrm{quench}$", color="gray", fontsize=13, ha="left", va="center")

fig3.savefig("/tmp/_fig1_panel.png", dpi=DPI)
im1_annot = mpimg.imread("/tmp/_fig1_panel.png")
assert im1_annot.shape[1] == W1, f"width mismatch: annotated fig1 panel {im1_annot.shape[1]}px vs {W1}px"
H1b = im1_annot.shape[0]

combo = np.ones((H2px + H1b, W1, im1_annot.shape[2]), dtype=im1_annot.dtype)
combo[:H2px] = im2
combo[H2px:] = im1_annot
os.makedirs(os.path.dirname(OUT), exist_ok=True)
plt.imsave(OUT, combo)
print(f"T_QUENCH = {T_QUENCH} Myr")
print("wrote", OUT, combo.shape[1::-1])

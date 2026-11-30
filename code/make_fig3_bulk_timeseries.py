"""Regenerate fig3.png (paper Fig. 3, \\label{fig:outflow_rates}): bulk outflow time series for the fiducial
SNeRHD,f run -- v_out, Mdot_out, pdot_out, Edot_out vs t, with t_det marked and analytic per-SN reference lines.

This is a reconstruction of make_paper_figs.ipynb's make_fig_5() (its internal name for this figure; the paper's
own figure numbering has drifted from the notebook's cell-level names before, see research-notebook.md), filling
in that function's unresolved "TODO: overlay analytic per-SN yields" with the same Hopkins+18a per-SN terminal-
momentum scaling already used (as a bulk/integrated quantity) in code/make_phase_figs.py's p_sne()/e_sne(), here
evaluated pointwise in time as rates instead of integrated over T0..T1. Ejecta mass/SN (10 Msun) and energy/SN
(1e51 erg) are the paper's own stated values (main_figfix.tex, Sec. on supernova feedback).
"""
import os
import numpy as np
import matplotlib.pyplot as plt

CACHE = "/Users/thummimm/Documents/research/cca/data/cache"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUTFILE = os.path.join(ROOT, "fig3.png")

V_ESC = 665.0          # km/s at r=1kpc (paper text; matches make_phase_figs.py)
Z_ZSUN = 0.01          # fiducial run metallicity
E_PER_SN = 1e51        # erg/SN (paper text)
M_EJ_PER_SN = 10.0     # Msun/SN (paper text)
KPC_CM, MSUN_G, MH_G = 3.0856775814e21, 1.989e33, 1.6726219e-24
DOMAIN_WIDTH_KPC = 2.80000263
X_H = 0.7


def p_t(n_b, z_zsun):
    """Per-SN terminal momentum, Hopkins et al. (2018a) eq. D23-D24 scaling (E_ej=1e51 erg), as in make_phase_figs.py."""
    f_z = 2.0 if z_zsun < 0.01 else z_zsun ** -0.14
    return 4.8e5 * n_b ** (-1 / 7) * f_z ** 1.5   # Msun km/s per SN


def main():
    s = dict(np.load(os.path.join(CACHE, "series_SNeRHD_f.npz")))
    t, A = s["t"], s["All"]
    Mdot, pdot, Edot, v_out = A[:, 0], A[:, 1], A[:, 2], A[:, 3]

    snr = dict(np.load(os.path.join(CACHE, "snrate_SNeRHD_f.npz")))
    ndot = np.interp(t, snr["t"], snr["ndot"])     # SNe/Myr, onto the series' time grid

    mb = dict(np.load(os.path.join(CACHE, "mbar_SNeRHD_f.npz")))
    mgas = np.interp(t, mb["t"], mb["mgas"])       # Msun
    v_cm3 = (DOMAIN_WIDTH_KPC * KPC_CM) ** 3
    n_b = mgas * MSUN_G * X_H / (MH_G * v_cm3)     # cm^-3

    Mdot_sne = M_EJ_PER_SN * ndot                  # Msun/Myr
    pdot_sne = p_t(n_b, Z_ZSUN) * ndot             # Msun km/s/Myr
    Edot_sne = E_PER_SN * ndot                     # erg/Myr

    t_det = 6.3

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 20})
    fig, axs = plt.subplots(1, 4, figsize=(19.56, 5.825))

    titles = [r"$\langle v_{\rm out}\rangle$", r"$\dot M_{\rm out}$", r"$\dot p_{\rm out}$", r"$\dot E_{\rm out}$"]
    ylabels = [r"km s$^{-1}$", r"$M_\odot$ Myr$^{-1}$", r"$M_\odot$ km s$^{-1}$ Myr$^{-1}$", r"erg Myr$^{-1}$"]

    axs[0].plot(t, v_out, "k")
    axs[0].axhline(V_ESC, color="gray"); axs[0].text(0.3, V_ESC + 40, r"$v_{\rm esc}$", color="gray")
    axs[0].axhline(0, color="gray", ls="--", lw=1, alpha=0.6, zorder=0)

    axs[1].plot(t, Mdot, "k"); axs[1].plot(t, Mdot_sne, color="gray")
    axs[1].text(11, Mdot_sne[np.searchsorted(t, 11)] * 1.15, r"$\dot M_{\rm SNe}$", color="gray")

    axs[2].plot(t, pdot, "k"); axs[2].plot(t, pdot_sne, color="gray")
    axs[2].text(11, pdot_sne[np.searchsorted(t, 11)] * 1.15, r"$\dot p_{\rm SNe}$", color="gray")

    axs[3].plot(t, Edot, "k"); axs[3].plot(t, Edot_sne, color="gray")
    axs[3].text(11, Edot_sne[np.searchsorted(t, 11)] * 1.15, r"$\dot E_{\rm SNe}$", color="gray")

    for ax, ttl, yl in zip(axs, titles, ylabels):
        ax.set_title(ttl); ax.set_ylabel(yl, labelpad=2)
        ax.axvline(t_det, color="gray", lw=1)
        ax.set_xlim(0, 20)
    for ax in axs[1:]:
        ax.set_yscale("log")
    axs[1].set_ylim(1e4, 1e9); axs[2].set_ylim(1e6, 1e14); axs[3].set_ylim(1e52, 1e59)

    fig.supxlabel("time [Myr]")
    fig.tight_layout()
    fig.savefig(OUTFILE, dpi=200)
    print("wrote", OUTFILE)


if __name__ == "__main__":
    main()

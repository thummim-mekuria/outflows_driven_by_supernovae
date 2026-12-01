"""Specific radiation-pressure momentum injection rate, <pdot/M_*>_rad, for the fiducial (SNeRHD,f) run.

pdot_rad(t) = L_UV(t) / c, where L_UV = L_EUV + L_LW + L_PE is summed directly over all sink particles'
raw 'lumeuv'/'lumlw'/'lumpe' fields (erg/s) in each snapshot's particle file -- the same three bands whose
age-zero values (500 + 110 + 280 = 890 Lsun/Msun) sum to the fixed L_UV/M_* = 900 Lsun/Msun constant used
elsewhere in the paper (main_figfix.tex, eq:Gamma / eq2:Guv), confirming "L_UV" there means this same sum.

Mass ('mass' field, g) is also summed per snapshot to give M_*(t); this matches data/cache/mstar_SNeRHD_f.npz
to <0.1% at t=10 Myr, confirming this directory is the fiducial run behind that cache.

Reads raw sink-particle snapshots directly (not a cached pipeline -- no such cache/code for this quantity
was found anywhere in code/ or data/cache; see make_fig8_stacked.py's docstring, which notes fig8.png's own
underlying code/data "are not on this computer").

Usage:  python3 calc_pdot_rad.py
Writes  ../../data/cache/pdot_rad_SNeRHD_f.npz  (t [Myr], L_UV [erg/s], mstar [Msun], pdot_rad [Msun km/s/Myr])
"""
import os
import glob
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
PART_DIR = os.path.expanduser("~/Documents/research/data/sims/SNeRHD/particle_files")
OUT = os.path.join(HERE, "..", "..", "data", "cache", "pdot_rad_SNeRHD_f.npz")

MSUN = 1.98892e33          # g
C_CGS = 2.99792458e10       # cm/s
MYR = 3.15576e13             # s
KM = 1e5                     # cm

files = sorted(glob.glob(os.path.join(PART_DIR, "RHDTurb_hdf5_part_*")))
assert len(files) == 201, f"expected 201 snapshots, found {len(files)}"

t = np.full(len(files), np.nan)
L_UV = np.zeros(len(files))
mstar = np.zeros(len(files))

for i, fn in enumerate(files):
    with h5py.File(fn, "r") as f:
        t[i] = dict((k.decode().strip(), v) for k, v in f["real scalars"][:])["time"] / MYR
        if "tracer particles" not in f:
            continue
        names = [n[0].decode().strip() for n in f["particle names"][:]]
        idx = {n: j for j, n in enumerate(names)}
        tp = f["tracer particles"][:]
        L_UV[i] = (tp[:, idx["lumeuv"]] + tp[:, idx["lumlw"]] + tp[:, idx["lumpe"]]).sum()
        mstar[i] = tp[:, idx["mass"]].sum()

mstar /= MSUN                                    # g -> Msun
pdot_rad = (L_UV / C_CGS) / (MSUN * KM / MYR)     # erg/s / (cm/s) = dyne = g cm/s^2 -> Msun km/s/Myr

os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.savez(OUT, t=t, L_UV=L_UV, mstar=mstar, pdot_rad=pdot_rad)
print("wrote", OUT)
print(f"at t={t[100]:.2f} Myr: L_UV={L_UV[100]:.3e} erg/s, M*={mstar[100]:.3e} Msun, "
      f"pdot_rad={pdot_rad[100]:.3e} Msun km/s/Myr, specific={pdot_rad[100]/mstar[100]:.3e} km/s/Myr")

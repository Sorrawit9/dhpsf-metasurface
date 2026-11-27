"""Explanatory figures for the DH-PSF metasurface repository.

usage (from the repository root): python figures/dhpsf_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
from matplotlib import cm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIM, OUT = ROOT / "sim", ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CHIP = SIM / "full_chip_n22_dx125_20261024"
INK, ACC, BLUE = "#14213D", "#D9782F", "#2B5C94"
plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold",
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

lay = np.load(CHIP / "pillar_layout.npz")
axis = lay["axis_um"]
lib_id, rot = lay["library_id"], lay["rotation_rad"]
W, L = lay["width_nm"], lay["length_nm"]
pitch = float(lay["pitch_nm"]) / 1000
lib = json.loads((CHIP / "library.json").read_text())["entries"]
man = json.loads((CHIP / "layout_manifest.json").read_text())
counts = np.array(man["shape_counts"])
shape_cmap = plt.get_cmap("tab20", 12)


def idx(x_um):
    return int(np.argmin(abs(axis - x_um)))


def draw_pillars(ax, x0, y0, half):
    i0, i1 = idx(x0 - half), idx(x0 + half)
    j0, j1 = idx(y0 - half), idx(y0 + half)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            k, t = int(lib_id[j, i]), float(rot[j, i])
            u = np.array([-1, 1, 1, -1]) * W[k] / 2000
            v = np.array([-1, -1, 1, 1]) * L[k] / 2000
            x = axis[i] + u * np.cos(t) - v * np.sin(t)
            y = axis[j] + u * np.sin(t) + v * np.cos(t)
            ax.add_patch(Polygon(np.c_[x, y], closed=True, facecolor=shape_cmap(k), edgecolor=INK, lw=0.4))
    ax.set_xlim(x0 - half, x0 + half)
    ax.set_ylim(y0 - half, y0 + half)
    ax.set_aspect("equal")
    ax.set_facecolor("#E9ECF2")


# ---------------------------------------------------------------- how it works
tgt = np.load(SIM / "ideal_dhpsf" / "LCP_target_phase.npz")
ph = np.where(tgt["aperture"], tgt["phase_rad"], np.nan)
ext = np.array([tgt["x_m"][0], tgt["x_m"][-1], tgt["y_m"][0], tgt["y_m"][-1]]) * 1e6
cam0, cam1 = np.load(CHIP / "camera_tilt_0.npz"), np.load(CHIP / "camera_tilt_1.npz")
cax = cam0["camera_axis_um"]


def crop(img, c=0.0, half=55):
    a, b = np.searchsorted(cax, c - half), np.searchsorted(cax, c + half)
    return img[a:b, a:b], [cax[a], cax[b - 1], cax[a], cax[b - 1]]

fig, axs = plt.subplots(1, 4, figsize=(22, 5.6), dpi=150, facecolor="white", gridspec_kw={"wspace": 0.38})
a = axs[0]
im = a.imshow(ph, extent=ext, origin="lower", cmap="twilight")
a.set_title("1. Target phase of one window\n(double-helix PSF, LCP channel)")
a.set_xlabel("x (µm)"); a.set_ylabel("y (µm)")
fig.colorbar(im, ax=a, fraction=0.046, pad=0.03).set_label("phase (rad)", labelpad=2)
a = axs[1]
draw_pillars(a, 0.0, 0.0, 1.6)
a.set_title("2. Pillars that write the phase\n(SiNₓ, 1 µm tall, pitch 350 nm)")
a.set_xlabel("x (µm)")
a.text(0.02, 0.02, "colour = shape (12 sizes)\nangle = rotation (geometric phase)", transform=a.transAxes,
       fontsize=10, color=INK, va="bottom", bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
for a, cam, title in ((axs[2], cam0, "3. Camera: spot pairs, flat wavefront"),
                      (axs[3], cam1, "4. Tilted wavefront (1°): pairs move")):
    img, e = crop(cam["LP"])
    a.imshow(img / np.nanmax(img), extent=e, origin="lower", cmap="magma", vmax=1)
    a.set_title(title)
    a.set_xlabel("x (µm)")
axs[3].text(0.03, 0.97, f"shift ≈ 470 µm × tan 1° = {470*np.tan(np.deg2rad(1)):.1f} µm", transform=axs[3].transAxes, color="white", fontsize=11, va="top")
fig.suptitle("How the DH-PSF wavefront sensor works: each 80 µm window makes a rotating spot pair; "
             "pair position and rotation encode the local wavefront", fontsize=15, color=INK, y=1.03)
fig.savefig(OUT / "dhpsf_how_it_works.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- zoom levels
fig, axs = plt.subplots(1, 3, figsize=(18, 6), dpi=150, facecolor="white")
step = 8
sub = np.rad2deg(rot[::step, ::step])
axs[0].imshow(sub, extent=[axis[0], axis[-1], axis[0], axis[-1]], origin="lower", cmap="twilight", interpolation="nearest")
axs[0].add_patch(Rectangle((-40, -40), 80, 80, fill=False, edgecolor=ACC, lw=2.5))
axs[0].set_title(f"Whole chip: {axis[-1] - axis[0]:.0f} µm square, {man['nanopillar_sites']:,} pillars\n(pillar rotation; repeating 80 µm windows)")
axs[0].set_xlabel("x (µm)"); axs[0].set_ylabel("y (µm)")
i0, i1 = idx(-40), idx(40)
win = np.rad2deg(rot[i0:i1, i0:i1])
im = axs[1].imshow(win, extent=[axis[i0], axis[i1], axis[i0], axis[i1]], origin="lower", cmap="twilight",
                   interpolation="nearest")
axs[1].add_patch(Rectangle((-2, -2), 4, 4, fill=False, edgecolor=ACC, lw=2.5))
axs[1].set_title("80 µm region (orange box at left)"+"\n"+"rotation = LCP + RCP phases combined")
axs[1].set_xlabel("x (µm)")
fig.colorbar(im, ax=axs[1], fraction=0.046)
draw_pillars(axs[2], 0.0, 0.0, 2.0)
axs[2].set_title("4 µm close-up: individual pillars")
axs[2].set_xlabel("x (µm)")
fig.suptitle("Zooming into the reconstructed n = 2.2 chip: whole chip → 80 µm region → individual pillars (right: colour = shape)",
             fontsize=15, color=INK, y=1.03)
fig.savefig(OUT / "dhpsf_chip_zoom.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- library
order = np.arange(12)
cross = np.array([e["cross_power_mean"] for e in lib]) * 100
phase = np.array([e["phase_mod_pi_deg"] for e in lib])
labels = [f"{w:g}×{l:g}" for w, l in zip(W, L)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 5.6), dpi=150, facecolor="white",
                             gridspec_kw={"width_ratios": [1.5, 1]})
bars = a1.bar(order, cross, color=[shape_cmap(k) for k in order], edgecolor=INK)
for k in order:
    a1.text(k, cross[k] + 1, f"{cross[k]:.0f}", ha="center", fontsize=10, color=INK)
a1.set_xticks(order, labels, rotation=40, ha="right")
a1.set_ylabel("circular cross-polarization power (%)")
a1.set_ylim(0, 105)
a1.set_title("12-shape library (n = 2.2, FDTDX 12.5 nm): conversion per shape")
a1.set_xlabel("pillar width × length (nm)")
used = counts > 0
ks = order[used]
a2.barh(np.arange(len(ks)), counts[ks] / 1e6, color=[shape_cmap(k) for k in ks], edgecolor=INK)
a2.set_yticks(np.arange(len(ks)), [labels[k] for k in ks])
a2.invert_yaxis()
a2.set_xlabel("pillars on the chip (millions)")
a2.set_title("How often each shape is used\n(75×200 is in the library but unused)")
fig.tight_layout()
fig.savefig(OUT / "dhpsf_library.png", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved figures to", OUT)

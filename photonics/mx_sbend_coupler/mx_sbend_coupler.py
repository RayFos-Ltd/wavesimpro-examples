# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     notebook_metadata_filter: -kernelspec,-jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # Maxwell 3D directional coupler with S-bends
# Two 500 x 220 nm silicon strips in SiO2 at 1.55 μm, 4.7 μm apart (centre to centre) at
# both ends, come together through S-bends, run side by side at a 200 nm gap for 17.5 μm and
# separate through mirrored S-bends. Each S-bend moves its strip 2.0 μm sideways over 14 μm.
# These are the strip, gap and port spacing of the open SiEPIC EBeam platform's standard
# coupler, here with S-bends whose curvature rises from zero and returns to zero at both ends,
# so the guided mode enters and leaves each bend without a jump.
# Light enters the lower strip; the run reads how it divides between the two outputs.
#
# Why a full-wave solve: the light crosses the gap by evanescent coupling, an overlap of the
# two modes' exponential tails, which already starts in the bends as the strips approach.
# The full-vector solve of the whole device holds the bends and the coupling together, with
# no model of either.
#
# The simulation axes are
#   * x = propagation along the strips,
#   * y = lateral (across the two strips),
#   * z = vertical (the 220 nm core thickness).
#
# The grid is 80 nm along x, 10 nm across the strips (y) and 20 nm through the core (z). The
# gap sets the coupling, so the walls of the gap and of both strips along the coupled straight
# and at their ends sit on voxel faces in y (20 voxels in the gap, 50 across a strip, 11
# through the core); along the propagation axis the field varies slowly. The strips come from
# a GDS layout drawn with sub-pixel averaging, so the curved walls of the bends take the mean
# permittivity of each voxel they cut. Those walls cross the grid rows at a shallow angle, and
# the fine pitch across the strips keeps that staircase from scattering light backward.
#
# The mode source and the mode ports are solved by the engine's finite-difference mode solver
# on the cross-section of the simulation grid when the run starts. The source drives the
# lower strip's fundamental quasi-TE mode (dominant E along y) towards +x. The ports read the
# forward and backward power in the lower strip before the first bend (the input reference),
# in the pair's two supermodes at the coupler centre, and in each strip after the last bend
# (through and cross).
#
# Size: 122.1 Mvoxel inside the absorbing boundaries, 13.28 GB of memory (service estimate).


# %%
from pathlib import Path

import numpy as np

from wavesimpro import Gds, Medium, ModePort, Setup, create_mode_source, create_monitor, submit
from wsutils import output_dir

NAME = "mx_sbend_coupler"   # run name on the service and output folder
OUTPUT_DIR = output_dir(NAME)   # <repo root>/output/<NAME>
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()

# %% [markdown]
# ### Parameters

# %%
wavelength = 1.55  # μm
pixel_size = [0.08, 0.01, 0.02]   # (dx, dy, dz) in μm
dx, dy, dz = pixel_size

silicon = Medium("Si", 3.476)
oxide = Medium("SiO2", 1.444)

width, thickness = 0.50, 0.22   # strip cross-section (μm)
gap = 0.20                      # edge to edge along the coupled straight (μm)
coupled_length = 17.5           # straight length at the gap (μm)
far_separation = 4.7            # centre to centre at both ends (μm)
bend_length = 14.0              # each S-bend along x (μm); y(s) = offset (s/L - sin(2πs/L) / 2π), L = bend_length

oxide_y = 2.0                         # beyond the outer silicon walls, each side (μm)
oxide_below, oxide_above = 2.0, 1.2   # under and over the core (μm)

# Absorbing boundary per axis, in vacuum wavelengths: the guided light leaves through x, while
# y and z see only evanescent tails and the little light the bends shed.
boundary_widths = [4 * wavelength, 0.5 * wavelength, 0.5 * wavelength]
absorber = dict(boundary_profile="cubic", boundary_strength=0.5, alpha=0.75)

# Positions along x, in μm from the domain's left edge.
drive_length = 3.0
x_drive_end = 1.0 + drive_length       # 1 μm of guide before the driven length
offset = (far_separation - width - gap) / 2   # lateral move of each strip
x_bend_in = x_drive_end + 5.0
x_centre = x_bend_in + bend_length + coupled_length / 2
x_bend_out = x_bend_in + 2 * bend_length + coupled_length   # where the last S-bend ends

eps = 1e-9   # keeps exact multiples of dx from rounding the wrong way
i_drive = int(round(x_drive_end / dx))
i_in = int(np.floor((x_drive_end + 3.8) / dx + eps))   # input reference, before the first bend
i_mid = int(round(x_centre / dx))
i_out = int(np.ceil((x_bend_out + 5.0) / dx - eps))    # through and cross ports
nx = int(np.ceil((i_out * dx + 2.5) / dx - eps))
ny = int(round((far_separation + width + 2 * oxide_y) / dy))
nz = int(round((oxide_below + thickness + oxide_above) / dz))
size_x, size_y, size_z = nx * dx, ny * dy, nz * dz
print(f"S-bends: {bend_length:.1f} um long, {offset:.2f} um sideways each")
print(f"Interior grid: {nx} x {ny} x {nz} = {nx * ny * nz / 1e6:.1f} Mvoxel  (pitch {pixel_size} um)")

# %% [markdown]
# ### Geometry: the two strips from the GDS layout

# %%
# mx_sbend_coupler.gds holds the two strips as two polygons on layer 1, in μm, centred on the
# origin: lower strip at y < 0, upper at y > 0. They run on through the x absorbers, so the
# guided light leaves the domain without meeting an end facet.
# The domain is centred on the origin; a layer is placed by the height of its bottom face.
core_bottom = -size_z / 2 + oxide_below
z_core = core_bottom + thickness / 2
strips = Gds(n=silicon, name="strips", path=HERE / f"{NAME}.gds", center=(0.0, 0.0, 0.0),
             layers={1: (silicon, thickness, core_bottom)}, subpixel=True)

# %% [markdown]
# ### Source, ports and monitor

# %%
# A window (y0, y1, z0, z1), end exclusive, keeps a mode solve to one strip: the lower or
# the upper half of the cross-section.
lower = (0, ny // 2, 0, nz)
upper = (ny // 2, ny, 0, nz)
source = create_mode_source(name="TE0_in", axis="x", plane_index=i_drive, direction=+1, polarization="TE",
                            order=0, drive_length_um=drive_length, window=lower, engine_solver="fd")

# Each port reads its modes' forward and backward power, in units of the launched mode's power.
# At the coupler centre the cut spans both strips: TE0 and TE1 are the pair's symmetric and
# antisymmetric supermodes.
ports = [ModePort("in_ref", axis="x", plane_index=i_in, modes=["TE0"], window=lower, engine_solver="fd"),
         ModePort("pair_mid", axis="x", plane_index=i_mid, modes=["TE0", "TE1"], engine_solver="fd"),
         ModePort("through", axis="x", plane_index=i_out, modes=["TE0"], window=lower, engine_solver="fd"),
         ModePort("cross", axis="x", plane_index=i_out, modes=["TE0"], window=upper, engine_solver="fd")]

# x-y plane three voxels thick, centred on the core mid-height (a voxel centre).
monitor = create_monitor(name="midplane", center_x=0.0, center_y=0.0, center_z=z_core,
                         size_x=size_x, size_y=size_y, size_z=3 * dz)

setup = Setup(wavelength, pixel_size, (nx, ny, nz), boundary_widths=boundary_widths, background=oxide,
              name=NAME, **absorber)
setup.add(strips, source, *ports, monitor)
for p in ports:
    print(f"  port {p['Name']}: x = {p['ModePort']['PlaneIndex'] * dx:.2f} um")

# %% [markdown]
# ### Run: submit the setup, read the ports and the monitor

# %%
run = submit(setup, sampling_warnings=False).wait()   # x is coarse on purpose
print(f"Iterations {run.iterations}; Residual {run.residual_norm}")

modes = {(p["Name"], m["Label"]): m for p in run.port_results()["Ports"] for m in p["Modes"]}
n_strip = modes["in_ref", "TE0"]["Neff"]
n_sym, n_anti = modes["pair_mid", "TE0"]["Neff"], modes["pair_mid", "TE1"]["Neff"]
L_c = wavelength / (2 * (n_sym - n_anti))
print(f"Effective indices: single strip {n_strip:.5f}; supermodes {n_sym:.5f} / {n_anti:.5f}")
print(f"  coupling length the supermodes predict: L_c = {L_c:.2f} um")

p_in = modes["in_ref", "TE0"]["ForwardPower"]
through = modes["through", "TE0"]["ForwardPower"] / p_in
cross = modes["cross", "TE0"]["ForwardPower"] / p_in
back = modes["in_ref", "TE0"]["BackwardPower"] / p_in
print(f"Forward power, relative to the input reference: through {through:.2%}, cross {cross:.2%}, "
      f"sum {through + cross:.2%}, loss {1 - through - cross:.2%}")
print(f"Backward power at the input: {back:.2e}")

u = run.get_monitors()[0]
e_abs = np.sqrt((np.abs(u[:, :, :, u.shape[3] // 2]) ** 2).sum(0))   # |E| on the core mid-height

# %% [markdown]
# ### The field and the exchange along the coupler

# %%
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

x = (np.arange(e_abs.shape[0]) + 0.5) * dx
intensity = e_abs ** 2
share_upper = intensity[:, ny // 2:].sum(1) / intensity.sum(1)
share_upper[x < x_drive_end] = np.nan   # no launched field yet

fig = plt.figure(figsize=(12, 5), layout="constrained")
gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.015], height_ratios=[2.2, 1])
ax1, cax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
im = ax1.imshow(e_abs.T / e_abs.max(), origin="lower", extent=[0, size_x, -size_y / 2, size_y / 2],
                cmap="inferno", norm=LogNorm(1e-3, 1), aspect="auto", interpolation="bilinear")
for i, label in ((i_in, "in_ref"), (i_mid, "pair_mid"), (i_out, "through / cross")):
    ax1.axvline(i * dx, color="cyan", lw=0.8, alpha=0.7)
    ax1.text(i * dx - 0.3, size_y / 2 - 0.3, label, color="cyan", fontsize=9, ha="right", va="top")
ax1.set_ylabel("y (μm), lateral")
ax1.tick_params(labelbottom=False)
ax1.set_title(f"S-bend directional coupler, mid-core plane: through {through:.2%}, cross {cross:.2%}, "
              f"loss {1 - through - cross:.2%}")
fig.colorbar(im, cax=cax, label="|E| / max")

ax2.plot(x, share_upper, color="tab:cyan", label="monitor: share of |E|² at y > 0")
ax2.plot(i_out * dx, cross / (through + cross), "o", color="tab:orange",
         label="ports: cross / (through + cross)")
ax2.set_xlabel("x (μm), propagation")
ax2.set_ylabel("upper-strip share")
ax2.set_xlim(0, size_x)
ax2.set_ylim(0, 1)
ax2.legend(loc="upper left", fontsize=8)
ax2.grid(alpha=0.3)

plt.savefig(f"{OUTPUT_DIR}/{NAME}.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close("all")

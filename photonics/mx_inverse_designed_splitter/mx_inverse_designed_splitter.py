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
# # Maxwell 3D inverse-designed 1x2 splitter that tolerates fabrication errors
#
# ![Light splitting in the simulated device, as drawn and with its edges shifted](img/overview.png)
#
# This 2.6 μm silicon square splits the light of one waveguide into two. Nobody drew its shape:
# an optimiser found it, using full 3D WaveSimPro simulations. The three panels show the same
# device as drawn, and as it would come out of a fabrication run that removes or leaves
# 12.5 nm of silicon at every edge.
#
# The example shows six such designs, explains how they were made and what an edge error does to
# them, and then simulates one of them, the median performer, in the three states above.
#
# * **Device:** 220 nm silicon in SiO2, 1.55 μm, fundamental quasi-TE mode, 450 nm guides.
# * **Runs:** three solves of 174 Mvoxel including boundaries, 9.1 GB of memory each
#   (service estimate). Everything before the simulation section is stored data and runs locally.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import binary_dilation, binary_erosion

from wavesimpro import (Box, Medium, ModePort, Setup, VoxelArray, create_mode_source,
                        create_monitor, submit)
from wsutils import output_dir

NAME = "mx_inverse_designed_splitter"   # run name on the service and output folder
OUTPUT_DIR = output_dir(NAME)   # <repo root>/output/<NAME>
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()

# %% [markdown]
# ### Six designs for the same task

# %%
data = np.load(HERE / "designs.npz")
patterns = np.unpackbits(data["patterns"], axis=-1).astype(bool)  # (design, x, y), True = silicon
edge_shift = data["edge_shift_nm"]           # nm; positive = silicon grows
weaker_arm = data["transmission"].min(-1)    # (design, edge shift), of the stored simulations
labels = [f"{kind}, run {run}" for kind in ("Conventional", "Fabrication-aware") for run in (1, 2, 3)]

pixel = 0.0125      # design pixel (μm)
region = 2.6        # side of the design region (μm)
w_guide = 0.45      # waveguide width (μm)
y_arm = 0.75        # output guide centres, either side of the axis (μm)

ORANGE, BLUE, INK, MUTED = "#f47230", "#257de0", "#0b0b0b", "#52514e"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "font.size": 10})


def with_guides(pattern, margin):
    """The design region with ``margin`` pixels around it, holding the ends of the waveguides."""
    y = (np.arange(pattern.shape[1]) + 0.5) * pixel - region / 2
    plane = np.pad(pattern, margin)
    plane[:margin, margin:-margin] = np.abs(y) < w_guide / 2
    plane[-margin:, margin:-margin] = np.abs(np.abs(y) - y_arm) < w_guide / 2
    return plane


def draw(ax, plane, color, margin):
    """Silicon in ``color``; the dashed square is the design region."""
    half = region / 2 + margin * pixel
    ax.imshow(plane.T, origin="lower", extent=[-half, half, -half, half], vmin=0, vmax=1,
              cmap=LinearSegmentedColormap.from_list("si", ["#f1f0ec", color]), interpolation="nearest")
    ax.plot(np.array([-1, 1, 1, -1, -1]) * region / 2, np.array([-1, -1, 1, 1, -1]) * region / 2,
            ls="--", lw=0.8, color=MUTED)
    ax.set_axis_off()


drawn = int(np.flatnonzero(edge_shift == 0)[0])
fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.0), layout="constrained")
for i, ax in enumerate(axes.flat):
    draw(ax, with_guides(patterns[i], 32), ORANGE if i < 3 else BLUE, 32)
    ax.set_ylim(-1.5, 1.4)
    ax.set_title(f"{labels[i]}\ntransmission to the weaker arm {weaker_arm[i, drawn]:.3f}")
axes[0, 0].plot([-1.6, -1.1], [-1.42, -1.42], color=INK, lw=3)
axes[0, 0].text(-1.05, -1.42, "500 nm", va="center")
fig.savefig(f"{OUTPUT_DIR}/designs.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# Light enters from the left and leaves through the two guides on the right. An ideal splitter
# sends 0.5 of the power into each arm, so the figure of merit is the power that reaches the
# *weaker* arm: it rewards both low loss and an even split. As drawn, the two kinds of design
# perform alike.
#
# The runs of one kind differ only in the random pattern they started from. They end in
# different shapes with similar performance, which is typical of inverse design: there are many
# good answers, and no reason to expect the best one.

# %% [markdown]
# ### From noise to a device

# %%
snapshots = data["snapshots"] / 255   # silicon density between 0 and 1, fabrication-aware run 3
iteration = data["history_iteration"]
history = data["history_transmission"]

fig = plt.figure(figsize=(12, 6), layout="constrained")
grid = fig.add_gridspec(2, len(snapshots), height_ratios=[1, 1.25])
for i, (rho, k) in enumerate(zip(snapshots, data["snapshot_iteration"])):
    ax = fig.add_subplot(grid[0, i])
    draw(ax, rho, BLUE, 0)
    ax.set_title("final design" if i == len(snapshots) - 1 else f"iteration {k}")
ax = fig.add_subplot(grid[1, :])
ax.plot(iteration, history, color=BLUE, lw=2)
ax.axvline(100, color=MUTED, lw=1, ls="--")
ax.axhline(0.5, color=MUTED, lw=1)
ax.text(iteration[-1], 0.505, "ideal", ha="right", va="bottom", color=MUTED)
ax.text(98, 0.04, "free shape, sharpened step by step", ha="right", color=MUTED)
ax.text(118, 0.04, "minimum feature size imposed", ha="left", color=MUTED)
ax.set(xlabel="design evaluation", ylabel="transmission to the weaker arm", ylim=(0, 0.56),
       xlim=(0, iteration[-1]), title="Mean over the three edge states, fabrication-aware run 3")
ax.grid(axis="y", color="#e1e0d9", lw=0.8)
ax.set_axisbelow(True)
fig.savefig(f"{OUTPUT_DIR}/evolution.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# Each of the 208 x 208 pixels of 12.5 nm is a design variable. Testing them one by one would
# take tens of thousands of simulations per step. The **adjoint method** needs two: one with the
# light sent forwards, and one with a source placed at the outputs and sent backwards. The
# product of the two fields gives the sensitivity of the transmission to every pixel at once.
#
# The adjoint simulation is the same solver call with a different source. Because the solver works
# in the frequency domain, it returns directly the steady-state fields that the gradient needs, so
# the gradient is computed outside the solver, which needs no modification. Time-domain solvers can
# follow the same principle, but must extract these fields from a pulsed simulation; in return, they
# can cover several wavelengths in one run.
#
# The pattern starts as smoothed noise. It is gradually forced to be either silicon or oxide,
# since nothing in between can be made. From evaluation 100 a minimum feature and gap of
# 112.5 nm is imposed as a constraint on the optimiser, so that no detail is too small to
# fabricate. The transmission drops at that point and most of it is won back; the single dips
# are steps that the optimiser had to correct. The rule costs about 0.06 here, and
# in exchange the pattern needs no repair afterwards.

# %% [markdown]
# ### What a fabrication error does

# %%
def shift_edges(pattern, steps):
    """The pattern with every silicon edge moved outwards by ``steps`` pixels (inwards if negative)."""
    margin = 8
    plane = with_guides(pattern, margin)
    if steps:
        grow = binary_dilation if steps > 0 else binary_erosion
        plane = grow(plane, np.ones((3, 3)), iterations=abs(steps))
    return plane[margin:-margin, margin:-margin]


# The figure each design was optimised for: as drawn for the conventional ones, the mean of the
# three edge states for the fabrication-aware ones. The median is taken among the latter.
near = np.abs(edge_shift) <= 12.5
optimised_for = weaker_arm[3:][:, near].mean(1)
median = 3 + int(np.argsort(optimised_for)[1])
print(f"Median design: {labels[median]} (mean of the three edge states "
      f"{optimised_for[median - 3]:.3f}; all three: {np.round(np.sort(optimised_for), 3)})")

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", width_ratios=[1, 1.35])
centre = (np.arange(patterns.shape[1]) + 0.5) * pixel - region / 2
draw(left, patterns[median], "#b9b8b2", 0)
for steps, color, name in ((-1, "#6a4ce2", "-12.5 nm (over-etched)"), (0, INK, "as drawn"),
                           (1, "#00a888", "+12.5 nm (under-etched)")):
    left.contour(centre, centre, shift_edges(patterns[median], steps).T.astype(float), [0.5],
                 colors=color, linewidths=1.6)
    left.plot([], [], color=color, lw=2, label=name)
left.set(xlim=(-0.35, 0.95), ylim=(-0.1, 1.2))
left.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=3, frameon=False, fontsize=9)
left.set_title(f"Edge states of {labels[median][0].lower() + labels[median][1:]} (detail, 1.3 μm wide)")

for kind, color, rows in (("Conventional", ORANGE, slice(0, 3)), ("Fabrication-aware", BLUE, slice(3, 6))):
    right.plot(edge_shift, weaker_arm[rows].T, color=color, lw=1, alpha=0.4)
    right.plot(edge_shift, weaker_arm[rows].mean(0), color=color, lw=2.5, marker="o", ms=7,
               label=f"{kind}, mean of three runs")
right.axvspan(-12.5, 12.5, color="#e1e0d9", alpha=0.5, lw=0)
right.text(0, 0.505, "designed for", ha="center", color=MUTED)
right.set(xlabel="edge shift (nm)", ylabel="transmission to the weaker arm", ylim=(0, 0.54),
          xticks=edge_shift, title="Transmission against the edge shift (thin lines: single designs)")
right.legend(loc="lower right", frameon=False)
right.grid(axis="y", color="#e1e0d9", lw=0.8)
right.set_axisbelow(True)
fig.savefig(f"{OUTPUT_DIR}/edge_error.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# Etching a little too much or too little moves every edge inwards or outwards. Here the shift is
# 12.5 nm, one pixel, which changes each line width by 25 nm. This is a realistic but large error
# for deep-ultraviolet lithography.
#
# * The **conventional** designs were optimised as drawn. They cost two simulations per
#   evaluation, and lose about 18 % of their transmission when the edges move.
# * The **fabrication-aware** designs were optimised for the mean of the three edge states. They
#   cost six simulations per evaluation, and lose about 3 %.
#
# On average the fabrication-aware designs win back 67.5 % of what the conventional ones lose at
# ±12.5 nm. This recovery is (A1 − B1) / (B0 − B1), where each term is a transmission to the weaker
# arm averaged over the three runs of one kind:
#
# * B0 = 0.4573, conventional designs as drawn;
# * B1 = 0.3759, conventional designs with the edges shifted, mean of −12.5 and +12.5 nm;
# * A1 = 0.4308, fabrication-aware designs with the same shifts.
#
# Both differences are measured from the conventional designs, so the small difference between the
# two kinds as drawn does not enter. The averages are taken first, and the ratio once, from the
# unrounded values.
#
# Beyond the range they were designed for, the advantage shrinks, and at ±37.5 nm it is
# gone. These are three runs per method, in simulation only, at a single wavelength.

# %% [markdown]
# ### Simulate the median design: geometry and grid

# %%
# Change ``design`` to any index from 0 to 5 to simulate another of the six.
design = median

wavelength = 1.55                      # μm
n_si, n_clad = 3.476, 1.444            # silicon, SiO2
t_core = 0.22                          # silicon thickness (μm)
pixel_size = [pixel, pixel, 0.022]     # voxel = design pixel in the plane, 10 voxels through the core
dx, dy, dz = pixel_size
grid_shape = (720, 360, 120)           # 9.0 x 4.5 x 2.64 μm inside the boundaries
size_x, size_y, size_z = (n * d for n, d in zip(grid_shape, pixel_size))

# The absorbing layer is thick along x, where the guided light leaves.
boundary_widths = [4.675, 1.55, 0.77]  # μm per side
silicon = Medium("Si", n_si)


def plane_index(x):
    """Index of the voxel layer that starts at ``x`` (μm from the centre of the domain)."""
    return int(round((x + size_x / 2) / dx))


def build(pattern, steps):
    """The splitter with all its edges, guides included, shifted by ``steps`` pixels."""
    width = w_guide + 2 * steps * pixel
    reach = size_x / 2 + boundary_widths[0] + 0.5   # the guides run on through the absorber

    def guide(name, x0, x1, y):
        return Box(n=silicon, name=name, center=((x0 + x1) / 2, y, 0.0),
                   size=(x1 - x0, width, t_core), subpixel=False)

    eps = np.where(shift_edges(pattern, steps), n_si**2, n_clad**2).astype(np.float32)
    eps = np.repeat(eps[:, :, None], int(round(t_core / dz)), axis=2)
    setup = Setup(wavelength, pixel_size, grid_shape, boundary_widths=boundary_widths,
                  boundary_profile="cubic", background=Medium("SiO2", n_clad),
                  name=f"{NAME}_{steps * pixel * 1000:+.1f}nm", folder=NAME)
    setup.add(
        guide("input", -reach, -region / 2, 0.0),
        guide("arm_1", region / 2, reach, y_arm),
        guide("arm_2", region / 2, reach, -y_arm),
        VoxelArray(name="design", array=eps, data_type="Permittivity", center=(0.0, 0.0, 0.0),
                   subpixel=False),
        # The engine solves the input guide's fundamental mode and launches it towards +x.
        create_mode_source(name="TE0", axis="x", plane_index=plane_index(-2.3), direction=+1,
                           polarization="TE", order=0, drive_length_um=2.0),
        # The two lowest modes of the output pair: symmetric (TE0) and antisymmetric (TE1).
        ModePort("outputs", axis="x", plane_index=plane_index(3.2), modes=["TE0", "TE1"]),
        # Field on one layer of voxels at mid height of the core.
        create_monitor(name="midplane", center_x=0.0, center_y=0.0, center_z=dz / 2,
                       size_x=size_x, size_y=size_y, size_z=dz))
    return setup

# %% [markdown]
# The pattern goes in as a voxel array, and the guides as boxes. Every wall lies on a voxel face,
# so the grid holds the design exactly, with no averaging at the edges.

# %% [markdown]
# ### Run the three edge states

# %%
# ``submit`` returns as soon as a run is queued, so the three can be solved at the same time.
states = (-1, 0, 1)
runs = [submit(build(patterns[design], steps)) for steps in states]


def arm_transmission(run):
    """Power in each output guide, (weaker, stronger), as a fraction of the launched power."""
    modes = {m["Label"]: m["ForwardRe"] + 1j * m["ForwardIm"]
             for m in run.port_results()["Ports"][0]["Modes"]}
    # The light in one guide is the sum of the pair's two modes, in the other their difference.
    return sorted(abs(modes["TE0"] + sign * modes["TE1"]) ** 2 / 2 for sign in (+1, -1))


fields, arms = [], []
for run in runs:
    run.wait()
    fields.append(np.squeeze(run.get_monitors()[0]))   # (component, x, y)
    arms.append(arm_transmission(run))

# %% [markdown]
# ### Results

# %%
print(f"{labels[design]}\n{'edge shift':>12} {'weaker arm':>12} {'stronger arm':>13} {'stored value':>13}")
for steps, (weak, strong) in zip(states, arms):
    stored = weaker_arm[design, np.flatnonzero(edge_shift == steps * 12.5)[0]]
    print(f"{steps * 12.5:>9.1f} nm {weak:>12.3f} {strong:>13.3f} {stored:>13.3f}")

intensity = [(np.abs(f) ** 2).sum(0) for f in fields]
scale = np.percentile(intensity[1], 99.7)   # one colour scale for the three panels
names = ("Over-etched, -12.5 nm", "As drawn", "Under-etched, +12.5 nm")
x_axis = (np.arange(grid_shape[0]) + 0.5) * dx - size_x / 2
y_axis = (np.arange(grid_shape[1]) + 0.5) * dy - size_y / 2

fig, axes = plt.subplots(1, 3, figsize=(14, 4.9), layout="constrained")
for ax, name, steps, (weak, strong), image in zip(axes, names, states, arms, intensity):
    shown = ax.imshow(image.T / scale, origin="lower", cmap="inferno", vmin=0, vmax=1,
                      extent=[-size_x / 2, size_x / 2, -size_y / 2, size_y / 2])
    margin = 100
    outline = with_guides(shift_edges(patterns[design], steps), margin)
    axis = (np.arange(len(outline)) + 0.5) * pixel - region / 2 - margin * pixel
    ax.contour(axis, axis, outline.T.astype(float), [0.5], colors="white", linewidths=0.6, alpha=0.7)
    ax.set(xlim=(-2.2, 2.4), ylim=(-1.7, 1.7), xlabel="x (μm)",
           title=f"{name}\narms {weak:.3f} and {strong:.3f} of the input")
axes[0].set_ylabel("y (μm)")
fig.colorbar(shown, ax=axes, shrink=0.75, pad=0.01, label=r"$|E|^2$ (normalised, clipped)")
fig.savefig(f"{OUTPUT_DIR}/{NAME}.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# The field inside the device looks nothing like a Y-branch: light bounces between the holes and
# the wavy walls, and interferes so that two clean guided modes leave on the right. Moving all the
# walls by 12.5 nm changes the interference in detail, but the light still arrives in both arms.
# That is what the optimiser was asked for.
#
# The last column of the table holds the values stored with the designs in `designs.npz`. They come
# from simulations of the same devices on the same grid, run when the designs were finished. There,
# the transmission was not read by a mode port: the field in each output arm was overlapped with
# the field of a straight waveguide, simulated separately with the same edge shift, and divided by
# the power that guide carries. The two read-outs are independent, so their agreement also checks
# the mode port.
#
# ### Going further
# * Set `design = 1`, the median conventional design, and compare how much it loses.
# * The method follows F. Wang et al., [Struct. Multidisc. Optim. 43, 767
#   (2011)](https://doi.org/10.1007/s00158-010-0602-y) for the edge states,
#   A. M. Hammond et al., [Opt. Express 29, 23916 (2021)](https://doi.org/10.1364/OE.431188) for
#   their use in photonics, and R. Arrieta et al., [Struct. Multidisc. Optim. 69, 210
#   (2026)](https://doi.org/10.1007/s00158-026-04388-6) for the minimum feature size.

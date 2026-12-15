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
# # Maxwell 3D grating coupler (fiber-to-chip)
# A silicon-on-insulator (SOI) waveguide grating that lifts guided light off the
# chip into a free-space beam aimed at a notional optical fiber. This is the
# canonical photonic-integrated-circuit input/output structure: you cannot
# butt-couple a ~10 um fiber mode to a sub-micron waveguide, so a periodic grating
# diffracts the guided mode upward (out of plane) into a beam the fiber can catch.
#
# This is a genuine 3D structure (no 2D side-view reduction): a finite-width 220 nm
# silicon waveguide on a SiO2 buried oxide (BOX) with an air top-cladding, real
# material indices, and a partial etch grating. The simulation axes are
#   * x = propagation along the chip,
#   * y = lateral (waveguide WIDTH direction),
#   * z = vertical (the layer stack: BOX below, Si core, air above; the beam
#         radiates up toward +z).
#
# The fundamental waveguide mode is launched from the left in the unetched guide.
# Where it reaches the partially-etched grating, each tooth scatters a little
# power; the teeth add coherently into a single diffracted beam leaving the surface
# at an angle set by the grating equation ``n_air sin(theta) = n_eff - lambda / period``
# (first diffracted order), where n_eff belongs to the periodic region rather than to the
# unetched guide. The run reports the angle the beam actually leaves at.
#
# Why a full-wave solver (not ray tracing): coupling is sub-wavelength tooth
# scattering plus near-field overlap with the fiber mode -- diffraction, not
# refraction. The Modified Born Series solver captures the whole near-field-to-
# stand-off region in one CW solve. Quasi-TE polarization (dominant E along the
# width, y) -- the usual silicon-photonics grating mode.
#
# The launch is the guide's own fundamental mode: the engine solves the full-vector
# modes of the (y, z) cross-section of the simulation grid when the run starts, with its
# finite-difference mode solver, and drives the one asked for one way along the guide.
# The source is a specification -- where, which polarization, which order, how long a
# drive -- and the run reports the mode it solved.
#
# The device is a set of box primitives. The tooth edges and the etch floor fall mid-voxel,
# so the service sub-pixel averages the boxes into the voxels they cut. ``GEOMETRY = "array"``
# gives the device as a plain voxel array at the simulation pitch instead, which staircases
# the teeth and moves the beam from +18.1 to +19.6 deg.
#
# Size: one solve, 334.4 Mvoxel including boundaries, 17.44 GB of memory (service estimate).


# %%
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from wavesimpro import Box, Medium, Setup, create_mode_source, create_monitor, submit
from wsutils import output_dir

NAME = "mx_grating_coupler"   # folder on the service and output folder
OUTPUT_DIR = output_dir(NAME)   # <repo root>/output/<NAME>

GEOMETRY = "primitives"   # sub-pixel averaged boxes; "array": voxels at the simulation pitch

# %% [markdown]
# ### Parameters (edit these to rescale)

# %%
wavelength = 1.55  # design wavelength in micrometer (μm)
pixel_size = 0.02  # grid spacing (μm); ~6.5 px across the 130 nm etch, 33 px per period

n_si = 3.476   # silicon core
n_box = 1.444  # SiO2 buried oxide / cladding
n_air = 1.0    # air top cladding

t_core = 0.22   # Si core thickness, vertical z (μm)
W_wg = 2.5      # waveguide / grating width, lateral y (μm)

# Vertical layer stack (z increases upward; beam radiates toward +z into air).
box_thick = 1.30  # BOX thickness below the core (μm)
air_above = 3.60  # air above the core -- room for the beam to lift off (μm)
sim_z = box_thick + t_core + air_above
z_core_bot = box_thick
z_core_top = box_thick + t_core

# Lateral window
sim_y = W_wg + 2.0  # width + cladding/boundary margin (μm)
yc = sim_y / 2

# Grating (partial etch into the top of the core). Period chosen for an off-normal
# first-order beam; the angle it actually leaves at is measured from the solved field.
period = 0.66    # grating pitch Λ (μm)
duty = 0.5       # tooth fraction of the period
etch_depth = 0.13  # partial etch depth from the core top (μm)
n_teeth = 18
grating_start = 3.0  # x where the grating begins (μm)

# The mode is launched one way by driving a length of guide with the mode's own phase,
# so the backward wave cancels. The drive is centred on x_source; its end stays clear
# of the first tooth.
x_source = 1.6        # centre of the driven length (μm)
drive_length = 2.0    # μm of guide driven

# Absorbing boundary, per axis: size each face by the power that reaches it. This device
# radiates through z by design, so z stays thick, with more of it below than above.
boundary_widths = [4.0 * wavelength, 1.0 * wavelength,
                   (2.48 * wavelength, 1.52 * wavelength)]

sim_x = grating_start + n_teeth * period + 3.0  # lead-in + grating + tail

nx = int(round(sim_x / pixel_size))
ny = int(round(sim_y / pixel_size))
nz = int(round(sim_z / pixel_size))
kz_core_top = int(round(z_core_top / pixel_size))
jy0 = int(round((yc - W_wg / 2) / pixel_size))
jy1 = int(round((yc + W_wg / 2) / pixel_size))

# %% [markdown]
# ### Emission-angle target

# %%
# Fibre grating couplers are aimed off normal on purpose: at exact normal incidence the
# second order reflects straight back down the waveguide. This period puts the first order
# near 20 deg, and the run measures where it lands.
#
# The grating equation n_air*sin(theta) = n_eff - lambda/period gives the angle, but n_eff
# there belongs to the PERIODIC region, not to the unetched input guide. It is a Bloch index
# of the tooth-groove structure, not an average of the two segment indices, so the closed
# form does not pin it down -- and since lambda/period is subtracted from it, a small index
# error becomes a large angle error.
ANGLE_TARGET = 20.0  # degrees from normal, first order
print(f"Grating: period={period} um, {n_teeth} teeth, {duty:.0%} duty, "
      f"{etch_depth*1e3:.0f} nm etch")
print(f"  designed for a first-order beam near {ANGLE_TARGET:.0f} deg from normal")

# %% [markdown]
# ### Build the 3D geometry

# %%
# The teeth: silicon kept at full thickness. Everything between them is etched down by
# etch_depth; the lead-in and the tail are unetched.
teeth = [(0.0, grating_start + duty * period)]
teeth += [(grating_start + k * period, grating_start + k * period + duty * period)
          for k in range(1, n_teeth)]
teeth += [(grating_start + n_teeth * period, sim_x)]


air, sio2, silicon = Medium("Air", n_air), Medium("SiO2", n_box), Medium("Si", n_si)


def box(name, medium, x_span, y_span, z_span):
    """A box from spans in grid-corner coordinates (μm), sub-pixel averaged. The solver's
    coordinates are centred on the domain."""
    centre = [(a + b) / 2 - s / 2 for (a, b), s in zip((x_span, y_span, z_span), (sim_x, sim_y, sim_z))]
    size = [b - a for a, b in (x_span, y_span, z_span)]
    return Box(n=medium, name=name, center=centre, size=size, subpixel=True)


def paint_array():
    """Permittivity voxel by voxel at the simulation pitch; every edge snaps to the nearest
    voxel boundary."""
    at = lambda value: int(round(value / pixel_size))
    n = np.full((nx, ny, nz), n_air, dtype=np.complex64)
    kb, ke = at(z_core_bot), at(z_core_top - etch_depth)
    n[:, :, :kb] = n_box                         # BOX slab (all x, y)
    n[:, jy0:jy1, kb:ke] = n_si                  # etched slab, full length
    for xa, xb in teeth:
        n[at(xa):min(at(xb), nx), jy0:jy1, ke:kz_core_top] = n_si
    return n ** 2


setup = Setup(wavelength, pixel_size, (nx, ny, nz), boundary_widths=boundary_widths,
              background=air, name=NAME, folder=NAME)
if GEOMETRY == "primitives":
    primitives = [box("box_oxide", sio2, (0, sim_x), (0, sim_y), (0, z_core_bot)),
                  box("si_slab", silicon, (0, sim_x), (yc - W_wg / 2, yc + W_wg / 2),
                      (z_core_bot, z_core_top - etch_depth))]
    primitives += [box(f"tooth_{k}", silicon, span, (yc - W_wg / 2, yc + W_wg / 2),
                       (z_core_top - etch_depth, z_core_top)) for k, span in enumerate(teeth)]
    setup.add(*primitives)
    described = f"{len(primitives)} boxes"
elif GEOMETRY == "array":
    setup.set_permittivity(paint_array())
    described = "voxel array"
else:
    raise ValueError(f"GEOMETRY must be 'primitives' or 'array', got {GEOMETRY!r}")
print(f"Interior grid: {nx} x {ny} x {nz} = {nx * ny * nz / 1e6:.1f} Mvoxel  (px={pixel_size} um); "
      f"device as {described}")

# %% [markdown]
# ### Source: the engine solves and launches the waveguide mode

# %%
# The cut is the (y, z) layer where the drive ends. At run start the engine solves the
# full-vector modes of that layer of the voxelised device and drives the quasi-TE
# fundamental (E along y, across the guide) over ``drive_length`` of guide ending at the
# cut. The solve window is the whole layer: the guide is the only core in it.
i_drive_end = int(round((x_source + drive_length / 2) / pixel_size))
source = create_mode_source(name="TE0", axis="x", plane_index=i_drive_end, direction=+1,
                            polarization="TE", order=0, drive_length_um=drive_length,
                            engine_solver="fd")
print(f"Mode source: quasi-TE fundamental, {drive_length} um of guide driven towards +x, "
      f"ending at x = {i_drive_end * pixel_size:.2f} um")

y_mid = (jy0 + jy1) // 2

# %% [markdown]
# ### Monitor: return just the x-z cut-plane this figure plots

# %%
# A monitor crops the result to this plane server-side, so only a thin slice is
# transferred instead of the full volume. The monitor is a thin slab through the guide
# centre; voxel index i on an n-voxel axis sits at (i + 0.5 - n/2)*px in domain-centred
# world coordinates.
y_world = (y_mid + 0.5 - ny / 2) * pixel_size
monitor = create_monitor(
    name="cutplane",
    center_x=0.0, center_y=y_world, center_z=0.0,
    size_x=nx * pixel_size, size_y=3 * pixel_size, size_z=nz * pixel_size,
)

# %% [markdown]
# ### Run: submit the setup, read the monitor and the solved mode

# %%
# A setup is one document: the domain and grid, air as background, the device, the source
# and the monitor. ``submit`` checks it, uploads any array, saves it on a new project and
# starts the run.
print(f"Monitor: y = {y_world:+.4f} um, {nx * pixel_size:.2f} x {nz * pixel_size:.2f} um, 3 voxels thick")
setup.add(source, monitor)
run = submit(setup)
run.wait()

u = run.get_monitors()[0]
np.save(f"{OUTPUT_DIR}/cutplane.npy", u)
launched = run.mode_sources()[0]
with open(f"{OUTPUT_DIR}/modeSources.json", "w") as f:
    json.dump(launched, f, indent=1)
neff_launched = launched["neff"]["re"]
share = launched["eShare"]
print(f"{run.iterations} iterations, residual {run.residual_norm:.1e}; launched mode neff = {neff_launched:.4f}, "
      f"E energy {share['y']:.1%} across, {share['z']:.1%} vertical, {share['x']:.1%} longitudinal")

# The plotted plane: x-z through the guide centre, the monitor's middle voxel (y_mid).
ey = u[1][:, u.shape[2] // 2, :]
intensity = np.abs(ey) ** 2
intensity /= intensity.max()
extent = [0, sim_x, 0, sim_z]

# %% [markdown]
# ### Where the beam goes

# %%
def beam_angle(intensity):
    """Degrees from normal of the emitted beam: the brightest point at each height in the
    air, 1 to 3 um above the core, with a line fitted through them. Tracking the peak
    rather than the intensity centroid matters: the centroid is dragged by the broad tails
    and by light still in the guide, so it shifts with the integration window."""
    heights, peaks = [], []
    for h in np.arange(1.0, min(3.0, air_above - 0.6), 0.1):
        k = kz_core_top + int(round(h / pixel_size))
        if k >= intensity.shape[1]:
            break
        line = intensity[:, k]
        j = int(np.argmax(line))
        curv = line[j - 1] - 2 * line[j] + line[j + 1] if 0 < j < len(line) - 1 else 0.0
        sub = (line[j - 1] - line[j + 1]) / (2 * curv) if curv else 0.0   # sub-voxel peak
        heights.append(h)
        peaks.append((j + sub) * pixel_size)
    slope, offset = np.polyfit(heights, peaks, 1)
    return float(np.degrees(np.arctan(slope))), np.array(heights), np.array(peaks), (slope, offset)


def draw_beam(ax, heights, peaks, fit):
    """The tracked peaks and the fitted line, from the core top up through the air."""
    ax.plot(peaks, z_core_top + heights, ".", color="white", ms=3)
    zz = np.array([0.0, air_above])
    ax.plot(fit[1] + fit[0] * zz, z_core_top + zz, color="white", lw=0.8, alpha=0.8)


angle_deg, beam_h, beam_x, beam_fit = beam_angle(intensity)
n_eff_periodic = np.sin(np.radians(angle_deg)) * n_air + wavelength / period
print(f"Beam at {angle_deg:+.2f} deg from normal against a {ANGLE_TARGET:.0f} deg target; "
      f"implies n_eff {n_eff_periodic:.4f} for the periodic region")
with open(f"{OUTPUT_DIR}/results.json", "w") as f:
    json.dump(dict(geometry=GEOMETRY, angle_deg=angle_deg, n_eff_periodic=n_eff_periodic,
                   neff_launched=neff_launched, iterations=run.iterations), f, indent=1)

plt.figure(figsize=(11, 5))
plt.imshow(intensity.T, cmap="inferno", origin="lower", extent=extent, norm=LogNorm(vmin=1e-4, vmax=1.0),
           aspect="equal")
cbar = plt.colorbar(fraction=0.025, pad=0.02)
cbar.ax.set_title(r"$|E_y|^2$")
for z_line in (z_core_bot, z_core_top):
    plt.axhline(z_line, color="cyan", lw=0.5, alpha=0.4)
draw_beam(plt.gca(), beam_h, beam_x, beam_fit)
plt.xlabel(r"$x~(\mu m)$ -- propagation")
plt.ylabel(r"$z~(\mu m)$ -- BOX (bottom) / Si / air (top)")
plt.title(f"3D grating coupler: guided mode diffracted to a free-space beam at {angle_deg:+.1f} deg\n"
          f"(x-z plane through the guide centre)")
plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/mx_grating_coupler.png", dpi=300, bbox_inches="tight")
plt.savefig(f"{OUTPUT_DIR}/mx_grating_coupler.pdf", bbox_inches="tight")
plt.show()
plt.close("all")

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
# # An OCT beam on a dermal capillary with red blood cells, in scattering dermis, in three dimensions
# A weakly focused beam at 1300 nm, as from the scan lens of an OCT sample arm, is focused to
# a 6 um spot 150 um below the surface of dermis, onto a capillary that crosses the beam at
# that depth. The capillary winds gently and holds plasma and red blood cells in single
# file, each cell tilted and sized differently. Three cases share one grid: clear tissue of
# the same mean index, scattering tissue, and scattering tissue with the capillary. Scalar
# Helmholtz in a 64 x 64 um wide, 200 um deep volume: x is depth, y and z run along the
# surface, the capillary runs along z, and a water layer lies above the tissue.
#
# The tissue is a continuous random index with a power-law (Whittle-Matern) spectrum [1, 2],
# set to a scattering coefficient of 10 /mm, within the 2 to 13 /mm OCT attenuation reported
# for skin at about 1300 nm [3], and an assumed anisotropy g = 0.9 [4]. Each red cell is a
# biconcave mesh 7.6 um across (red cell geometry: [7]); the plasma and cell indices are
# assumed (red cell index up to 1100 nm: [8]). What comes back is speckle, so the tissue is
# solved for four random realisations (seeds), each with and without the same capillary.
#
# With ``USE_MONITORS`` only planes of the field come back: two axial sections through the
# beam, transverse planes every 10 um of depth and at the top and bottom of the lumen, and a
# return plane in the water.
#
# Size: 9 solves (clear tissue, and four tissue seeds with and without the capillary), each
# 330.1 Mvoxel including boundaries (213 Mvoxel inside them), 10.0 GB of memory (service
# estimate). Each solve in tissue uploads its index, drawn on this machine, as a float32 array
# of those 213 Mvoxel. Monitor fields are kept under ``output/hmhz_oct_beam_capillary_3d`` at the
# repository root, so a rerun re-analyses without re-solving.
#
# ![OCT attenuation imaging of human skin in vivo](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/b293/7118361/3d305ca63bfb/JBO-025-040901-g006.jpg)
#
# *Measured skin, for comparison: OCT image of the vasculature of normal skin (a), its map of the
# attenuation coefficient (b), a fit disturbed by a blood vessel (c), and attenuation maps of a
# burn scar before and after laser treatment (d, e). Fig. 6 of P. Gong et al., J. Biomed. Opt. 25,
# 040901 (2020), [doi:10.1117/1.JBO.25.4.040901](https://doi.org/10.1117/1.JBO.25.4.040901),
# reproduced unmodified under a [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence.*
#
# The correlation family of the index model and rendered realisations of it are shown in
# Figs. 4 and 11 of [2]; a full-wave model of OCT image formation in scattering media is in [6].

# %%
import io
import json
import re
import sys
from contextlib import contextmanager, redirect_stderr
from functools import lru_cache
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from scipy import fft
from scipy.optimize import brentq

from wavesimpro import FieldSource, Monitor, Setup, Stl, VoxelArray, submit

plt.rcParams["figure.dpi"] = 72     # figures shown in the notebook; the saved PNGs set their own dpi
NAME = "hmhz_oct_beam_capillary_3d"
small_test = False    # True: a 24 x 24 x 40 um domain with a 4 um focus 20 um deep and one seed, to try the setup
USE_MONITORS = True   # False: return and save the whole field (213 million complex values per solve)
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "pyproject.toml").exists())   # the repository root
OUTPUT_DIR = ROOT / "output" / NAME / ("small_test" if small_test else "")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ### Parameters

# %%
wavelength = 1.30       # um
n_water = 1.33          # water or gel between the scan lens and the skin
n_tissue = 1.38         # mean index of dermis, assumed (measured dermis indices: [5])
spot_fwhm = 6.0         # um, intensity FWHM of the focus in clear tissue (NA about 0.08)
depth = 150.0           # um, focus below the surface, normal incidence
width = 64.0            # um, along y and along z
domain_depth = 200.0    # um along x: water, then tissue
cover = 12.0            # um of water above the surface
seeds = (0, 1, 2, 3)    # tissue realisations, each solved with and without the capillary; the figures show the first
if small_test:
    width, domain_depth, depth, spot_fwhm, seeds = 24.0, 40.0, 20.0, 4.0, seeds[:1]

# Assumed dermis values at 1300 nm, not measured here.
mean_free_path = 100.0  # um (scattering coefficient 10 /mm)
anisotropy = 0.9        # g
exponent = 1.5          # m of the tissue spectrum (1 + kappa^2 l^2)^(-m)

# Capillary along z; its axis passes through the focus at z = 0 and wanders in depth and sideways.
lumen_diameter = 10.0   # um
wander = 3.0            # um, amplitude of the two sines
wander_period = [70.0, 50.0]    # um, of the sine in depth and of the sine sideways
wander_phase = [0.4, -0.8]      # rad
cell_count = 1 if small_test else 11    # evenly spread along z
tilt_range = [10.0, 35.0]       # degrees between a cell's disc normal and the tube axis
max_offset = 0.3        # um, largest offset of a cell's centre from the tube axis
scale_range = [0.85, 1.0]       # size factor of a cell
thickness_jitter = 0.04         # largest further relative change of a cell's thickness
cell_seed = 1
n_plasma = 1.345        # assumed
n_cell = 1.39           # assumed

# Red blood cell mesh, path from the repository root: units um, centred on the origin, disc normal to z.
cell_stl = "biomedical/hmhz_oct_beam_capillary_3d/ery_light.stl"
cell_diameter = 7.58    # um, across the disc
cell_thickness = 1.845  # um, at the thickest, near the rim
cell_volume = 67.58     # um^3, enclosed by the mesh

pitch = wavelength / (6 * n_tissue)     # 6 voxels per wavelength in the tissue
taper = 8.0             # um: the index fluctuation fades out this close to the sides and bottom
x_source = 2.0          # um, source sheet, in the water
x_return = 7.0          # um, return plane, between the source and the surface
plane_step = 10.0       # um between transverse planes
edge = 3.0              # um: band along the sides where the power next to the absorbers is counted
boundary = 5 * wavelength
absorber = dict(boundary_width=boundary, boundary_profile="cubic", boundary_strength=0.5, alpha=0.75)
# Saved fields, tissue and capillary are reused only if they were made with these values; a tissue solve uses its
# own seed.
params = dict(wavelength=wavelength, n_water=n_water, n_tissue=n_tissue, spot_fwhm=spot_fwhm, depth=depth,
              width=width, domain_depth=domain_depth, cover=cover, mean_free_path=mean_free_path,
              anisotropy=anisotropy, exponent=exponent, seed=seeds[0], pitch=pitch, taper=taper,
              x_source=x_source, x_return=x_return, **absorber)
vessel_params = dict(params, lumen_diameter=lumen_diameter, wander=wander, wander_period=wander_period,
                     wander_phase=wander_phase, cell_count=cell_count, tilt_range=tilt_range, max_offset=max_offset,
                     scale_range=scale_range, thickness_jitter=thickness_jitter, cell_seed=cell_seed,
                     n_plasma=n_plasma, n_cell=n_cell, cell_stl=cell_stl, cell_diameter=cell_diameter,
                     cell_thickness=cell_thickness, cell_volume=cell_volume)

k_water = 2 * np.pi * n_water / wavelength
k = 2 * np.pi * n_tissue / wavelength
waist = spot_fwhm / np.sqrt(2 * np.log(2))      # 1/e^2 intensity half-width
rayleigh = np.pi * waist ** 2 * n_tissue / wavelength

nx = 2 * int(round(domain_depth / pitch / 2))
ny = nz = 2 * int(round(width / pitch / 2)) + 1     # odd, so a voxel row lies on the beam axis
x = (np.arange(nx) + 0.5) * pitch
y = (np.arange(ny) - ny // 2) * pitch               # also the z coordinate
j_axis = ny // 2
i_surface = int(round(cover / pitch))               # first tissue voxel; the surface is its top face
x_surface = i_surface * pitch
thickness = (nx - i_surface) * pitch
i_source, i_return = int(x_source / pitch), int(x_return / pitch)
n_boundary = int(np.ceil(boundary / pitch))
voxels = (nx + 2 * n_boundary) * (ny + 2 * n_boundary) * (nz + 2 * n_boundary)
lumen_radius = lumen_diameter / 2
x_vessel = x_surface + depth                        # the capillary axis passes through (x_vessel, 0, 0)


def plane_index(d):
    """Index along x of the voxel layer that holds depth d below the surface."""
    return int(np.floor((x_surface + d) / pitch))


shown_depths = (0.0, depth / 3, 2 * depth / 3, depth)
vessel_depths = (depth - lumen_radius, depth, depth + lumen_radius)    # top, axis and bottom of the lumen at z = 0
plane_depths = sorted({*np.arange(0.0, thickness - taper + 1e-9, plane_step), *shown_depths, *vessel_depths})
i_focus = plane_index(depth)
print(f"Grid {nx} x {ny} x {nz}, pitch {pitch * 1e3:.1f} nm, {voxels / 1e6:.1f} million voxels with boundaries; "
      f"NA {wavelength / (np.pi * waist):.3f}, Rayleigh range in tissue {rayleigh:.0f} um")

# %% [markdown]
# ### Tissue: a power-law random index with a given mean free path and g
# The index is n_tissue (1 + d), with d a random field of power spectrum
#
#     Phi(kappa) = A (1 + kappa^2 l^2)^(-m).
#
# With m = 3/2 the phase function is Henyey-Greenstein and the variance of d grows with the
# grid's highest frequency, so A is set from the mean free path. Each voxel holds the mean of d
# over the voxel, which multiplies Phi by sinc^2(kappa_i pitch / 2) along each axis. To first
# order in d, with k the wavenumber in the tissue and q = k (s - x),
#
#     1 / mean free path = k^4 / (4 pi^2) * integral over the directions s of Phi(q) sinc^2 sinc^2 sinc^2,
#
# and g is the mean cosine of the scattering angle under the same weight: l is solved for g,
# then A for the mean free path.

# %%
def spectrum(kappa, l):
    """(1 + kappa^2 l^2)^(-m): Phi per unit A."""
    return (1 + (kappa * l) ** 2) ** -exponent


def voxel_response(q):
    """Power response of an average over one voxel along one axis."""
    return np.sinc(q * pitch / (2 * np.pi)) ** 2


theta = np.linspace(0, np.pi, 4001)[:, None]
phi = (np.arange(64) + 0.5)[None, :] * 2 * np.pi / 64
q_x, q_y, q_z = k * (np.cos(theta) - 1), k * np.sin(theta) * np.cos(phi), k * np.sin(theta) * np.sin(phi)


def scattering(l):
    """Scattering per unit solid angle and unit A, k^4 / (4 pi^2) Phi(q) sinc^2 sinc^2 sinc^2, on (theta, phi)."""
    return (k ** 4 / (4 * np.pi ** 2) * spectrum(np.sqrt(q_x ** 2 + q_y ** 2 + q_z ** 2), l)
            * voxel_response(q_x) * voxel_response(q_y) * voxel_response(q_z))


def over_angles(f):
    """Integral of f(theta, phi) over the solid angle."""
    return np.trapezoid(f.mean(axis=1) * 2 * np.pi * np.sin(theta[:, 0]), theta[:, 0])


correlation_length = brentq(lambda l: over_angles(scattering(l) * np.cos(theta)) / over_angles(scattering(l))
                            - anisotropy, 0.01, 20)
amplitude = 1 / (mean_free_path * over_angles(scattering(correlation_length)))
print(f"Correlation length {correlation_length:.2f} um (k l = {k * correlation_length:.1f})")

# %% [markdown]
# The field is white noise filtered by the square root of the spectrum the grid holds, then
# faded to zero near the sides and the bottom.

# %%
tissue_file = OUTPUT_DIR / "tissue.json"
index_files = {"section": OUTPUT_DIR / "index_section.npy", "plane": OUTPUT_DIR / "index_plane.npy"}
i_index_plane = plane_index(shown_depths[1])


def current(record, wanted):
    """True if the JSON record exists and was written with the parameters ``wanted``."""
    return record.exists() and json.loads(record.read_text()).get("params") == wanted


def ramp(distance):
    return np.where(distance < taper, 0.5 - 0.5 * np.cos(np.pi * distance / taper), 1.0).astype(np.float32)


@lru_cache(maxsize=1)
def fluctuation(seed):
    """d on the tissue part of the grid, faded to zero near the sides and bottom."""
    nt = nx - i_surface
    d = np.random.default_rng(seed).standard_normal((nt, ny, nz), dtype=np.float32)
    s = fft.rfftn(d, workers=-1)
    del d
    qx = 2 * np.pi * fft.fftfreq(nt, pitch)
    qy = 2 * np.pi * fft.fftfreq(ny, pitch)[:, None]
    qz = 2 * np.pi * fft.rfftfreq(nz, pitch)[None, :]
    lateral, response = qy ** 2 + qz ** 2, voxel_response(qy) * voxel_response(qz)
    count = np.full(qz.shape, 2.0)          # each rfft column stands for itself and its mirror
    count[0, 0] = 1
    if nz % 2 == 0:
        count[0, -1] = 1
    variance = 0.0
    for i, q in enumerate(qx):
        power = amplitude * spectrum(np.sqrt(q ** 2 + lateral), correlation_length) * voxel_response(q) * response
        variance += float((power * count).sum()) / pitch ** 3
        s[i] *= np.sqrt(power / pitch ** 3).astype(np.float32)
    d = fft.irfftn(s, s=(nt, ny, nz), workers=-1)
    del s
    drawn = float(d.std(dtype=np.float64))
    d *= ramp(thickness - (np.arange(nt) + 0.5) * pitch)[:, None, None]
    d *= ramp(ny * pitch / 2 - np.abs(y))[None, :, None]
    d *= ramp(nz * pitch / 2 - np.abs(y))[None, None, :]
    if seed == seeds[0]:
        stats = dict(correlation_length=correlation_length, amplitude=amplitude,
                     index_std_expected=float(np.sqrt(variance / (nt * ny * nz))) * n_tissue,
                     index_std_drawn=drawn * n_tissue, params=params)
        tissue_file.write_text(json.dumps(stats, indent=1))
        np.save(index_files["section"], (n_tissue * (1 + d[:, :, j_axis])).astype(np.float32))
        np.save(index_files["plane"], (n_tissue * (1 + d[i_index_plane - i_surface])).astype(np.float32))
    return d


# %% [markdown]
# ### Capillary with red blood cells
# The capillary runs along z; its axis wanders by one sine in depth and one sideways and
# passes through the focus at z = 0. Plasma replaces the tissue within ``lumen_diameter`` / 2
# of the axis, with a one-voxel blend at the wall.
#
# The red cells lie in single file, each the mesh ``cell_stl`` drawn by the service with
# sub-pixel averaging: offset from the axis by at most ``max_offset``, tilted by an angle in
# ``tilt_range``, scaled by a factor in ``scale_range`` and in thickness by up to
# ``thickness_jitter`` more. Every cell stays two voxels inside the wall, and is drawn again if
# it comes within two voxels of an earlier cell. The tube haematocrit, the share of the lumen the cells fill between the
# first and the last, is checked on the permittivity the service built.

# %%
def centreline(z):
    """x (from the top of the domain) and y of the capillary axis at z, and its unit tangent."""
    w = [2 * np.pi / p for p in wander_period]
    arg = [w[0] * z + wander_phase[0], w[1] * z + wander_phase[1]]
    xc = x_vessel + wander * (np.sin(arg[0]) - np.sin(wander_phase[0]))
    yc = wander * (np.sin(arg[1]) - np.sin(wander_phase[1]))
    tangent = np.stack(np.broadcast_arrays(wander * w[0] * np.cos(arg[0]), wander * w[1] * np.cos(arg[1]), 1.0))
    return xc, yc, tangent / np.linalg.norm(tangent, axis=0)


def axis_distance(xs, ys, zs):
    """Distance of the points (xs, ys, zs) from the tangent line of the axis at zs."""
    xc, yc, (tx, ty, _) = centreline(zs)
    dx, dy = xs - xc, ys - yc
    return np.sqrt(dx ** 2 + dy ** 2 - (dx * tx + dy * ty) ** 2)


axis_x, axis_y, axis_t = centreline(y)  # y is also the z coordinate
reach = lumen_radius / axis_t[2].min() + pitch      # half width of the lumen in a plane of constant z, and a voxel
i_vessel = slice(int((axis_x.min() - reach) / pitch), int((axis_x.max() + reach) / pitch) + 1)
j_vessel = slice(j_axis + int(np.floor((axis_y.min() - reach) / pitch)),
                 j_axis + int(np.ceil((axis_y.max() + reach) / pitch)) + 1)


def lumen():
    """Share of plasma in each voxel of the slab [i_vessel, j_vessel] around the capillary."""
    d = axis_distance(x[i_vessel, None, None], y[None, j_vessel, None], y[None, None, :])
    return np.clip((lumen_radius - d) / pitch + 0.5, 0, 1).astype(np.float32)


cell_bound = np.hypot(cell_diameter / 2, cell_thickness / 2 * (1 + thickness_jitter))  # radius around any cell
assert max_offset + cell_bound + 2 * pitch < lumen_radius, "a cell may reach the wall: lower max_offset"
z_end = nz * pitch / 2 - taper - cell_bound - max_offset
cell_z = np.linspace(-z_end, z_end, cell_count) if cell_count > 1 else np.zeros(1)


def rotation_to(normal):
    """Rotation (rx, ry, rz) in degrees that turns the mesh's z axis onto the unit vector normal: about y, then x."""
    return float(np.degrees(np.arctan2(-normal[1], normal[2]))), float(np.degrees(np.arcsin(normal[0]))), 0.0


def support(cell, u):
    """Half extent along the unit vector u of the cylinder that bounds the cell."""
    c = abs(cell["normal"] @ u)
    return (cell_diameter / 2 * cell["scale"][0] * np.sqrt(max(1 - c ** 2, 0))
            + cell_thickness / 2 * cell["scale"][2] * c)


def apart(a, b):
    """True if a plane across the tube, either disc or the line of centres keeps the cells two voxels apart."""
    d = b["centre"] - a["centre"]
    for u in (a["tangent"] + b["tangent"], a["normal"], b["normal"], d):
        u = u / np.linalg.norm(u)
        if abs(d @ u) > support(a, u) + support(b, u) + 2 * pitch:
            return True
    return False


@lru_cache(maxsize=1)
def cell_placements():
    """Centre (domain-centred um), unit disc normal, tilt (degrees) and scale of each cell."""
    rng = np.random.default_rng(cell_seed)
    cells = []
    for z0 in cell_z:
        xc, yc, tangent = centreline(z0)
        e1 = np.cross(tangent, (1.0, 0.0, 0.0))
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(tangent, e1)
        while True:
            s, tilt, azimuth = rng.uniform(*scale_range), rng.uniform(*tilt_range), 2 * np.pi * rng.random()
            offset = rng.normal(size=3)
            offset *= max_offset * rng.random() / np.linalg.norm(offset)
            side = np.cos(azimuth) * e1 + np.sin(azimuth) * e2
            cell = dict(centre=np.array([xc - nx * pitch / 2, yc, z0]) + offset, tangent=tangent, tilt=tilt,
                        normal=np.cos(np.radians(tilt)) * tangent + np.sin(np.radians(tilt)) * side,
                        scale=(s, s, s * (1 + rng.uniform(-thickness_jitter, thickness_jitter))))
            if all(apart(c, cell) for c in cells):
                break
        cells.append(cell)
    return cells


span = np.linspace(cell_z[0] - cell_bound, cell_z[-1] + cell_bound, 1001)
lumen_volume = np.pi * lumen_radius ** 2 * np.trapezoid(1 / centreline(span)[2][2], span)
cells_volume = cell_volume * sum(np.prod(c["scale"]) for c in cell_placements())
haematocrit = cells_volume / lumen_volume


def vessel_shapes():
    return [Stl(n=n_cell, name=f"cell_{i}", path=ROOT / cell_stl, center=tuple(map(float, c["centre"])),
                rotation=rotation_to(c["normal"]), scale=tuple(map(float, c["scale"])), subpixel=True)
            for i, c in enumerate(cell_placements())]


def medium(case, seed):
    """Refractive index over the domain: water above the surface, then clear or scattering tissue, and the lumen."""
    index = np.full((nx, ny, nz), n_water, dtype=np.float32)
    below = index[i_surface:]
    if case == "clear":
        below.fill(1)
    else:
        np.add(fluctuation(seed), 1, out=below)
    below *= n_tissue
    if case == "capillary":
        slab = index[i_vessel, j_vessel]
        slab += lumen() * (n_plasma - slab)
    return VoxelArray(array=index, data_type="RefractiveIndex", subpixel=False)


vessel_file = OUTPUT_DIR / "vessel.json"
vessel_index_files = {name: OUTPUT_DIR / f"vessel_index_{name}.npy" for name in ("along", "above", "across")}


def save_vessel(eps):
    """From the permittivity the service built: three index sections of the capillary and the cells' volume."""
    window = eps[i_vessel, j_vessel].real
    share = np.where(lumen() == 1, (window - n_plasma ** 2) / (n_cell ** 2 - n_plasma ** 2), 0)
    volume = float(share.sum(dtype=np.float64)) * pitch ** 3
    i, j, k = np.floor(axis_x / pitch).astype(int), np.round(axis_y / pitch).astype(int) + j_axis, np.arange(nz)
    z_across = min((c["centre"][2] for c in cell_placements()), key=abs)
    k_cell = int(np.argmin(np.abs(y - z_across)))
    np.save(vessel_index_files["along"], np.sqrt(window[:, j - j_vessel.start, k]))     # follows the axis sideways
    np.save(vessel_index_files["above"], np.sqrt(window[i - i_vessel.start, :, k]).T)   # follows the axis in depth
    np.save(vessel_index_files["across"], np.sqrt(window[:, :, k_cell]))
    stats = dict(cells=cell_count, cells_volume=cells_volume, cells_volume_grid=volume, haematocrit=haematocrit,
                 haematocrit_grid=volume / lumen_volume, z_across=float(y[k_cell]), params=vessel_params)
    vessel_file.write_text(json.dumps(stats, indent=1))


# %% [markdown]
# ### Source: the beam that focuses at the chosen depth in clear tissue
# The Gaussian focus is carried back by its angular spectrum through the tissue and the water
# to the source sheet. A sheet radiates each plane wave with an amplitude proportional to
# 1 / k_x, so each component is multiplied by k_x.

# %%
def carried_back(water_path, sheet=False):
    """The focus carried back through the tissue and water_path um of water, on the (y, z) grid."""
    pad = 3 * ny // 2                           # the wrapped copies stay outside
    m = ny + 2 * pad
    yy = (np.arange(m) - pad - ny // 2) * pitch
    ky = 2 * np.pi * fft.fftfreq(m, pitch)
    transverse = ky[:, None] ** 2 + ky[None, :] ** 2
    kx_tissue = np.sqrt(np.maximum(k ** 2 - transverse, 0))
    kx_water = np.sqrt(np.maximum(k_water ** 2 - transverse, 0))
    focus = np.exp(-(yy[:, None] ** 2 + yy[None, :] ** 2) / waist ** 2)
    spectrum_ = fft.fft2(focus) * np.exp(-1j * (kx_tissue * depth + kx_water * water_path))
    if sheet:
        spectrum_ *= kx_water / k_water
    return fft.ifft2(spectrum_)[pad:pad + ny, pad:pad + nz]


def beam_source():
    sheet = carried_back(x_surface - x[i_source], sheet=True)
    rim = np.concatenate([sheet[0], sheet[-1], sheet[:, 0], sheet[:, -1]])
    reach = np.abs(rim).max() / np.abs(sheet).max()
    assert reach < 1e-3, f"the beam reaches the side of the domain ({reach:.1e} of its peak): raise width"
    return FieldSource(sheet.astype(np.complex64)[None], position=(i_source, 0, 0))   # one voxel layer, by its corner


# %% [markdown]
# ### Monitors and solves
# Each monitor is a zero-thickness box through the centre of one voxel layer; voxel i of an
# n-voxel axis lies at (i + 0.5 - n/2) * pitch from the domain centre. Every seed has the same
# capillary and cells.

# %%
def layer(name, axis, index):
    a = "xyz".index(axis)
    shape = [nx, ny, nz]
    centre, size = [0.0, 0.0, 0.0], [n * pitch for n in shape]
    centre[a], size[a] = (index + 0.5 - shape[a] / 2) * pitch, 0.0
    cut = tuple(index if i == a else slice(None) for i in range(3))     # the same layer of the full field
    return Monitor(name, center=centre, size=size), tuple(n for i, n in enumerate(shape) if i != a), cut


monitors = {"section_xy": layer("section_xy", "z", j_axis),     # depth x y, through the axis, across the capillary
            "section_xz": layer("section_xz", "y", j_axis),     # depth x z, along the capillary
            "return": layer("return", "x", i_return)}
monitors.update({f"depth_{d:g}": layer(f"depth_{d:g}", "x", plane_index(d)) for d in plane_depths})


@contextmanager
def without_progress_bars():
    """Drop the client's upload and download progress bars, which it writes to stderr; pass anything else on."""
    buffer = io.StringIO()      # the client has no switch for these bars
    try:
        with redirect_stderr(buffer):
            yield
    finally:
        kept = [line for line in re.split(r"[\r\n]+", buffer.getvalue())
                if line.strip() and not re.match(r"(Upload|Download) .*\|", line)]
        if kept:
            print("\n".join(kept), file=sys.stderr)


def solve(case, seed=None):
    """Monitor fields of one solve and its record, solved or loaded from OUTPUT_DIR; clear tissue has no seed."""
    label = case if seed is None else f"{case}_seed{seed}"
    files = {name: OUTPUT_DIR / f"{label}_{name}.npy" for name in monitors}
    record = OUTPUT_DIR / f"{label}_solve.json"
    field_file = OUTPUT_DIR / f"{label}_field.npy"
    wanted = dict(vessel_params if case == "capillary" else params, **({} if seed is None else dict(seed=seed)),
                  use_monitors=USE_MONITORS)
    keep_vessel = case == "capillary" and seed == seeds[0]      # the capillary is the same for every seed
    needed = [*files.values(), *([vessel_file, *vessel_index_files.values()] if keep_vessel else []),
              *([] if USE_MONITORS else [field_file])]
    if not (current(record, wanted) and all(f.exists() for f in needed)):
        setup = Setup(wavelength, pitch, (nx, ny, nz), name=f"{NAME} {label}", folder=NAME, **absorber)
        setup.add(medium(case, seed), *(vessel_shapes() if case == "capillary" else []), beam_source(),
                  *(m for m, _, _ in monitors.values() if USE_MONITORS))
        with without_progress_bars():
            run = submit(setup).wait(quiet=True)
            if USE_MONITORS:
                result = run.get_monitors()
            else:
                volume = run.get_field()
                np.save(field_file, volume)
                result = [volume[cut] for _, _, cut in monitors.values()]
            if keep_vessel:
                save_vessel(run.get_permittivity())
        assert len(result) == len(monitors), f"{len(result)} monitor fields for {len(monitors)} monitors"
        for (name, (_, shape, _)), u in zip(monitors.items(), result):
            assert u.size == np.prod(shape), f"monitor {name}: shape {u.shape}, expected {shape}"
            np.save(files[name], u.reshape(shape).astype(np.complex64))
        print(f"{label}: {run.iterations} iterations, residual {run.residual_norm:.1e}")
        record.write_text(json.dumps(dict(case=label, grid=[nx, ny, nz], voxels=voxels, iterations=int(run.iterations),
                                          residual=float(run.residual_norm), params=wanted)))
    return {name: np.load(f) for name, f in files.items()}, json.loads(record.read_text())


runs = {"clear": solve("clear")}
for s in seeds:
    runs.update({f"{case}_seed{s}": solve(case, s) for case in ("tissue", "capillary")})
clear = runs["clear"][0]
tissues = [runs[f"tissue_seed{s}"][0] for s in seeds]
capillaries = [runs[f"capillary_seed{s}"][0] for s in seeds]
tissue, capillary = tissues[0], capillaries[0]      # the seed shown in the figures
if not current(tissue_file, params):
    fluctuation(seeds[0])
tissue_stats = json.loads(tissue_file.read_text())
vessel = json.loads(vessel_file.read_text())
tilts = [c["tilt"] for c in cell_placements()]
print(f"Index standard deviation, seed {seeds[0]}: {tissue_stats['index_std_drawn']:.4f} "
      f"({tissue_stats['index_std_expected']:.4f} from the spectrum)")
print(f"Capillary: {vessel['cells']} cells tilted {min(tilts):.0f} to {max(tilts):.0f} degrees; tube haematocrit "
      f"{vessel['haematocrit_grid']:.3f} on the grid ({haematocrit:.3f} from the meshes)")


def mean_spread(values):
    """Mean and standard deviation over the seeds (nan for one seed)."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else float("nan"))


# %% [markdown]
# ### The clear focus

# %%
def fwhm(profile):
    """Width at half the maximum of the lobe that holds the maximum, in um."""
    j = int(np.argmax(profile))
    half = profile[j] / 2
    lo, hi = j, j
    while lo > 0 and profile[lo] > half:
        lo -= 1
    while hi < len(profile) - 1 and profile[hi] > half:
        hi += 1
    left = lo + (half - profile[lo]) / (profile[lo + 1] - profile[lo])
    right = hi - (half - profile[hi]) / (profile[hi - 1] - profile[hi])
    return (right - left) * pitch


focal_clear = np.abs(clear[f"depth_{depth:g}"]) ** 2
clear_focus = {}
for axis, row in (("y", focal_clear[:, j_axis]), ("z", focal_clear[j_axis, :])):
    j = int(np.argmax(row))
    clear_focus[axis] = dict(fwhm=float(fwhm(row)), centre=float(y[j]))
    assert abs(y[j]) < 1.0, f"clear focus {y[j]:+.2f} um off the axis"
    assert abs(clear_focus[axis]["fwhm"] / spot_fwhm - 1) < 0.05, f"clear focus {clear_focus[axis]['fwhm']:.2f} um wide"
peak_row = np.abs(clear["section_xy"][:, j_axis]) ** 2
print(f"Clear focus: FWHM {clear_focus['y']['fwhm']:.2f} x {clear_focus['z']['fwhm']:.2f} um (asked {spot_fwhm:.2f}), "
      f"intensity on the axis peaks {x[int(np.argmax(peak_row[i_surface:])) + i_surface] - x_surface:.1f} um deep")

# %% [markdown]
# ### Check of the tissue: decay of the unscattered beam
# The unscattered part of the tissue field is its projection P on the clear field, on each
# transverse plane and each row of the two axial sections; to first order in d its power falls
# as exp(-depth / mean free path). Fitted to the seed mean below, it comes out 5 to 16 % longer
# than the mean free path set. In one realisation |P|^2 also holds scattered light that lands
# in the beam's profile, with a random phase, so it averages out of |mean over seeds of P|^2.

# %%
def projection(u_t, u_c, axis=None):
    return (u_t * u_c.conj()).sum(axis=axis) / (np.abs(u_c) ** 2).sum(axis=axis)


depths = np.array(plane_depths)
depth_axis = x - x_surface
sections = ("section_xy", "section_xz")
p_planes = np.array([[projection(t[f"depth_{d:g}"], clear[f"depth_{d:g}"]) for d in plane_depths] for t in tissues])
p_sections = {name: np.array([projection(t[name], clear[name], axis=1) for t in tissues]) for name in sections}
unscattered_planes = np.abs(p_planes) ** 2                      # per seed
averaged_planes = np.abs(p_planes.mean(axis=0)) ** 2
averaged_sections = {name: np.abs(p.mean(axis=0)) ** 2 for name, p in p_sections.items()}


def fitted_mfp(z, power):
    inside = (z > 5) & (z < thickness - taper - 5)
    return float(-1 / np.polyfit(z[inside], np.log(power[inside]), 1)[0])


seed_mfp = [fitted_mfp(depths, p2) for p2 in unscattered_planes]
measured_mfp = dict(planes_per_seed=seed_mfp, planes=fitted_mfp(depths, averaged_planes),
                    **{name: fitted_mfp(depth_axis, p) for name, p in averaged_sections.items()})
print(f"Mean free path (asked {mean_free_path:.0f} um) fitted to |mean P|^2 over {len(seeds)} seeds: "
      f"{measured_mfp['planes']:.1f} um on the planes, {measured_mfp['section_xy']:.1f} / "
      f"{measured_mfp['section_xz']:.1f} um on the x-y / x-z sections")
print(f"Fitted to |P|^2 of each seed: {mean_spread(seed_mfp)[0]:.1f} +/- {mean_spread(seed_mfp)[1]:.1f} um")

# %% [markdown]
# ### Power on the transverse planes
# Over the seeds, at the depths shown in the figures: |mean P|^2 against
# exp(-depth / mean free path), the summed intensity relative to the surface plane, and its
# share within ``edge`` of the sides. Light that reaches the sides is absorbed there, so at
# depth the diffuse light is weaker than in tissue of unbounded width; the beam is not
# affected. Every plane, with the clear values, is in ``results.json``.

# %%
at_edge = (np.abs(y) > ny * pitch / 2 - edge)
edge_band = at_edge[:, None] | at_edge[None, :]
planes = {}
print("depth (um)   |mean P|^2   exp(-z/mfp)   intensity sum   share at the sides")
for n, d in enumerate(plane_depths):
    row = dict(unscattered=float(unscattered_planes[:, n].mean()), unscattered_averaged=float(averaged_planes[n]))
    for case, cases in (("clear", [clear]), ("tissue", tissues)):
        sums, shares = [], []
        for fields in cases:
            i2 = np.abs(fields[f"depth_{d:g}"]) ** 2
            sums.append(i2.sum() / (np.abs(fields["depth_0"]) ** 2).sum())
            shares.append(i2[edge_band].sum() / i2.sum())
        row[f"sum_{case}"], row[f"edge_{case}"] = float(np.mean(sums)), float(np.mean(shares))
    planes[d] = row
    if d in shown_depths:
        print(f"{d:10.0f}   {row['unscattered_averaged']:10.3f}   {np.exp(-d / mean_free_path):11.3f}   "
              f"{row['sum_tissue']:13.3f}   {row['edge_tissue']:18.1e}")

# %% [markdown]
# ### The focus in clear tissue, in scattering tissue and on the capillary
# On the focal plane, through the capillary's axis, relative to clear tissue, over the seeds:
# the intensity on the axis and the power inside the clear spot (radius < FWHM).

# %%
radius = np.hypot(y[:, None], y[None, :])
spot = radius < spot_fwhm
focus = {case: dict(on_axis=[], spot_power=[]) for case in ("tissue", "capillary")}
for case, cases in (("tissue", tissues), ("capillary", capillaries)):
    for fields in cases:
        focal = np.abs(fields[f"depth_{depth:g}"]) ** 2
        focus[case]["on_axis"].append(float(focal[j_axis, j_axis] / focal_clear[j_axis, j_axis]))
        focus[case]["spot_power"].append(float(focal[spot].sum() / focal_clear[spot].sum()))
print(f"Focus {depth:.0f} um deep, relative to clear tissue; exp(-depth / mfp) = {np.exp(-depth / mean_free_path):.3f}")
for case, values in focus.items():
    on_axis, spot_power = mean_spread(values["on_axis"]), mean_spread(values["spot_power"])
    print(f"  {case:9s}  on-axis intensity {on_axis[0]:.2f} +/- {on_axis[1]:.2f}, "
          f"spot power {spot_power[0]:.3f} +/- {spot_power[1]:.3f}")

# %% [markdown]
# ### The returning field
# On the return plane the backscattered field is the tissue field minus the clear one. Its
# returned power is its flux over the incident flux, within the domain width. The sample-arm
# fibre collects the reversed incident beam, so the coupled fraction is
# |sum(backscatter * incident)|^2 / (sum |incident|^2)^2. That is one speckle draw per seed and
# varies about as much as its mean; the returned power sums many speckle grains and varies
# much less.
#
# First-order estimates, for scale, with the light attenuated as exp(-path / mfp) both ways:
#
#     coupled fraction = k^2 Phi(2k) sinc^2(k pitch) * integral over depth of exp(-2 depth / mfp) / (pi w^2),
#
# with w the 1/e^2 radius of the clear beam; the returned power is the scattering integral over
# the backward directions that leave through the surface, in all and across the return plane.
# The floor is what remains of the clear field after fitting the incident beam and its surface
# reflection.

# %%
def flux(u):
    """Flux of a field travelling along x in the water, up to a constant."""
    ky = 2 * np.pi * fft.fftfreq(ny, pitch)
    kx = np.sqrt(np.maximum(k_water ** 2 - ky[:, None] ** 2 - ky[None, :] ** 2, 0))
    return float((np.abs(fft.fft2(u)) ** 2 * kx).sum())


def plane_model():
    """Incident beam and its surface reflection on the return plane, up to one complex factor."""
    gap = x_surface - x[i_return]
    incident = carried_back(gap)
    ky = 2 * np.pi * fft.fftfreq(ny, pitch)
    transverse = ky[:, None] ** 2 + ky[None, :] ** 2
    kx_tissue = np.sqrt(k ** 2 - transverse + 0j)
    kx_water = np.sqrt(k_water ** 2 - transverse + 0j)
    r = (kx_water - kx_tissue) / (kx_water + kx_tissue)
    reflected = fft.ifft2(fft.fft2(incident) * r * np.exp(2j * kx_water * gap))
    return incident, reflected


def born_coupled():
    z = np.linspace(0, thickness - taper, 2001)
    w2 = waist ** 2 * (1 + ((z - depth) / rayleigh) ** 2)
    phi_2k = amplitude * spectrum(2 * k, correlation_length) * voxel_response(2 * k)
    return float(k ** 2 * phi_2k * np.trapezoid(np.exp(-2 * z / mean_free_path) / (np.pi * w2), z))


def born_returned():
    """Returned power to first order: all of it through the surface, and the part that crosses the return plane."""
    back = np.cos(theta) < 0
    sin_t, cos_t = np.sin(theta), np.abs(np.cos(theta))
    escapes = back & (sin_t * n_tissue < n_water)
    rate = (1 + 1 / np.where(back, cos_t, 1)) / mean_free_path
    path = (1 - np.exp(-rate * (thickness - taper))) / rate
    sin_w = np.minimum(sin_t * n_tissue / n_water, 0.999)
    offset = (x_surface - x[i_return]) * sin_w / np.sqrt(1 - sin_w ** 2)
    reach = (ny * pitch / 2 / np.maximum(np.abs(np.cos(phi)), np.abs(np.sin(phi))) - offset) * cos_t / np.maximum(sin_t, 1e-12)
    depth_in = np.clip(reach, 0, thickness - taper)
    path_in = (1 - np.exp(-rate * depth_in)) / rate
    weight = amplitude * scattering(correlation_length) * escapes
    return float(over_angles(weight * path)), float(over_angles(weight * path_in))


plane_clear = clear["return"]
incident, reflected = plane_model()
model = incident + reflected
c = np.vdot(model, plane_clear) / np.vdot(model, model)
incident, residual = c * incident, plane_clear - c * model
norm = (np.abs(incident) ** 2).sum() ** 2


def returned(u):
    """Returned power and coupled fraction of a field u on the return plane."""
    return flux(u) / flux(incident), float(np.abs((u * incident).sum()) ** 2 / norm)


backscatter = tissue["return"] - plane_clear
tissue_returns = np.array([returned(t["return"] - plane_clear) for t in tissues])
born_all, born_in = born_returned()
returns = dict(returned=tissue_returns[:, 0].tolist(), coupled=tissue_returns[:, 1].tolist(),
               floor_power=returned(residual)[0], floor_coupled=returned(residual)[1],
               born_coupled=born_coupled(), born_returned=born_all, born_returned_in_plane=born_in)
power, coupled = mean_spread(tissue_returns[:, 0]), mean_spread(tissue_returns[:, 1])
print(f"Returned power {power[0]:.2e} +/- {power[1]:.1e}; first order {born_all:.2e} through the surface, "
      f"{born_in:.2e} across the return plane")
print(f"Coupled fraction {coupled[0]:.1e} +/- {coupled[1]:.1e}; first order {returns['born_coupled']:.1e}")
print(f"Floor: returned power {returns['floor_power']:.0e}, coupled fraction {returns['floor_coupled']:.0e}")

# %% [markdown]
# ### The capillary's signature
# The capillary's own field is the field with the capillary minus the tissue field of the same
# seed. On the return plane: its returned power and coupled fraction, next to those of the
# tissue alone and of the tissue with the capillary, as means over the seeds. On the planes
# through and below the capillary, where the change is its shadow and forward scattering: the
# summed intensity with the capillary over that without, the power of the change over the
# tissue intensity, and the spot power with over without.

# %%
signature = capillary["return"] - tissue["return"]
signature_returns = np.array([returned(v["return"] - t["return"]) for t, v in zip(tissues, capillaries)])
total_returns = np.array([returned(v["return"] - plane_clear) for v in capillaries])
vessel_returns = dict(returned=signature_returns[:, 0].tolist(), coupled=signature_returns[:, 1].tolist(),
                      returned_total=total_returns[:, 0].tolist(), coupled_total=total_returns[:, 1].tolist())
columns = (("tissue - clear", tissue_returns), ("capillary - tissue", signature_returns),
           ("capillary - clear", total_returns))
print(f"over {len(seeds)} seeds          returned power        coupled fraction")
for name, values in columns:
    power, coupled = mean_spread(values[:, 0]), mean_spread(values[:, 1])
    print(f"{name:18s}   {power[0]:.2e} +/- {power[1]:.1e}   {coupled[0]:.1e} +/- {coupled[1]:.1e}")

forward = {}
print("\ndepth (um)   intensity sum capillary / tissue   change / tissue   spot power capillary / tissue")
for d in plane_depths:
    if d < depth - 2 * lumen_diameter:
        continue
    key, values = f"depth_{d:g}", []
    for t, v in zip(tissues, capillaries):
        t2, v2 = np.abs(t[key]) ** 2, np.abs(v[key]) ** 2
        values.append((v2.sum() / t2.sum(), (np.abs(v[key] - t[key]) ** 2).sum() / t2.sum(),
                       v2[spot].sum() / t2[spot].sum()))
    forward[d] = dict(zip(("sum", "change", "spot"), map(float, np.mean(values, axis=0))))
    if d in vessel_depths or d == max(plane_depths):
        print(f"{d:10.0f}   {forward[d]['sum']:32.3f}   {forward[d]['change']:15.3f}   {forward[d]['spot']:29.3f}")

# %% [markdown]
# ### Solve record and results
# Per-seed and per-plane values are written to ``results.json``. Iterations and residuals come
# from each solve's saved record, also when its fields were loaded rather than solved.

# %%
(OUTPUT_DIR / "results.json").write_text(json.dumps(dict(
    wavelength=wavelength, n_water=n_water, n_tissue=n_tissue, spot_fwhm=spot_fwhm, depth=depth,
    mean_free_path=mean_free_path, anisotropy=anisotropy, exponent=exponent, pitch=pitch, seeds=list(seeds),
    grid=[nx, ny, nz], voxels=voxels, tissue=tissue_stats, vessel=vessel, clear_focus=clear_focus,
    measured_mean_free_path=measured_mfp, planes={f"{d:g}": r for d, r in planes.items()}, focus=focus,
    returns=returns, vessel_returns=vessel_returns, forward={f"{d:g}": r for d, r in forward.items()},
    solves=[record for _, record in runs.values()]), indent=1))

for label, (_, record) in runs.items():
    print(f"{label:17s} {record['iterations']:4d} iterations, residual {record['residual']:.1e}")

# %% [markdown]
# ### Figures
# All but the decay of the unscattered beam show the first seed.

# %%
# Tissue index over 20 um squares: below the surface through the axis, and across the beam.
side = int(round(20.0 / pitch))
lateral = slice(j_axis - side // 2, j_axis + side // 2)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
for ax, image, title, ylabel in (
        (axes[0], np.load(index_files["section"])[:side, lateral], "x-y section below the surface", "depth (um)"),
        (axes[1], np.load(index_files["plane"])[lateral, lateral], f"plane {shown_depths[1]:g} um deep", "y (um)")):
    im = ax.imshow(image, extent=[-10, 10, 20, 0] if ylabel == "depth (um)" else [-10, 10, 10, -10], cmap="RdBu_r")
    ax.set_title(title)
    ax.set_xlabel("y (um)" if ylabel == "depth (um)" else "z (um)")
    ax.set_ylabel(ylabel)
fig.colorbar(im, ax=axes, shrink=0.8, label="index")
fig.suptitle(f"Tissue index, seed {seeds[0]}, l = {correlation_length:.2f} um, m = {exponent}")
fig.savefig(OUTPUT_DIR / "tissue_index.png", dpi=200)

# Index of the capillary and its cells: along the tube through its axis, seen from the side and from above, and
# across it through the cell nearest the beam axis.
depths_v = [x[i_vessel.stop - 1] + pitch / 2 - x_surface, x[i_vessel.start] - pitch / 2 - x_surface]
ys_v, zs_v = [y[j_vessel.stop - 1] + pitch / 2, y[j_vessel.start] - pitch / 2], [y[0] - pitch / 2, y[-1] + pitch / 2]
fig, axes = plt.subplot_mosaic([["along", "across"], ["above", "across"]], figsize=(3 + 0.19 * nz * pitch, 6),
                               constrained_layout=True, width_ratios=[3, 1])
for name, extent, title, ylabel in (
        ("along", zs_v + depths_v, "side view, through the axis", "depth below the surface (um)"),
        ("above", zs_v + ys_v, "from above, through the axis", "y (um)"),
        ("across", ys_v[::-1] + depths_v, f"across, z = {vessel['z_across']:+.2f} um", "depth below the surface (um)")):
    im = axes[name].imshow(np.load(vessel_index_files[name]), extent=extent, cmap="viridis", vmin=n_water,
                           vmax=n_tissue + 0.05)
    axes[name].set(title=title, xlabel="y (um)" if name == "across" else "z (um)", ylabel=ylabel)
fig.colorbar(im, ax=list(axes.values()), shrink=0.8, label="index")
fig.suptitle(f"Capillary, lumen {lumen_diameter:g} um, {vessel['cells']} red cell{'s' * (vessel['cells'] != 1)}, "
             f"tube haematocrit {vessel['haematocrit_grid']:.2f}; tissue seed {seeds[0]}")
fig.savefig(OUTPUT_DIR / "capillary_index.png", dpi=200)

# Intensity sections through the axis, clear, scattering and with the capillary.
extent = [y[0], y[-1], x[-1] - x_surface, x[0] - x_surface]
top = (np.abs(clear["section_xy"]) ** 2).max()
cases = [(clear, "clear"), (tissue, "tissue"), (capillary, "capillary")]
fig, axes = plt.subplots(1, 6, figsize=(19, 8.2), constrained_layout=True)
for i, (fields, label) in enumerate(cases * 2):
    ax, name = axes[i], ("section_xy", "section_xz")[i // 3]
    im = ax.imshow(np.abs(fields[name]) ** 2 / top, extent=extent, cmap="inferno",
                   norm=colors.LogNorm(vmin=1e-4, vmax=1), aspect="equal")
    ax.axhline(0, color="cyan", lw=0.8, ls="--")
    ax.axhline(depth, color="w", lw=0.5, ls=":")
    ax.set_title(f"{label}, x-{name[-1]} section")
    ax.set_xlabel(f"{name[-1]} (um)")
    ax.set_ylabel("depth below the surface (um)")
fig.colorbar(im, ax=axes, shrink=0.6, label="intensity / clear-tissue maximum")
fig.savefig(OUTPUT_DIR / "intensity_sections.png", dpi=200)

# The capillary's change of the field on the two sections, around and below it. The x-y section is the plane
# z = 0, which cuts the tube across: its wall is drawn there. The x-z section, the plane y = 0, does not follow the
# tube as it winds sideways.
rows = slice(plane_index(depth - 3 * lumen_diameter), nx)
zoom = [y[0], y[-1], x[rows][-1] - x_surface, x[rows][0] - x_surface]
wall = axis_distance(x[rows, None], y[None, :], 0.0)
fig, axes = plt.subplots(1, 6, figsize=(19, 3.9), constrained_layout=True)
for col, name in enumerate(sections):
    for row, (image, label) in enumerate(((np.abs(tissue[name]) ** 2, "tissue"),
                                          (np.abs(capillary[name]) ** 2, "capillary"),
                                          (np.abs(capillary[name] - tissue[name]) ** 2, "capillary - tissue"))):
        ax = axes[3 * col + row]
        im = ax.imshow(image[rows] / top, extent=zoom, cmap="inferno", norm=colors.LogNorm(vmin=1e-4, vmax=1),
                       aspect="equal")
        if name == "section_xy":
            ax.contour(y, x[rows] - x_surface, wall, levels=[lumen_radius], colors="cyan", linewidths=0.6)
        ax.set_title(f"{label}, x-{name[-1]}")
        ax.set_xlabel(f"{name[-1]} (um)")
        ax.set_ylabel("depth below the surface (um)")
fig.colorbar(im, ax=axes, shrink=0.8, label="intensity / clear-tissue maximum")
fig.savefig(OUTPUT_DIR / "capillary_sections.png", dpi=200)

# Transverse planes scaled to the clear peak on each: at four depths, and above, through and below the capillary.
lateral_extent = [y[0], y[-1], y[-1], y[0]]
for shown, rows_, file in ((shown_depths, cases, "transverse_planes.png"),
                           (sorted({*vessel_depths, max(plane_depths)}), cases[1:] + [(None, "capillary - tissue")],
                            "capillary_planes.png")):
    fig, axes = plt.subplots(len(rows_), len(shown), figsize=(3.5 * len(shown), 3.6 * len(rows_)),
                             constrained_layout=True, squeeze=False)
    for col, d in enumerate(shown):
        key = f"depth_{d:g}"
        plane_top = (np.abs(clear[key]) ** 2).max()
        for row, (fields, label) in enumerate(rows_):
            image = np.abs(capillary[key] - tissue[key] if fields is None else fields[key]) ** 2
            ax = axes[row, col]
            im = ax.imshow(image / plane_top, extent=lateral_extent, cmap="inferno",
                           norm=colors.LogNorm(vmin=1e-4, vmax=1))
            ax.set_title(f"{label}, {d:g} um deep")
            ax.set_xlabel("z (um)")
            ax.set_ylabel("y (um)")
    fig.colorbar(im, ax=axes, shrink=0.6, label="intensity / clear peak on the plane")
    fig.savefig(OUTPUT_DIR / file, dpi=200)

# Profiles through the axis on the focal plane.
fig, ax = plt.subplots(figsize=(6.5, 4))
peak = focal_clear.max()
focal_tissue = np.abs(tissue[f"depth_{depth:g}"]) ** 2
focal_capillary = np.abs(capillary[f"depth_{depth:g}"]) ** 2
ax.semilogy(y, focal_clear[:, j_axis] / peak, "k", lw=1.5, label="clear, along y")
ax.semilogy(y, focal_clear[j_axis, :] / peak, "--", color="0.6", lw=1, label="clear, along z")
ax.semilogy(y, focal_tissue[:, j_axis] / peak, "C3", lw=0.8, label="tissue, along y")
ax.semilogy(y, focal_tissue[j_axis, :] / peak, "C0", lw=0.8, label="tissue, along z")
ax.semilogy(y, focal_capillary[:, j_axis] / peak, "C1", lw=0.8, label="capillary, along y (across it)")
ax.semilogy(y, focal_capillary[j_axis, :] / peak, "C2", lw=0.8, label="capillary, along z (along it)")
ax.set_ylim(1e-4, 2)
ax.set_xlabel("y or z (um)")
ax.set_ylabel("intensity / clear-tissue peak")
ax.set_title(f"Focal plane, {depth:g} um deep, seed {seeds[0]}")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "focal_profiles.png", dpi=200)

# Decay of the unscattered beam: |mean over the seeds of P|^2, and |P|^2 of the first seed on the planes.
fig, ax = plt.subplots(figsize=(6.5, 4.2))
inside = depth_axis > 0
for name, p2 in averaged_sections.items():
    ax.semilogy(depth_axis[inside], p2[inside], lw=0.7, label=f"x-{name[-1]} section, seed mean: {measured_mfp[name]:.0f} um")
ax.semilogy(depths, averaged_planes, "ko", ms=4, label=f"transverse planes, seed mean: {measured_mfp['planes']:.0f} um")
ax.semilogy(depths, unscattered_planes[0], "o", mfc="none", mec="0.5", ms=4,
            label=f"transverse planes, seed {seeds[0]} alone: {seed_mfp[0]:.0f} um")
ax.semilogy(depth_axis[inside], np.exp(-depth_axis[inside] / mean_free_path), "k--",
            label=f"exp(-depth / {mean_free_path:.0f} um)")
ax.axvspan(thickness - taper, thickness, color="0.85")
ax.set_xlabel("depth below the surface (um)")
ax.set_ylabel("unscattered power")
ax.set_ylim(0.1, 1.2)
ax.legend(fontsize=7, title=f"fitted mean free path, {len(seeds)} seeds", title_fontsize=7)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "unscattered_decay.png", dpi=200)

# Returned field on the return plane and its angular spectrum, each in dB of its own maximum: from the tissue, and
# from the capillary alone.
pad = 4 * ny
ky = fft.fftshift(2 * np.pi * fft.fftfreq(pad, pitch)) / k_water
propagating = ky[:, None] ** 2 + ky[None, :] ** 2 < 1
cosine = np.sqrt(np.where(propagating, 1 - ky[:, None] ** 2 - ky[None, :] ** 2, 0))


def angular(u):
    """Power per unit area of direction cosines in the water."""
    return np.where(propagating, np.abs(fft.fftshift(fft.fft2(u, s=(pad, pad)))) ** 2 * cosine, np.nan)


def db(power, reference):
    return 10 * np.log10(power / reference + 1e-30)


gap = x_surface - x[i_return]
incident_peak, spectrum_incident = np.abs(incident).max() ** 2, angular(incident)
for u, title, file in ((backscatter, "returned field (tissue - clear)", "return_plane.png"),
                       (signature, "capillary signature (capillary - tissue)", "capillary_return_plane.png")):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for ax, power, name in ((axes[0], np.abs(incident) ** 2, "incident beam"),
                            (axes[1], np.abs(u) ** 2, f"{title}, seed {seeds[0]}, {gap:.1f} um above the surface\n"
                                                      f"maximum {db(np.abs(u).max() ** 2, incident_peak):.0f} dB "
                                                      f"of the incident peak")):
        im = ax.imshow(db(power, power.max()), extent=lateral_extent, cmap="magma", vmin=-40, vmax=0)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("z (um)")
        ax.set_ylabel("y (um)")
    fig.colorbar(im, ax=axes[:2], shrink=0.8, label="intensity (dB of the panel's maximum)")
    spectrum_u = angular(u)
    im = axes[2].imshow(db(spectrum_u, np.nanmax(spectrum_u)), extent=[ky[0], ky[-1], ky[-1], ky[0]],
                        cmap="viridis", vmin=-40, vmax=0)
    axes[2].set_xlim(-1.02, 1.02)
    axes[2].set_ylim(1.02, -1.02)
    axes[2].set_title(f"{title.split(' (')[0]}, angular spectrum\nmaximum "
                      f"{db(np.nanmax(spectrum_u), np.nanmax(spectrum_incident)):.0f} dB of the incident beam's",
                      fontsize=10)
    axes[2].set_xlabel("direction cosine along z")
    axes[2].set_ylabel("direction cosine along y")
    fig.colorbar(im, ax=axes[2], shrink=0.8, label="dB of its maximum")
    fig.savefig(OUTPUT_DIR / file, dpi=200)
print(f"Figures and results.json in {OUTPUT_DIR.relative_to(ROOT).as_posix()}")

# %% [markdown]
# ### References
# 1. J. M. Schmitt and G. Kumar, "Turbulent nature of refractive-index variations in biological
#    tissue", Opt. Lett. 21, 1310 (1996). [doi:10.1364/OL.21.001310](https://doi.org/10.1364/OL.21.001310)
# 2. J. D. Rogers, A. J. Radosevich, J. Yi and V. Backman, "Modeling light scattering in tissue as
#    continuous random media using a versatile refractive index correlation function", IEEE J. Sel.
#    Top. Quantum Electron. 20, 7000514 (2014).
#    [doi:10.1109/JSTQE.2013.2280999](https://doi.org/10.1109/JSTQE.2013.2280999)
# 3. P. Gong, M. Almasian, G. van Soest, D. M. de Bruin, T. G. van Leeuwen, D. D. Sampson and
#    D. J. Faber, "Parametric imaging of attenuation by optical coherence tomography: review of
#    models, methods, and clinical translation", J. Biomed. Opt. 25, 040901 (2020).
#    [doi:10.1117/1.JBO.25.4.040901](https://doi.org/10.1117/1.JBO.25.4.040901)
# 4. S. L. Jacques, "Optical properties of biological tissues: a review", Phys. Med. Biol. 58,
#    R37 (2013). [doi:10.1088/0031-9155/58/11/R37](https://doi.org/10.1088/0031-9155/58/11/R37)
# 5. H. Ding, J. Q. Lu, W. A. Wooden, P. J. Kragel and X.-H. Hu, "Refractive indices of human skin
#    tissues at eight wavelengths and estimated dispersion relations between 300 and 1600 nm",
#    Phys. Med. Biol. 51, 1479 (2006). [doi:10.1088/0031-9155/51/6/008](https://doi.org/10.1088/0031-9155/51/6/008)
# 6. P. R. T. Munro, "Three-dimensional full wave model of image formation in optical coherence
#    tomography", Opt. Express 24, 27016 (2016). [doi:10.1364/OE.24.027016](https://doi.org/10.1364/OE.24.027016)
# 7. E. Evans and Y.-C. Fung, "Improved measurements of the erythrocyte geometry", Microvasc. Res.
#    4, 335 (1972). [doi:10.1016/0026-2862(72)90069-6](https://doi.org/10.1016/0026-2862(72)90069-6)
# 8. J. Gienger, K. Smuda, R. Müller, M. Bär and J. Neukammer, "Refractive index of human red blood
#    cells between 290 nm and 1100 nm determined by optical extinction measurements", Sci. Rep. 9,
#    4623 (2019). [doi:10.1038/s41598-019-38767-5](https://doi.org/10.1038/s41598-019-38767-5)

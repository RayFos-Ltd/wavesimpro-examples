# WaveSimPro examples

Advanced examples for [WaveSimPro](https://www.rayfos.com/wavesimpro), the cloud wave-simulation
service: realistic, wavelength-scale devices solved with the full-vector Maxwell or scalar
Helmholtz equations through the [`wavesimpro`](https://pypi.org/project/wavesimpro/) client.
Start with the [`wavesimpro-starter-kit`](https://github.com/RayFos-Ltd/wavesimpro-starter-kit)
if you have not run a simulation yet; the helpers it installs (`wsutils`) are used here too.

Each example is a folder holding its script, the notebook executed from it and any data it
needs. The `.py` file is the source (Jupytext percent format: it runs as a plain script and
opens as a notebook); the `.ipynb` is that script executed, with its figures. To edit or add
an example, see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Getting started
For an account and API key, see the
[starter kit's README](https://github.com/RayFos-Ltd/wavesimpro-starter-kit).
```bash
pip install -e .[notebooks]   # from the repository root: wavesimpro, wsutils, Jupytext, Jupyter
python -m wavesimpro setup    # once
python free_space_imaging/mx_metalens_2d/mx_metalens_2d.py
```
Each run appears in Studio ([studio.rayfos.com](https://studio.rayfos.com)) under the example's
name, and its figures and saved fields go to `output/<name>/` at the repository root, whichever
folder you run from.

The examples use two call styles: `simulate(...)` takes NumPy arrays (the same call as the
open-source `wavesim` package), and `Setup`/`submit` describes the device with primitives,
mode sources and sub-pixel averaging where the feature needs the service.

## Examples
Grid is the largest solve of an example, in millions of voxels including the absorbing
boundaries.

### Scattering & biomedical optics
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Example | Equation | Grid (Mvoxel) | What it shows |
|---|---|---|---:|---|
| <a href="scattering/hmhz_random_microspheres"><img src="thumbnails/hmhz_random_microspheres.jpg" width="240"></a> | [`hmhz_random_microspheres`](scattering/hmhz_random_microspheres) | Helmholtz 3-D | 16.6 | A plane wave through a slab of randomly packed microspheres develops volumetric speckle from multiple coherent scattering. |
| <a href="scattering/hmhz_random_microspheres_opaque"><img src="thumbnails/hmhz_random_microspheres_opaque.png" width="240"></a> | [`hmhz_random_microspheres_opaque`](scattering/hmhz_random_microspheres_opaque) | Helmholtz 3-D | 177 | The opaque, diffusive regime: speckle contrast and grain size, with a convergence plot. |
| <a href="scattering/mx_buried_ellipsoid"><img src="thumbnails/mx_buried_ellipsoid.png" width="240"></a> | [`mx_buried_ellipsoid`](scattering/mx_buried_ellipsoid) | Maxwell 3-D | 13.4 | An ellipsoidal inclusion buried in a dielectric slab, lit obliquely in TE and TM: the field scattered by the inclusion alone (sample minus reference run), side and top cuts, and the angular spectrum of the light scattered back out of the surface. |
| <a href="scattering/mx_rough_mirror"><img src="thumbnails/mx_rough_mirror.png" width="240"></a> | [`mx_rough_mirror`](scattering/mx_rough_mirror) | Maxwell 3-D | 55.2 | A metal mirror with a random, non-periodic rough surface, lit obliquely in TE and TM: specular spot against diffuse halo in the reflected angular spectrum, flat reflectance against Fresnel, specular share against the Kirchhoff estimate. |
| <a href="biomedical/hmhz_oct_beam_tissue_3d"><img src="thumbnails/hmhz_oct_beam_tissue_3d.png" width="240"></a> | [`hmhz_oct_beam_tissue_3d`](biomedical/hmhz_oct_beam_tissue_3d) | Helmholtz 3-D | 330 | An OCT sample-arm beam at 1300 nm focused 150 μm deep into dermis, modelled as a power-law random index: the focus against clear tissue, the decay of the unscattered beam against the mean free path, and the light returned to the fibre over four tissue realisations against first-order estimates. |
| <a href="biomedical/hmhz_oct_beam_capillary_3d"><img src="thumbnails/hmhz_oct_beam_capillary_3d.png" width="240"></a> | [`hmhz_oct_beam_capillary_3d`](biomedical/hmhz_oct_beam_capillary_3d) | Helmholtz 3-D | 330 | The same beam focused onto a dermal capillary with red blood cells in single file, the cells drawn from a mesh with sub-pixel averaging: the capillary's backscattered signature and its shadow on the forward field, over four tissue realisations. |

### Image sensors & semiconductor inspection
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Example | Equation | Grid (Mvoxel) | What it shows |
|---|---|---|---:|---|
| <a href="image_sensors/mx_ipa_light_trapping"><img src="thumbnails/mx_ipa_light_trapping.png" width="240"></a> | [`mx_ipa_light_trapping`](image_sensors/mx_ipa_light_trapping) | Maxwell 3-D | 2.6 | Inverted-pyramid light trapping in a CMOS image-sensor surface (Yokogawa et al., *Sci. Rep.* 7:3832): one periodic cell, NIR absorption enhancement against a flat surface. |
| <a href="image_sensors/mx_ipa_pixel"><img src="thumbnails/mx_ipa_pixel.png" width="240"></a> | [`mx_ipa_pixel`](image_sensors/mx_ipa_pixel) | Maxwell 3-D | 176 | The full back-illuminated pixel (microlens, inverted pyramids, deep-trench isolation): sensitivity of three surfaces, and optical crosstalk with only the centre pixel lit. |
| <a href="free_space_imaging/mx_microlens"><img src="thumbnails/mx_microlens.jpg" width="240"></a> | [`mx_microlens`](free_space_imaging/mx_microlens) | Maxwell 2-D | 0.10 | A CMOS sensor microlens a few wavelengths across: focus, angular response over a chief-ray-angle sweep, crosstalk into neighbouring pixels. |
| <a href="inspection/mx_nand_defects"><img src="thumbnails/mx_nand_defects.png" width="240"></a> | [`mx_nand_defects`](inspection/mx_nand_defects) | Maxwell 3-D | 34.6 | A 3D-NAND stack (tungsten/oxide layers, conical plug holes) with a buried tungsten bridge at four depths, a void and tungsten residue: bright-field difference images through an NA 0.9 objective, and the defect signal against depth. |

### Integrated photonics & photonic crystals
The photonics examples launch the guides' own modes with the engine's full-vector mode source,
which the service solves from the device's cross-section (as does the few-mode fiber below).

| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Example | Equation | Grid (Mvoxel) | What it shows |
|---|---|---|---:|---|
| <a href="photonics/mx_grating_coupler"><img src="thumbnails/mx_grating_coupler.png" width="240"></a> | [`mx_grating_coupler`](photonics/mx_grating_coupler) | Maxwell 3-D | 334 | A fibre-to-chip grating coupler on 220 nm SOI, launched with the guide's own fundamental mode, solved and driven by the engine; the device is drawn as boxes, sub-pixel averaged by the service, and the run measures the angle of the emitted beam. |
| <a href="photonics/mx_mmi_splitter"><img src="thumbnails/mx_mmi_splitter.png" width="240"></a> | [`mx_mmi_splitter`](photonics/mx_mmi_splitter) | Maxwell 3-D | 54.0 | A 1×2 multimode-interference splitter launched with the access guide's own mode: section length and output positions as design inputs, the self-imaging split read from the full-wave field. |
| <a href="photonics/mx_inverse_designed_splitter"><img src="thumbnails/mx_inverse_designed_splitter.png" width="240"></a> | [`mx_inverse_designed_splitter`](photonics/mx_inverse_designed_splitter) | Maxwell 3-D | 174 | A 2.6 μm silicon 1×2 splitter found by inverse design to tolerate fabrication errors: six finished designs and how they evolved from noise, then the median one simulated as drawn and with every edge 12.5 nm in and out, its transmission read by a mode port. |
| <a href="photonics/mx_directional_coupler"><img src="thumbnails/mx_directional_coupler.png" width="240"></a> | [`mx_directional_coupler`](photonics/mx_directional_coupler) | Maxwell 3-D | 37.2 | Two side-by-side SOI guides exchange power by supermode beating; laid out for a design coupling length and launched as the engine's two supermodes, whose solved indices predict the coupling length the run then measures from the field. |
| <a href="photonics/mx_sbend_coupler"><img src="thumbnails/mx_sbend_coupler.png" width="240"></a> | [`mx_sbend_coupler`](photonics/mx_sbend_coupler) | Maxwell 3-D | 122.1 (interior, without the boundaries) | A directional coupler as laid out on a chip, with the strip, gap and port spacing of the SiEPIC EBeam standard coupler: two SOI strips brought to a 200 nm gap and apart again by S-bends whose curvature is zero at both ends, read from a GDS layout with sub-pixel averaging; mode ports give the through and cross power, the loss and the supermode indices, all modes solved by the engine's finite-difference solver. |
| <a href="photonic_crystals/mx_photonic_crystal"><img src="thumbnails/mx_photonic_crystal.png" width="240"></a> | [`mx_photonic_crystal`](photonic_crystals/mx_photonic_crystal) | Maxwell 2-D | 1.2 | A finite square lattice of rods swept in wavelength reveals the photonic bandgap; true transmittance. |
| <a href="photonic_crystals/mx_pc_waveguide_bend"><img src="thumbnails/mx_pc_waveguide_bend.jpg" width="240"></a> | [`mx_pc_waveguide_bend`](photonic_crystals/mx_pc_waveguide_bend) | Maxwell 2-D | 1.0 | A line defect guides light around a sharp 90° bend, confined by the bandgap. |

### Fibers
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Example | Equation | Grid (Mvoxel) | What it shows |
|---|---|---|---:|---|
| <a href="fibers/mx_fewmode_fiber"><img src="thumbnails/mx_fewmode_fiber.png" width="240"></a> | [`mx_fewmode_fiber`](fibers/mx_fewmode_fiber) | Maxwell 3-D | 74.3 | A step-index fiber guiding LP01 and LP11 only, launched with its own modes and followed for 350 μm: LP01 alone keeps its profile and its phase advance returns the solved effective index; LP01 and LP11 together beat, the length predicted from the two solved indices against the one measured from the field; a thinner single-mode fiber butt-joined with a lateral offset splits its light between the two modes, the shares read from the field after the joint. |

### Free space & imaging
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Example | Equation | Grid (Mvoxel) | What it shows |
|---|---|---|---:|---|
| <a href="free_space_imaging/mx_metalens"><img src="thumbnails/mx_metalens.png" width="240"></a> | [`mx_metalens`](free_space_imaging/mx_metalens) | Maxwell 3-D | 347 | A flat, wavelength-thin lens (blazed surface-relief kinoform) focuses a plane wave to a diffraction-limited Airy spot; focal cone, spot size and NA. |
| <a href="free_space_imaging/mx_metalens_large_aperture"><img src="thumbnails/mx_metalens_large_aperture.png" width="240"></a> | [`mx_metalens_large_aperture`](free_space_imaging/mx_metalens_large_aperture) | Maxwell 3-D | 216 | A 32 μm amorphous-silicon pillar metalens for the near infrared, solved whole with no periodic boundaries: pillars given as one GDS layer with sub-pixel averaging, their phase library calibrated from unit-cell solves, the exit field carried to the focus by the angular spectrum, spot against the diffraction limit and focusing efficiency. Scales to 100 μm apertures. |
| <a href="free_space_imaging/mx_metalens_2d"><img src="thumbnails/mx_metalens_2d.png" width="240"></a> | [`mx_metalens_2d`](free_space_imaging/mx_metalens_2d) | Maxwell 2-D | 0.52 | A 2-D cross-section of the flat lens: the smallest example of a metalens focus. |
| <a href="free_space_imaging/hmhz_hologram_cgh"><img src="thumbnails/hmhz_hologram_cgh.jpg" width="240"></a> | [`hmhz_hologram_cgh`](free_space_imaging/hmhz_hologram_cgh) | Helmholtz 3-D | 392 | A Gerchberg–Saxton kinoform reconstructs an image in mid-air by diffraction; rigorous full-wave result against the thin-screen Fourier prediction. |
| <a href="free_space_imaging/hmhz_bessel_vortex"><img src="thumbnails/hmhz_bessel_vortex.png" width="240"></a> | [`hmhz_bessel_vortex`](free_space_imaging/hmhz_bessel_vortex) | Helmholtz 3-D | 27.7 | A Bessel beam over ~100 wavelengths: non-diffracting core, self-healing past an obstacle, and an optical vortex. |

### Techniques
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Example | Equation | Grid (Mvoxel) | What it shows |
|---|---|---|---:|---|
| <a href="techniques/hmhz_pulse2d"><img src="thumbnails/hmhz_pulse2d.png" width="240"></a> | [`hmhz_pulse2d`](techniques/hmhz_pulse2d) | Helmholtz 2-D | 0.019 | Time-domain pulse propagation from a frequency sweep: CW solves across a Gaussian spectrum, stacked and inverse-Fourier-transformed into an animation. |

## Which example shows what
| Feature | Examples |
|---|---|
| Monitors | `mx_fewmode_fiber`, `mx_metalens`, `mx_metalens_large_aperture`, `mx_ipa_light_trapping`, `mx_ipa_pixel`, `mx_nand_defects`, `mx_directional_coupler`, `mx_grating_coupler`, `mx_mmi_splitter`, `mx_inverse_designed_splitter`, `mx_sbend_coupler`, `mx_buried_ellipsoid`, `mx_rough_mirror`, `hmhz_oct_beam_tissue_3d`, `hmhz_oct_beam_capillary_3d` |
| Per-axis (anisotropic) voxel sizes | `mx_directional_coupler`, `mx_mmi_splitter`, `mx_inverse_designed_splitter`, `mx_sbend_coupler` |
| Sub-pixel averaging on the service | `mx_grating_coupler`, `mx_buried_ellipsoid`, `mx_fewmode_fiber`, `mx_metalens_large_aperture`, `mx_sbend_coupler`, `hmhz_oct_beam_capillary_3d` |
| Mode sources | `mx_fewmode_fiber`, `mx_directional_coupler`, `mx_grating_coupler`, `mx_mmi_splitter`, `mx_inverse_designed_splitter`, `mx_sbend_coupler` |
| Mode ports (`ModePort`) | `mx_mmi_splitter`, `mx_inverse_designed_splitter`, `mx_sbend_coupler` |
| Primitives (`Box`, `Ellipsoid`) | `mx_directional_coupler`, `mx_grating_coupler`, `mx_mmi_splitter`, `mx_inverse_designed_splitter`, `mx_buried_ellipsoid`, `mx_metalens_large_aperture` |
| GDSII layout (`Gds`) | `mx_metalens_large_aperture`, `mx_sbend_coupler` |
| STL mesh (`Stl`) | `hmhz_oct_beam_capillary_3d` |

## Size
Solves is the number of solves an example submits; grid and memory are for its largest solve,
the grid in millions of voxels including the absorbing boundaries, the memory as the service
estimates it.

| Example | Solves | Grid (Mvoxel) | Memory (GB) |
|---|---:|---:|---:|
| `hmhz_random_microspheres` | 1 | 16.6 | 0.37 |
| `hmhz_random_microspheres_opaque` | 1 | 177 | 3.96 |
| `mx_buried_ellipsoid` | 4 | 13.4 | 0.70 |
| `mx_rough_mirror` | 6 | 55.2 | 2.88 |
| `hmhz_oct_beam_tissue_3d` | 5 | 330 | 10.0 |
| `hmhz_oct_beam_capillary_3d` | 9 | 330 | 10.0 |
| `mx_ipa_light_trapping` | 4 | 2.6 | 0.14 |
| `mx_ipa_pixel` | 7 | 176 | 13.1 |
| `mx_microlens` | 4 | 0.10 | 0.005 |
| `mx_nand_defects` | 8 | 34.6 | 1.80 |
| `mx_grating_coupler` | 1 | 334 | 17.4 |
| `mx_mmi_splitter` | 1 | 54.0 | 4.02 |
| `mx_inverse_designed_splitter` | 3 | 174 | 9.07 |
| `mx_directional_coupler` | 1 | 37.2 | 1.94 |
| `mx_sbend_coupler` | 1 | 122.1 (interior, without the boundaries) | 13.28 |
| `mx_photonic_crystal` | 18 | 1.2 | 0.06 |
| `mx_pc_waveguide_bend` | 1 | 1.0 | 0.05 |
| `mx_fewmode_fiber` | 5 | 74.3 | 3.87 |
| `mx_metalens` | 1 | 347 | 18.1 |
| `mx_metalens_large_aperture` | 24 | 216 | 11.3 |
| `mx_metalens_2d` | 1 | 0.52 | 0.03 |
| `hmhz_hologram_cgh` | 1 | 392 | 11.7 |
| `hmhz_bessel_vortex` | 4 | 27.7 | 0.62 |
| `hmhz_pulse2d` | 23 | 0.019 | 0.0004 |

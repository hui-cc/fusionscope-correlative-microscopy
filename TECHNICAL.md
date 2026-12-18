# Technical reference

[Project overview](README.md) · [Three-case walkthrough](notebooks/material_characterization.ipynb) · [General workflow](notebooks/general_workflow.ipynb)

## Data setup and reproduction

All five notebooks include saved outputs. If the GitHub preview fails, download the repository and open the notebooks in Jupyter. Reading the results requires no instrument software or raw files.

Use Python 3.10 and [uv](https://docs.astral.sh/uv/). From the repository root run

```powershell
uv sync --locked
uv run pytest -q
uv run ruff check
uv run jupyter lab
```

The walkthrough reads the six figures saved in the material reports. A test checks them against the originals. Synthetic tests run without the sample archives. Integration tests skip missing data. For full reproduction, extract the **Quantum Design USA FusionScope challenge 1.22** exports into the following directories, retaining each package's original subfolders, JSON sidecars and filenames.

| Folder | Supplied archive contents |
|---|---|
| `data/raw/brass/` | FusionScope_Hackathon_Brass_Dataset_20261202 |
| `data/raw/polymer/` | FusionScope_Hackathon_Polymer_Dataset_20261202 |
| `data/raw/wire/` | Wire_Dataset |

Raw instrument exports are supplied separately by the challenge organizers and are excluded from this public snapshot. The notebooks contain the figures, quantitative results and analysis code. Run one report with its corresponding dataset, or refresh all five with the full set. Refresh the walkthrough last.

```powershell
uv run python scripts/render_submission.py brass_report
uv run python scripts/render_submission.py polymer_report
uv run python scripts/render_submission.py wire_report
uv run python scripts/render_submission.py general_workflow
uv run python scripts/render_submission.py material_characterization
```

## How the code works

- [Loading](src/corr_microscopy/io.py) pairs channels with metadata and exposes physical geometry and valid support.
- [Registration](src/corr_microscopy/registration.py) compares stage placement, saved transforms and image-based refinements. A rejected match remains unresolved.
- [Reconstruction](src/corr_microscopy/reconstruction.py) separates four-quadrant contrast, integrates slopes and evaluates optional ridge calibration with spatial holdout. The [benchmark script](scripts/benchmark_reconstruction.py) evaluates field-wide prediction separately from the brass report’s local feature comparison.
- [Material measurements](src/corr_microscopy/characterization.py) and [polymer comparisons](src/corr_microscopy/polymer.py) define local reference regions and test sensitivity. The report notebooks contain the remaining analysis and plots.
- [Candidate detection](src/corr_microscopy/detection.py) ranks contrast excursions for exploratory screening. [Planning](src/corr_microscopy/planner.py) checks measurement coverage. The case recommendations use scientific interpretation and are not autonomous stage commands.

## Loading a sample

The following examples run in order from the repository root.

```python
from pathlib import Path
from corr_microscopy.io import load_sample

sample = load_sample("brass", Path("data/raw"))
print(sample.inventory_summary())
se = sample["sem_secondary_electron"]
image = se.data  # Lazy, read-only; original intensities and NaNs preserved.
print(se.shape, se.dtype, se.units, se.geometry.pixel_size_um)
cube = sample.spectral_cubes[0]
spectrum = cube.data[45, 45, :]  # y, x, energy
energy = cube.energy_eV
```

`Sample` provides `se`, `bsd_quadrants` (NE/NW/SE/SW),
`bsd_reconstructions`, `afm_topography`, `afm_phase`, `eds_maps` (by element),
`spectral_cubes`, `overlap_masks`, and `aligned_maps`. Each accessor retains all
scan areas and saved processing variants; it does not choose an arbitrary scan.
Use `sample.select("bsd_quadrant", area="fine_area")` or a full relative key such
as `sample["fine_area/SEM_BSD_AFM/afm_topography_retrace"]` for polymer. Wire
areas are `20um`, `60um`, and `700um`. Wire has no BSD exports or spectral cube.

TIFF/NumPy variants are grouped into one logical channel with both paths in
`channel.files`. NPY is preferred. Each channel records `metadata_path` and
`metadata_source` (`direct` or `shared`). Eight exports lack same-stem JSON:
brass cube, cumulative spectrum and energy vectors use the spectral/point
sidecars; polymer rate/time arrays share the cube acquisition sidecar. Unknown
auxiliary units remain `None` rather than inheriting the cube's counts unit.
Original dictionaries, including provenance/calibration limits, are retained in
`channel.metadata` and `sample.documents`.

Spatial tuples are **(x, y)** and array shapes are **(y, x[, energy])**.
Geometry records scan dimensions, saved stage origin, rotation and correlation
flag. `pixel_size_um` uses field size divided by the number of pixels. Where
explicit frame endpoints exist, `frame_axes_um(shape)` follows the authors'
first/last-pixel convention (extent divided by N-1). Region-only wire exports
do not specify pixel-centre placement. Rotations are preserved, not applied.
The wire overview is actually 700 × 674.425 µm, rather than a square 700 µm field.

Saved aligned maps inherit their reference raster geometry and AFM source units.
Registration transforms are exposed in metadata, never fitted or reapplied.
`nan_mask` marks NaNs; `valid_mask` excludes nonfinite values and an explicitly
linked `mask_file`, if present. Nominal overlap masks are exposed separately and
are not automatically imposed on feature-aligned channels. Saved stage overlap
and correlation flags do not establish validated pixelwise registration. EDS
maps are recorded signals, not concentrations; polymer FIRE calibration remains
provisional as documented by the authors.

Run `uv run pytest`. Local dataset tests print one inventory line per sample;
they skip when the ignored raw datasets are absent. Synthetic unit tests still
run without the datasets. No loader or test writes to raw data.

## Physical registration

```python
from corr_microscopy.registration import (
    build_reference_grid, resample_channel, refine_alignment,
    saved_alignment, compare_saved, register_wire,
)

brass = load_sample("brass", Path("data/raw"))
se = brass["sem_secondary_electron"]
grid = build_reference_grid(se)  # 1000 x 1000, stage coordinates in micrometres
cu = resample_channel(brass["eds_Cu_element_map"], se)
afm = resample_channel(brass["afm_height_trace_processed"], se)
# Optional bounded image refinement; inspect .refinement.accepted and .reason.
refined = refine_alignment(se.data, afm, reference_mask=se.valid_mask,
                           feature_mode="gradient")
saved = brass["afm_height_trace_processed_feature_aligned_to_sem"]
reproduced = saved_alignment(brass["afm_height_trace_processed"], se, saved)
print(compare_saved(reproduced, saved))  # RMSE, correlation and mask IoU

wire = register_wire(load_sample("wire", Path("data/raw")))
print(wire.overview_location)  # Confidence result, including rejected matches
```

`ReferenceGrid.pixel_to_stage_um` and `RegistrationResult.source_to_reference_xy`
are forward 3 x 3 affines acting on **(x, y, 1)**. Array axes and refinement
shifts are **(y, x)**. Explicit frame endpoints use signed extent/(N-1).
Region-only exports default to pixel centres with pitch extent/N; pass
`region_convention="endpoints"` to investigate that alternative. Rotation is
applied counterclockwise about the saved stage origin. These choices remain
explicit assumptions about the export, not independent coordinate calibration.
Custom reference shapes preserve the physical field, e.g. a 1000² raster for
the wire's native 4000² SE image.

Resampling preserves original values and marks unsupported pixels as NaN.
Linear interpolation requires all contributing neighbours to be finite and
valid; binary masks use nearest neighbour. Explicit source masks and reference
masks restrict support. No wraparound, extrapolation or automatic intensity
normalization is applied. This is interpolation of signal maps, not integration
of EDS counts or quantitative anti-aliased downsampling of all channels.

`refine_alignment` uses phase cross-correlation with subpixel precision for
complete rasters and integer-pixel precision for masked rasters. A candidate
must stay within the shift bound, retain sufficient common support, and improve
correlation on the same comparison pixels. Rejections preserve the original
result. `fit_landmark_affine` supports scale, shear and rotation from at least
three noncollinear matched landmarks, in pixels or stage micrometres. Supply its
result as `pixel_transform_xy` or `stage_transform_um`, respectively.

Validation against the local exports found:

- Brass coordinate resampling reproduces Cu/Zn saved SEM-grid maps. Reproducing
  the AFM landmark affine also matches the saved exports; coordinate-only AFM
  placement differs. Matching a saved export verifies convention/implementation,
  not independent physical accuracy across modalities.
- Polymer's saved nominal overlap masks reverse row direction relative to
  `frame_info`. `compare_overlap_mask(result, saved_mask.data)` reports native
  and vertically flipped IoUs and an explicit orientation decision. Check
  `.accepted` before using its copied `.aligned_mask` with `apply_overlap_mask`
  or `reference_mask`. Both masks must have the same raster shape and bounds.
  Small boundary differences remain because masks describe nominal region
  bounds, while interpolation requires valid source pixel support.
- Wire stage metadata place the 20 µm AFM scan inside the 60 µm field.
  The height maps agree poorly at that placement (r = 0.07), so the physical
  correspondence remains unverified. The independent
  700 µm overview has no coordinate overlap with the saved 60 µm stage bounds.
  Scale-aware, anti-aliased template matching gives an unconfirmed candidate
  (NCC about 0.086, with an equally strong competing peak). `register_wire`
  leaves that placement invalid. A confident image match or a caller-supplied
  `overview_stage_transform_um` from matched landmarks can establish a candidate
  cross-experiment placement. No arbitrary stage offset is invented.

`tests/test_registration.py` exercises synthetic shifts, affine landmarks,
coordinate conventions, NaN propagation, mask orientation, ambiguous overview
matches and all three local samples. Raw datasets remain optional for CI.

## BSD surface reconstruction

The [brass report](notebooks/brass_report.ipynb) compares the saved and Fourier reconstructions locally over the depression. The benchmark below evaluates a calibrated model on a held-out part of the full field. The different regions and calibration procedures give different errors.

```python
from corr_microscopy.reconstruction import reconstruct_sample

sample = load_sample("brass", Path("data/raw"))
result = reconstruct_sample(sample)  # polymer defaults to fine_area
print(result.status, result.orientation, result.orientation_reference_key)
relative_height = result.surface.height
height_um = result.calibrated_height_um
afm_validation = result.benchmarks[result.afm_reference_key]
print(afm_validation.test_metrics)  # RMSE, MAE, Pearson and test pixel count
test_error_map = afm_validation.residual_map
```

`separate_bsd_contrast` returns quadrant sum/mean and directional proxies:

- X: `(NE + SE - NW - SW) / sum`
- Y: `(SE + SW - NE - NW) / sum`

X increases with columns and Y with rows. Normalized differences reduce common
brightness in the first-order detector model; the mean reproduces the saved BSD
composition contrast almost exactly (Pearson approximately 1 for finite exports).
This does not make the mean a calibrated chemical concentration. Eight signed
axis permutations are scored against AFM/saved BSD height gradients using only
training pixels. The selected reference, score, runner-up and confidence are
reported. Use `orientation_reference="afm"` or `"saved_bsd"` to restrict the
default training-only comparison across both reference types.

`integrate_frankot_chellappa` uses `scipy.fft` with physical pixel spacing,
periodic or reflected gradient boundaries, optional regularization and an
optional mean-slope plane. Its height gauge has zero mean. Missing slopes are
nearest-filled for the FFT solve only, and missing output pixels remain NaN.
Filling, detector offsets and boundary assumptions can affect valid regions.
Detector ratios remain uncalibrated slope proxies; the integrated height is
relative until fitted to a physical height reference.

Optional linear/ridge calibration uses a contiguous 60% training footprint and
a spatial buffer before the remaining test footprint. Derivative support is
eroded and test values are removed before orientation scoring. Feature
standardization, slope convention selection, regression and height offsets all
use training support only. No test-side scale, offset or parameter selection is
performed. `refinement_features=True` adds composition and the two BSD slopes as
ridge features; the default fits integrated height and an intercept. Saved BSD
height comparisons reuse the AFM-trained scale/model and adjust only their
training-region height gauge. Residual sign is prediction minus reference;
residual maps contain **test pixels only**, with train/buffer pixels masked.

In the field-wide benchmark, brass uses the supplied feature-aligned AFM trace. Polymer uses nominal
coordinate registration to its processed trace (broad-area trace when no
processed variant exists). These are AFM measurement references with the
authors' registration/calibration limits, not certified ground-truth standards.
The spatial holdout measures performance within each field; it does not certify
transfer to another scan/sample. Raw all-NaN BSD reconstructions and references
with insufficient test support are explicitly reported and excluded from
numerical claims.

Full-resolution 1000 x 1000 results, fixed 60% train split, 20-pixel buffer,
reflected boundaries, default height-only ridge (alpha=1):

| Held-out AFM reference | RMSE (um) | MAE (um) | Pearson r |
|---|---:|---:|---:|
| Brass | 0.031919 | 0.023935 | -0.5809 |
| Polymer fine area | 0.016857 | 0.008987 | 0.0198 |
| Polymer broad area | 0.048068 | 0.034321 | -0.5778 |

Comparisons to saved BSD height, using the same model and held-out AFM footprint
with training-only gauge matching:

| Saved BSD height reference | RMSE (um) | MAE (um) | Pearson r |
|---|---:|---:|---:|
| Brass processed shape-from-shading | 0.050846 | 0.017453 | 0.2477 |
| Polymer fine shape-from-shading | 0.010810 | 0.006587 | -0.2742 |
| Polymer broad reconstructed height | 0.086377 | 0.066795 | 0.8418 |

The poor/negative AFM correlations mean this baseline is **not validated as an
AFM-equivalent height predictor**. The optional four-feature ridge also fails to
improve consistently; both configurations are retained rather than selecting a
winner using the reported test region. Brass's raw composition and raw height
exports are all NaN. Its BSD-on-AFM coordinate-grid export has insufficient
support in this shared holdout and is reported with that status. Wire returns
`status="no_bsd"`, its 60 um `fallback_afm` channel, and
`best_available_height` without attempting BSD reconstruction.

Reproduce the reports and derived arrays:

```powershell
uv run python scripts/benchmark_reconstruction.py
uv run python scripts/benchmark_reconstruction.py --refinement-features --output reports/reconstruction/ridge_features --maps data/processed/reconstruction/ridge_features
uv run pytest
uv run ruff check
```

The two commands write metrics and model provenance to
`reports/reconstruction/benchmark.json` and
`reports/reconstruction/ridge_features/benchmark.json`, respectively.
Each case directory contains `validation.png`, `surface_3d.png`, and signed
residual plots for usable AFM and saved BSD references. Full-resolution height,
composition, train/test masks and test residual arrays are saved under ignored
`data/processed/reconstruction/`. The benchmark script verifies that raw file
inventory, sizes and modification times remain unchanged.

## Data provenance and software

Data, metadata, saved reconstructions and supplied alignment products come from Quantum Design USA’s FusionScope challenge exports. BSD is experimental review data. FIRE stiffness and adhesion are interpreted as relative signals. The elemental maps alone do not establish crystalline phases or absolute concentrations.

The project uses NumPy, SciPy, scikit-image, scikit-learn, tifffile, Matplotlib, Jupyter and the packages pinned in [uv.lock](uv.lock). An optional [sem2surface](https://github.com/vyastreb/sem2surface) comparison in the brass report can be enabled with `uv run --with sem2surface==0.3.0 python scripts/render_submission.py brass_report`. See [FusionScope measurement modes](https://fusionscope.com/correlative_microscopy/measurements.html) and the [PS/LDPE AFM-IR comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC12096466/).

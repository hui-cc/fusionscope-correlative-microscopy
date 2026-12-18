"""Read the curated FusionScope exports without rescaling or registering them.

Arrays use (y, x[, energy]) order. Spatial tuples explicitly use (x, y).
TIFF/NPY copies of a saved map form one channel; NPY is preferred on access.
Data are loaded lazily and read-only. Original JSON remains available verbatim
as a dictionary, including calibration and registration limitations.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tifffile
from numpy.typing import NDArray

Array = NDArray[Any]
Kind = Literal[
    "se",
    "bsd_quadrant",
    "bsd_reconstruction",
    "afm_topography",
    "afm_phase",
    "eds_element",
    "spectral_cube",
    "spectrum",
    "energy",
    "overlap_mask",
    "fire",
    "eds_auxiliary",
    "other",
]


@dataclass(frozen=True)
class Geometry:
    """Saved physical scan geometry in micrometres; no registration is implied.

    ``pixel_size_um`` is scan width/columns, height/rows. Frame endpoints,
    when present, are separately retained: authors map first/last pixels to
    xStart/xEnd and yStart/yEnd (spacing is extent/(N-1), not extent/N).
    Region-only exports have scan bounds but no explicit pixel-centre convention.
    Rotation is preserved in degrees; no automatic rotation is applied.
    """

    scan_size_um: tuple[float, float]
    stage_origin_um: tuple[float, float] | None
    pixel_size_um: tuple[float, float]
    frame_extent_um: tuple[float, float, float, float] | None = None
    rotation_deg: float | None = None
    correlated: bool | None = None
    source: str = "region"

    def frame_axes_um(self, shape_yx: tuple[int, int]) -> tuple[Array, Array]:
        """Return (x, y) axes using the authors' explicit frame endpoints.

        These are saved axes before rotation, not a validated world transform.
        Region-only exports deliberately require the caller to choose a raster
        convention instead of silently assuming pixel centres or corner pixels.
        """
        if self.frame_extent_um is None:
            raise ValueError("This export has scan bounds but no frame pixel endpoints")
        x0, x1, y0, y1 = self.frame_extent_um
        rows, columns = shape_yx
        return np.linspace(x0, x1, columns), np.linspace(y0, y1, rows)


@dataclass(frozen=True)
class Channel:
    """One logical channel with all equivalent saved file representations."""

    key: str
    files: tuple[Path, ...]
    metadata_path: Path
    metadata: dict[str, Any] = field(repr=False)
    metadata_source: Literal["direct", "shared"]
    kind: Kind
    shape: tuple[int, ...]
    dtype: np.dtype[Any]
    units: str | None
    geometry: Geometry | None
    area: str
    element: str | None = None
    quadrant: str | None = None
    aligned_to: str | None = None
    mask_files: tuple[Path, ...] = ()
    energy_axis_file: Path | None = None

    @property
    def path(self) -> Path:
        return next(
            (p for p in self.files if p.suffix.lower() == ".npy"), self.files[0]
        )

    @cached_property
    def data(self) -> Array:
        return _read_array(self.path)

    @property
    def nan_mask(self) -> NDArray[np.bool_]:
        """True at NaNs, with the same shape as the channel array."""
        return np.isnan(self.data)

    @property
    def overlap_mask(self) -> NDArray[np.bool_] | None:
        """Explicitly linked saved overlap; nominal masks are not auto-applied."""
        if not self.mask_files:
            return None
        return _read_array(self.mask_files[0]).astype(bool)

    @property
    def valid_mask(self) -> NDArray[np.bool_]:
        valid = np.isfinite(self.data)
        overlap = self.overlap_mask
        if overlap is not None:
            if valid.ndim == overlap.ndim + 1:
                overlap = overlap[..., None]
            valid &= overlap
        return valid

    @cached_property
    def energy_eV(self) -> Array | None:
        """Saved spectral energy axis; never inferred from element-map indices."""
        return _read_array(self.energy_axis_file) if self.energy_axis_file else None


@dataclass(frozen=True)
class Sample:
    name: str
    root: Path
    channels: dict[str, Channel]
    documents: dict[str, dict[str, Any]] = field(repr=False)

    def __getitem__(self, key: str) -> Channel:
        """Look up a relative channel key or an unambiguous filename stem."""
        if key in self.channels:
            return self.channels[key]
        matches = [c for c in self.channels.values() if c.path.stem == key]
        if len(matches) != 1:
            raise KeyError(
                f"{key!r}: expected one channel, found {len(matches)}; use a full key"
            )
        return matches[0]

    def select(
        self,
        kind: Kind,
        *,
        area: str | None = None,
        aligned: bool | None = None,
    ) -> tuple[Channel, ...]:
        return tuple(
            c
            for c in self.channels.values()
            if c.kind == kind
            and (area is None or c.area == area)
            and (aligned is None or (c.aligned_to is not None) == aligned)
        )

    @property
    def se(self) -> tuple[Channel, ...]:
        return self.select("se")

    @property
    def bsd_quadrants(self) -> dict[str, tuple[Channel, ...]]:
        """Use recorded NE/NW/SE/SW names; an A/B/C/D mapping is not documented."""
        return {
            q: tuple(c for c in self.select("bsd_quadrant") if c.quadrant == q)
            for q in ("NE", "NW", "SE", "SW")
            if any(c.quadrant == q for c in self.select("bsd_quadrant"))
        }

    @property
    def bsd_reconstructions(self) -> tuple[Channel, ...]:
        return self.select("bsd_reconstruction")

    @property
    def afm_topography(self) -> tuple[Channel, ...]:
        return self.select("afm_topography")

    @property
    def afm_phase(self) -> tuple[Channel, ...]:
        return self.select("afm_phase")

    @property
    def eds_maps(self) -> dict[str, tuple[Channel, ...]]:
        elements = sorted({c.element for c in self.select("eds_element") if c.element})
        return {
            e: tuple(c for c in self.select("eds_element") if c.element == e)
            for e in elements
        }

    @property
    def spectral_cubes(self) -> tuple[Channel, ...]:
        return self.select("spectral_cube")

    @property
    def overlap_masks(self) -> tuple[Channel, ...]:
        return self.select("overlap_mask")

    @property
    def aligned_maps(self) -> tuple[Channel, ...]:
        return tuple(c for c in self.channels.values() if c.aligned_to is not None)

    def inventory_summary(self) -> str:
        counts = Counter(c.kind for c in self.channels.values())
        files = sum(len(c.files) for c in self.channels.values())
        parts = ", ".join(f"{kind}={count}" for kind, count in sorted(counts.items()))
        return f"{self.name}: {len(self.channels)} channels / {files} files; {parts}"


def _read_array(path: Path) -> Array:
    if path.suffix.lower() == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        try:
            array = tifffile.memmap(path, mode="r")
        except ValueError:  # Compressed TIFFs cannot be memory mapped.
            array = tifffile.imread(path)
    array.flags.writeable = False
    return array


def _header(path: Path) -> tuple[tuple[int, ...], np.dtype[Any]]:
    if path.suffix.lower() == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        return array.shape, array.dtype
    with tifffile.TiffFile(path) as image:
        return tuple(image.series[0].shape), image.series[0].dtype


def _sidecar(path: Path) -> Path:
    direct = path.with_suffix(".json")
    if direct.exists():
        return direct
    # These exports explicitly share the spectral acquisition sidecar.
    shared = {
        "eds_spectral_cube_counts": "eds_spectral_cube_metadata.json",
        "eds_spectral_energy_eV": "eds_spectral_cube_metadata.json",
        "eds_cumulative_spectrum_counts": "eds_spectral_cube_metadata.json",
        "eds_point_spectrum_energy_eV": "eds_point_spectrum_counts.json",
        "eds_inputRate": "eds_spectral_cube_counts.json",
        "eds_outputRate": "eds_spectral_cube_counts.json",
        "eds_liveTime": "eds_spectral_cube_counts.json",
        "eds_realTime": "eds_spectral_cube_counts.json",
    }
    candidate = path.parent / shared.get(path.stem, "__missing_sidecar__.json")
    if not candidate.is_file():
        raise FileNotFoundError(f"No metadata sidecar for {path}")
    return candidate


def _classify(
    stem: str, metadata: dict[str, Any]
) -> tuple[Kind, str | None, str | None]:
    name = stem.lower()
    if "mask" in name:
        return "overlap_mask", None, None
    if name.startswith(("sem_", "se_")):
        return "se", None, None
    quadrant = re.fullmatch(r"bsd_(ne|nw|se|sw)(?:_broad)?", name)
    if quadrant:
        return "bsd_quadrant", None, quadrant[1].upper()
    if name.startswith(("bsd_", "composition_", "height_shape_from_shading")):
        return "bsd_reconstruction", None, None
    if name.startswith("afm_"):
        return ("afm_phase" if "phase" in name else "afm_topography"), None, None
    if name.startswith("fire_"):
        return "fire", None, None
    if "spectral_cube" in name:
        return "spectral_cube", None, None
    if "energy" in name:
        return "energy", None, None
    if "spectrum" in name:
        return "spectrum", None, None
    element = metadata.get("element_symbol") or metadata.get("element")
    match = re.match(r"(?:eds_([A-Z][a-z]?)_|element_map_Z\d+_([A-Z][a-z]?))", stem)
    if match:
        element = element or match[1] or match[2]
    if element:
        return "eds_element", str(element), None
    return ("eds_auxiliary" if name.startswith("eds_") else "other"), None, None


def _geometry(
    metadata: dict[str, Any], shape: tuple[int, ...], stem: str
) -> Geometry | None:
    if len(shape) < 2 or (len(shape) == 2 and "spectrum" in stem):
        return None
    frame = (
        metadata.get("frame_info")
        or metadata.get("source_frame_info")
        or metadata.get(
            "frame_attributes",
            {},
        ).get("FRAME_INFO", {})
    )
    region = (
        metadata.get("region_info")
        or metadata.get("source_region_info")
        or metadata.get(
            "base_region",
            {},
        )
    )
    if "source_regions" in metadata:
        region = metadata["source_regions"]["afm" if stem.startswith("afm_") else "bsd"]
    static = (
        metadata.get("static_metadata")
        or metadata.get("acquisition_metadata")
        or metadata.get(
            "energy_calibration",
            {},
        )
    )
    extent = None
    if all(key in frame for key in ("xStart", "xEnd", "yStart", "yEnd")):
        extent = tuple(float(frame[k]) for k in ("xStart", "xEnd", "yStart", "yEnd"))
        x0, x1, y0, y1 = extent
        width, height, origin, source = (
            abs(x1 - x0),
            abs(y1 - y0),
            (x0, y0),
            "frame_info",
        )
    elif "scan_width_um" in metadata:
        width, height = (
            float(metadata["scan_width_um"]),
            float(metadata["scan_height_um"]),
        )
        origin = (
            float(metadata["region_origin_x_um"]),
            float(metadata["region_origin_y_um"]),
        )
        source = "wire_region"
    elif "regionWidth" in region:
        width, height = float(region["regionWidth"]), float(region["regionHeight"])
        origin = (float(region["regionXOrigin"]), float(region["regionYOrigin"]))
        source = "region"
    elif "scanW" in static:
        width, height = float(static["scanW"]), float(static["scanH"])
        origin = (float(static["scanXstart"]), float(static["scanYstart"]))
        source = "spectral_acquisition"
    else:
        return None
    rotation = frame.get(
        "rotation", region.get("rotationAngle", metadata.get("region_rotation_angle"))
    )
    correlated = region.get(
        "regionIsCorrelated", metadata.get("region_is_correlated_flag")
    )
    return Geometry(
        scan_size_um=(width, height),
        stage_origin_um=origin,
        pixel_size_um=(width / shape[1], height / shape[0]),
        frame_extent_um=extent,
        rotation_deg=float(rotation) if rotation is not None else None,
        correlated=correlated,
        source=source,
    )


def load_sample(sample_name: str, data_root: Path) -> Sample:
    """Discover a sample under data/raw (or a workspace/data/sample root).

    Returns lazy read-only channels, pairing TIFF/NPY variants and direct or
    explicitly shared JSON sidecars. Missing sidecars and inconsistent duplicate
    array headers raise errors. Spectra/energy vectors have no image geometry.
    Saved nominal/feature transforms are retained, never silently applied.
    """
    name = sample_name.strip().lower()
    if name not in {"brass", "polymer", "wire"}:
        raise ValueError(
            f"Unknown sample {sample_name!r}; choose brass, polymer, or wire"
        )
    data_root = Path(data_root).resolve()
    candidates = (
        data_root / name,
        data_root / "raw" / name,
        data_root / "data" / "raw" / name,
    )
    sample_root = next((p for p in candidates if p.is_dir()), None)
    if sample_root is None and data_root.name.lower() == name and data_root.is_dir():
        sample_root = data_root
    if sample_root is None:
        raise FileNotFoundError(f"No {name} sample folder under {data_root}")
    dataset_name = {
        "brass": "Brass",
        "polymer": "Polymer",
        "wire": "Superconducting_Wire",
    }[name]
    content = [p for p in sample_root.rglob(dataset_name) if p.is_dir()]
    if len(content) > 1:
        raise ValueError(f"Multiple {dataset_name} export roots under {sample_root}")
    root = content[0] if content else sample_root
    documents = {
        p.relative_to(sample_root).as_posix(): json.loads(
            p.read_text(encoding="utf-8-sig")
        )
        for p in sorted(sample_root.rglob("*.json"))
    }
    groups: dict[str, list[Path]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff", ".npy"}:
            groups.setdefault(
                path.relative_to(root).with_suffix("").as_posix(), []
            ).append(path)
    if not groups:
        raise FileNotFoundError(f"No TIFF/NumPy channels under {root}")
    channels: dict[str, Channel] = {}
    for key, paths in groups.items():
        path = paths[0]
        sidecar = _sidecar(path)
        metadata = documents[sidecar.relative_to(sample_root).as_posix()]
        shape, dtype = _header(path)
        if sidecar == path.with_suffix(".json"):
            declared_shape = next(
                (
                    metadata[k]
                    for k in (
                        "shape",
                        "shape_yx",
                        "shape_yx_energy",
                        "shape_yx_pixels",
                        "mask_shape_yx",
                    )
                    if k in metadata
                ),
                None,
            )
            if declared_shape is not None and tuple(declared_shape) != shape:
                raise ValueError(f"Array shape disagrees with sidecar for {key}")
            declared_dtype = metadata.get("dtype", metadata.get("dtype_export"))
            if declared_dtype is not None and np.dtype(declared_dtype) != dtype:
                raise ValueError(f"Array dtype disagrees with sidecar for {key}")
        for other in paths[1:]:
            if _header(other) != (shape, dtype):
                raise ValueError(f"Inconsistent TIFF/NPY headers for {key}")
        kind, element, quadrant = _classify(path.stem, metadata)
        units = metadata.get("units", metadata.get("signal_units"))
        if kind == "energy":
            units = "eV"
        elif kind == "eds_auxiliary":
            # The shared cube sidecar's counts unit does not describe rate/time
            # arrays. Their export does not explicitly declare channel units.
            units = None
        if kind == "overlap_mask" and units is None:
            units = "binary mask"
        aligned_to = (
            "SEM"
            if "feature_aligned_to_sem" in path.stem or "on_sem_grid" in path.stem
            else None
        )
        if "on_afm_coordinate_grid" in path.stem:
            aligned_to = "AFM"
        mask_files = ()
        if "mask_file" in metadata:
            mask_path = path.parent / metadata["mask_file"]
            if not mask_path.is_file():
                raise FileNotFoundError(mask_path)
            if _header(mask_path)[0] != shape[:2]:
                raise ValueError(f"Overlap mask shape does not match {key}")
            mask_files = (mask_path,)
        energy_path = None
        if kind in {"spectral_cube", "spectrum"}:
            energy_name = metadata.get("energy_axis_file") or (
                "eds_point_spectrum_energy_eV.npy"
                if "point" in path.stem
                else "eds_spectral_energy_eV.npy"
            )
            energy_path = path.parent / energy_name
            if not energy_path.is_file():
                raise FileNotFoundError(energy_path)
            if _header(energy_path)[0] != (shape[-1],):
                raise ValueError(f"Energy axis does not match {key}")
        area = next(
            (
                part
                for part in path.parts
                if part in {"fine_area", "broad_area", "optional_survey"}
            ),
            "main",
        )
        if name == "wire":
            area_match = re.search(r"_(\d+)um_", path.stem)
            area = f"{area_match[1]}um" if area_match else "main"
        channels[key] = Channel(
            key=key,
            files=tuple(paths),
            metadata_path=sidecar,
            metadata=metadata,
            metadata_source="direct"
            if sidecar == path.with_suffix(".json")
            else "shared",
            kind=kind,
            shape=shape,
            dtype=dtype,
            units=units,
            geometry=_geometry(metadata, shape, path.stem),
            area=area,
            element=element,
            quadrant=quadrant,
            aligned_to=aligned_to,
            mask_files=mask_files,
            energy_axis_file=energy_path,
        )
    # Derived maps live on the reference raster, not their source scan raster.
    for key, channel in tuple(channels.items()):
        if channel.aligned_to is None:
            continue
        if channel.aligned_to == "SEM":
            reference = next(
                c for c in channels.values() if c.kind == "se" and c.area == "main"
            )
        else:
            reference = next(
                c
                for c in channels.values()
                if c.kind == "afm_topography" and c.aligned_to is None
            )
        units = channel.units
        if "feature_aligned_to_sem" in channel.path.stem:
            source_stem = channel.path.stem.removesuffix("_feature_aligned_to_sem")
            source_channel = next(
                c for c in channels.values() if c.path.stem == source_stem
            )
            units = source_channel.units
        if reference.geometry is None:
            raise ValueError(f"No reference geometry for {key}")
        geometry = replace(
            reference.geometry,
            pixel_size_um=(
                reference.geometry.scan_size_um[0] / channel.shape[1],
                reference.geometry.scan_size_um[1] / channel.shape[0],
            ),
            source=f"reference:{reference.key}",
        )
        channels[key] = replace(channel, units=units, geometry=geometry)
    return Sample(name=name, root=root, channels=channels, documents=documents)

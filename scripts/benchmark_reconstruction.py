"""Benchmark local BSD exports; write derived maps outside the raw data tree."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from corr_microscopy.io import load_sample
from corr_microscopy.reconstruction import reconstruct_sample
from corr_microscopy.registration import resample_channel

WORKSPACE = Path(__file__).resolve().parents[1]


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def render_case(result, sample, output, maps):
    """Export signed held-out residuals for every usable height reference."""
    label = f"{result.sample_name}_{result.area}"
    case_dir, map_dir = output / label, maps / label
    case_dir.mkdir(parents=True, exist_ok=True)
    map_dir.mkdir(parents=True, exist_ok=True)
    np.save(map_dir / "height_relative.npy", result.surface.height)
    np.save(map_dir / "composition_mean.npy", result.contrast.composition_mean)
    np.save(map_dir / "train_mask.npy", result.split.train_mask)
    np.save(map_dir / "test_mask.npy", result.split.test_mask)
    for key, benchmark in result.benchmarks.items():
        if benchmark.status != "ok":
            continue
        stem = key.replace("/", "__")
        np.save(map_dir / f"{stem}__test_residual_um.npy", benchmark.residual_map)
        limit = max(float(np.nanpercentile(np.abs(benchmark.residual_map), 99)), 1e-9)
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        image = ax.imshow(
            benchmark.residual_map, cmap="coolwarm", vmin=-limit, vmax=limit
        )
        ax.set(
            title=f"{label}: held-out residual\n{Path(key).name}",
            xlabel="Reference column",
            ylabel="Reference row",
        )
        fig.colorbar(image, ax=ax, label="Prediction - reference (um)")
        fig.savefig(case_dir / f"{stem}__residual.png", dpi=140)
        plt.close(fig)
    if result.calibrated_height_um is None:
        return
    height = result.calibrated_height_um
    np.save(map_dir / "height_afm_calibrated_um.npy", height)
    afm = resample_channel(sample[result.afm_reference_key], result.grid).data
    benchmark = result.benchmarks[result.afm_reference_key]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    panels = (
        (
            result.contrast.composition_mean,
            "BSD quadrant mean",
            "gray",
            "Instrument signal",
        ),
        (height, "AFM-calibrated BSD height", "viridis", "um"),
        (afm, "AFM reference on common grid", "viridis", "um"),
        (
            benchmark.residual_map,
            "Held-out residual (train/buffer masked)",
            "coolwarm",
            "um",
        ),
    )
    for ax, (array, title, cmap, units) in zip(axes.flat, panels):
        lo, hi = np.nanpercentile(array, (1, 99))
        image = ax.imshow(array, cmap=cmap, vmin=lo, vmax=hi)
        ax.set(title=title, xlabel="Reference column", ylabel="Reference row")
        fig.colorbar(image, ax=ax, label=units)
    fig.suptitle(
        f"{label}; test RMSE={benchmark.test_metrics.rmse:.4f} um; "
        f"Pearson r={benchmark.test_metrics.pearson:.3f}"
    )
    fig.savefig(case_dir / "validation.png", dpi=140)
    plt.close(fig)
    rows, cols = height.shape
    y, x = np.indices(height.shape)
    dx, dy = result.grid.pixel_size_um
    stride = max(1, max(rows, cols) // 100)
    fig = plt.figure(figsize=(8, 6), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    sl = np.s_[::stride, ::stride]
    ax.plot_surface(x[sl] * dx, y[sl] * dy, height[sl], cmap="viridis", linewidth=0)
    ax.set(
        title=f"{label}: calibrated BSD surface",
        xlabel="Raster X (um)",
        ylabel="Raster Y (um)",
        zlabel="Height (um)",
    )
    fig.savefig(case_dir / "surface_3d.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=WORKSPACE / "data/raw")
    parser.add_argument(
        "--output", type=Path, default=WORKSPACE / "reports/reconstruction"
    )
    parser.add_argument(
        "--maps", type=Path, default=WORKSPACE / "data/processed/reconstruction"
    )
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--refinement-features", action="store_true")
    args = parser.parse_args()
    raw = args.data_root.resolve()
    for output in (args.output, args.maps):
        if output.resolve().is_relative_to(raw):
            parser.error("Outputs must be outside the raw data directory")
    args.output.mkdir(parents=True, exist_ok=True)
    before = {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in raw.rglob("*")
        if p.is_file()
    }
    samples = {name: load_sample(name, raw) for name in ("brass", "polymer", "wire")}
    report = {
        "protocol": {
            "shape_yx": [args.size, args.size],
            "train_fraction": 0.6,
            "gap_pixels": max(4, args.size // 50),
            "split_axis": "x",
            "ridge_alpha": 1.0,
            "refinement_features": args.refinement_features,
            "boundary": "reflect",
            "orientation_selection": "Highest training gradient score across AFM/saved BSD, never test",
            "saved_height_comparisons": "Shared AFM-trained scale/model; training-only offset gauge",
            "baseline": "Relative BSD height plus training-only offset; detector scale uncalibrated",
            "residual_sign": "prediction minus reference, test pixels only",
            "scope": "Fixed within-field spatial holdout; no cross-sample or registration-certification claim",
        },
        "cases": [],
    }
    for name, area in (
        ("brass", "main"),
        ("polymer", "fine_area"),
        ("polymer", "broad_area"),
        ("wire", "main"),
    ):
        result = reconstruct_sample(
            samples[name],
            area=area,
            shape_yx=(args.size, args.size),
            gap_pixels=max(4, args.size // 50),
            refinement_features=args.refinement_features,
        )
        case = {
            "sample": name,
            "area": area,
            "status": result.status,
            "notes": result.notes,
            "afm_reference": result.afm_reference_key,
            "orientation_reference": result.orientation_reference_key,
            "orientation": asdict(result.orientation) if result.orientation else None,
            "composition_correlations": result.composition_correlations,
            "benchmarks": {},
        }
        if result.split is not None:
            case["split"] = {
                "cut_pixel": result.split.cut_pixel,
                "gap_pixels": result.split.gap_pixels,
                "train_pixels": int(result.split.train_mask.sum()),
                "test_pixels": int(result.split.test_mask.sum()),
            }
        for key, benchmark in result.benchmarks.items():
            case["benchmarks"][key] = {
                "status": benchmark.status,
                "test": asdict(benchmark.test_metrics),
                "train": asdict(benchmark.train_metrics),
                "baseline_test": asdict(benchmark.baseline_test_metrics),
                "calibration_reference": benchmark.calibration_reference_key,
                "train_gauge_offset_um": benchmark.gauge_offset,
                "model": {
                    "features": benchmark.model.feature_names,
                    "coefficients": benchmark.model.coefficients.tolist(),
                    "intercept": benchmark.model.intercept,
                    "fit_pixels": benchmark.model.fit_pixels,
                }
                if benchmark.model
                else None,
            }
            metric = benchmark.test_metrics
            print(
                f"{name}/{area} | {key} | {benchmark.status} | "
                f"RMSE={metric.rmse:.6f} um MAE={metric.mae:.6f} um r={metric.pearson:.4f}",
                flush=True,
            )
        if result.status == "ok" and result.split is not None:
            render_case(result, samples[name], args.output, args.maps)
        elif result.fallback_afm is not None:
            case["fallback_afm"] = result.fallback_afm.key
            print(
                f"{name}: {result.status}, AFM fallback={result.fallback_afm.key}",
                flush=True,
            )
        report["cases"].append(case)
    after = {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in raw.rglob("*")
        if p.is_file()
    }
    if before != after:
        raise RuntimeError("Raw file inventory, sizes or modification times changed")
    report["raw_unchanged"] = True
    (args.output / "benchmark.json").write_text(
        json.dumps(clean_json(report), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Report: {args.output / 'benchmark.json'}", flush=True)


if __name__ == "__main__":
    main()

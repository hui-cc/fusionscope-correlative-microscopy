# From survey to targeted characterization

**Correlative SEM, EDS and AFM with FusionScope**  
Hui Chen · Advanced Electron Nanoscopy, Catalan Institute of Nanoscience and Nanotechnology (ICN2)  
Microscopy Hackathon 3 · Challenge 1.22 · Find It, Measure It · Quantum Design USA

[Watch the two-minute pitch](https://hui-cc.github.io/fusionscope-correlative-microscopy/) · [Two-page PDF](docs/Project-summary.pdf) · [Open the executed walkthrough](notebooks/material_characterization.ipynb)

Where should we measure next? We compare each feature with nearby material, test which channels can be registered reliably, and choose a measurement that addresses a specific uncertainty. The [general workflow](notebooks/general_workflow.ipynb) explains how to adapt that comparison to the available channels.

## Three material questions

| Report | Evidence | Next measurement |
|---|---|---|
| [Brass](notebooks/brass_report.ipynb) · Is the elongated feature an inclusion? | AFM confirms a depression. After registration the Cu/Zn ratio resembles the Cu-rich matrix. The saved and Fourier BSD heights have local RMSE of 105 and 123 nm against AFM. | Finer EDS with simultaneous SE across the floor, rim and matrix. |
| [PS/LDPE](notebooks/polymer_report.ipynb) · Do mechanical domains coincide with electron features? | FIRE stiffness classes match 23/23 Fine pairs and 6/9 positions on one Broad boundary. Chemical identity remains open. | AFM-IR spectra from paired cores and rings. |
| [Nb₃Sn wire](notebooks/wire_report.ipynb) · How is the cross-section organized? | A Cu-rich annulus surrounds the patterned interior. Nine complete Nb-bearing bundles appear in a separate detailed field. Its location on the overview remains unverified. | A 59 µm AFM transect and EDS spectra at the overview boundary with shared landmarks. |

The walkthrough draws six figures directly from the three reports, including the nominal and registered EDS comparison for brass. A regression test checks that these figures match the saved originals. It can run without raw data. The wire report separates successful local SE–Nb alignment from the unresolved placement between scales.

## Review and reproduce

All five notebooks include saved outputs. If the GitHub preview fails, download the repository and open the notebooks in Jupyter. Reading the results requires no instrument software or raw files.

Use Python 3.10 and [uv](https://docs.astral.sh/uv/). From the repository root run

```powershell
uv sync --locked
uv run pytest -q
uv run ruff check
uv run jupyter lab
```

Synthetic tests run without the sample archives. Integration tests skip missing data. For full reproduction, extract the **Quantum Design USA FusionScope challenge 1.22** exports into the following directories, retaining each package's original subfolders, JSON sidecars and filenames.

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

## Credits and limits

Hui Chen developed this project during MicHack3. No pre-hackathon project work was used. OpenAI Codex assisted with implementation, analysis, editing and submission preparation. The video uses synthetic Windows narration. [Transcript](docs/Narration.md) · [MP4](docs/Find-it-measure-it.mp4)

Data, metadata, saved reconstructions and supplied alignment products come from Quantum Design USA’s FusionScope challenge exports. BSD is experimental review data. FIRE stiffness and adhesion are interpreted as relative signals. The elemental maps alone do not establish crystalline phases or absolute concentrations.

The project uses NumPy, SciPy, scikit-image, scikit-learn, tifffile, Matplotlib, Jupyter and the packages pinned in [uv.lock](uv.lock). An optional [sem2surface](https://github.com/vyastreb/sem2surface) comparison in the brass report can be enabled with `uv run --with sem2surface==0.3.0 python scripts/render_submission.py brass_report`. See [FusionScope measurement modes](https://fusionscope.com/correlative_microscopy/measurements.html) and the [PS/LDPE AFM-IR comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC12096466/).

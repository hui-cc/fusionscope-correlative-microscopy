# From survey to targeted characterization

**Correlative SEM, EDS and AFM with FusionScope**

Hui Chen · Catalan Institute of Nanoscience and Nanotechnology (ICN2) · MicHack3 Challenge 1.22

[Open the three-case walkthrough](notebooks/material_characterization.ipynb) · [Watch the two-minute pitch](https://hui-cc.github.io/fusionscope-correlative-microscopy/) · [Read the two-page summary](https://hui-cc.github.io/fusionscope-correlative-microscopy/Project-summary.pdf)

**Where should we measure next?** A dark feature in an electron image could reflect surface relief, a change in composition, or both. We compare the same location across electron images, X-ray elemental maps and atomic force microscopy to see which explanation the evidence supports.

## Three materials, three questions

| Material and question | What we found | What to measure next |
|---|---|---|
| [Brass](notebooks/brass_report.ipynb) · Is the elongated feature an inclusion? | AFM confirms a depression. Its copper-to-zinc signal ratio resembles the surrounding copper-rich matrix. | Map the floor, rim and matrix together at finer resolution to test for a distinct composition. |
| [PS/LDPE blend](notebooks/polymer_report.ipynb) · Do softer domains follow visible boundaries? | The mechanical map matched all 23 features tested in the fine field, but only 6 of 9 positions along one broader boundary. | Compare infrared spectra from softer and stiffer regions to identify the polymers. |
| [Nb₃Sn wire](notebooks/wire_report.ipynb) · How is the cross-section organized? | A copper-rich ring surrounds a patterned interior. A detailed scan resolves nine complete bundles, but its location on the overview remains uncertain. | Use shared landmarks to measure height and chemistry across the ring’s inner boundary. |

The [general workflow](notebooks/general_workflow.ipynb) shows how to choose a local reference, check that scans line up and decide which uncertainty matters most for a new specimen.

## Getting started

All five notebooks include saved results. You can read them on GitHub without raw data or instrument software. To run the walkthrough locally, use Python 3.10 and [uv](https://docs.astral.sh/uv/) from the repository root.

```powershell
uv sync --locked
uv run jupyter lab notebooks/material_characterization.ipynb
```

To rerun the individual analyses with the challenge datasets, see the [technical reference](TECHNICAL.md) for data setup, methods, benchmarks and tests.

## Credits

Hui Chen developed this project during MicHack3 using FusionScope data supplied by Quantum Design USA. No prior project work was used. OpenAI Codex assisted with code, analysis, editing and submission preparation. The video uses synthetic narration.

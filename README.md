# From survey to targeted characterization

**Correlative SEM, EDS and AFM with FusionScope**

Hui Chen · Catalan Institute of Nanoscience and Nanotechnology (ICN2) · MicHack3 Challenge 1.22

**Where should we measure next?** A dark feature in an electron image could reflect surface relief, a change in composition, or both. We compare measurements of the same feature to find out which explanation the evidence supports and which experiment could resolve the remaining uncertainty.

## General correlative workflow

Start with the [general workflow notebook](notebooks/general_workflow.ipynb). The material question determines which channel to examine first. For example, we use electron images to outline a depression in brass and mechanical measurements to distinguish candidate domains in a polymer blend.

![SEM shows morphology, EDS maps elemental signals and AFM measures height and mechanics. Verify alignment before comparing a feature with its surroundings. If alignment is uncertain, choose a shared landmark for the next scan.](docs/workflow.png)

## Three materials, three questions

| Material and question | What we found | What to measure next |
|---|---|---|
| [Brass](notebooks/brass_report.ipynb) · Is the elongated feature an inclusion? | AFM confirms a depression. Its copper-to-zinc signal ratio resembles the surrounding copper-rich matrix. | Map the floor, rim and matrix together at finer resolution to test for a distinct composition. |
| [PS/LDPE blend](notebooks/polymer_report.ipynb) · Do softer domains follow visible boundaries? | The mechanical map matched all 23 core and ring pairs in the Fine field and 6 of 9 positions along one boundary in the Broad field. | Compare infrared spectra from softer and stiffer regions to identify the polymers. |
| [Nb₃Sn wire](notebooks/wire_report.ipynb) · How is the cross-section organized? | A copper-rich ring surrounds a patterned interior. A detailed scan resolves nine complete bundles, but its location on the overview remains uncertain. | Use shared landmarks to measure height and chemistry across the ring’s inner boundary. |

## Submission materials

1. [Two-page summary](https://hui-cc.github.io/fusionscope-correlative-microscopy/Project-summary.pdf) · Key findings and recommended measurements.
2. [Two-minute video](https://hui-cc.github.io/fusionscope-correlative-microscopy/) · A narrated tour of the evidence.
3. [Three-case walkthrough](https://hui-cc.github.io/fusionscope-correlative-microscopy/walkthrough.html) · Six figures from the reports, also available in the [executed notebook](notebooks/material_characterization.ipynb).

## Installation and reproducibility

All five notebooks include saved results. You can read them on GitHub without raw data or instrument software. To explore them locally, use Python 3.10 and [uv](https://docs.astral.sh/uv/) from the repository root.

```powershell
uv sync --locked
uv run jupyter lab notebooks/general_workflow.ipynb
```

The [technical reference](TECHNICAL.md) covers dataset setup, methods, benchmarks and tests.

## Acknowledgements

Hui Chen developed this project during MicHack3 using FusionScope data supplied by Quantum Design USA. No prior project work was used. OpenAI Codex assisted with code, analysis, editing and submission preparation. The video uses synthetic narration.

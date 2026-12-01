# UAV point cloud–multispectral fusion for maize–legume phenotyping

This repository provides Python scripts for point-level fusion of UAV-derived point clouds and multispectral imagery, spectral-assisted cloth simulation filtering (SA-CSF), maize–legume classification, plot segmentation, and percentile-based plant height estimation.

## Current workflow

| Script | Function |
| --- | --- |
| `scripts/01_point_cloud_multispectral_fusion.py` | Assign five multispectral bands and compute NDVI and OSAVI. |
| `scripts/02_ground_point_refinement_HAG.py` | Ground reference points, IDW ground surface and HAG. Includes CSF, CSF+OSAVI (SA-CSF), and two local low-percentile comparison options. |
| `scripts/03_maize_legume_rf_independent.py` | Random forest classification with experiment-level independent validation and optional full-area prediction. |
| `scripts/04_plot_segmentation.py` | Shapefile-based plot segmentation and point-count filtering. |
| `scripts/05_plant_height_estimation.py` | Plot-level P90, P95, P99, P99.5, P99.9 and P100 height statistics. |

The `original/`, `reconstructed/` and `prompts/` directories, if retained, contain earlier workflow versions. Use `scripts/` for the current workflow.

## Installation

A Python 3.10 desktop environment is recommended. Run commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

The interactive classification mode also requires Tkinter (normally included in standard Windows Python installations). Dependencies are listed, but exact versions from the original research environment are not supplied.

## Usage

Edit the input/output paths at the beginning of each script to match your files. The example paths are relative to the repository root. Run the five scripts in numerical order for the complete workflow. The full workflow requires separately supplied UAV point clouds, multispectral rasters, and plot boundaries; these inputs are not distributed here. Run the classification script independently to use the annotated datasets.

```bash
python scripts/03_maize_legume_rf_independent.py
```

Select the annotated LAS and the original experiment boundaries or separate training/test LAS files. Train on Experiment 2 and independently test on Experiment 1. The two feature sets are HAG and HAG+SF (five bands plus NDVI and OSAVI). The optional full-area prediction mode is separate from independent validation; it requires the full input LAS and uses the specified feature set. For the two height workflows, select the corresponding HAG source and feature set before prediction.

For exact numerical reproduction, use the same original boundaries, preprocessing choices, feature sets and parameter settings as the manuscript. The distributed scripts retain the supplied computational logic and parameter defaults; example filesystem paths have been made portable. The AGB regression script is not included in this update.

## Annotated data

See [data/annotations](data/annotations/) for the four growth-stage LAS datasets, class definitions and point counts. The exact experiment split boundaries should be supplied separately for reproducible independent validation.

## Data availability

The source code for the five workflow stages and annotated crop-classification data are distributed in this repository. Other data supporting the findings of the study are available from the corresponding author upon reasonable request.

## License

See the repository LICENSE for the code. The intended terms of reuse for the annotated data should be confirmed by the authors.

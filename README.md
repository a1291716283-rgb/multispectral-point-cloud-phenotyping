
# UAV point cloud–multispectral fusion for maize–legume phenotyping

## Overview

This repository provides Python scripts for point-level fusion of UAV-derived point clouds and multispectral imagery, spectral-assisted cloth simulation filtering (SA-CSF), maize–legume classification, plot segmentation, and percentile-based plant height estimation in maize–legume intercropping systems.

## Workflow

| Script | Function |
| --- | --- |
| `scripts/01_point_cloud_multispectral_fusion.py` | Point-level multispectral fusion and calculation of NDVI and OSAVI. |
| `scripts/02_ground_point_refinement_HAG.py` | Ground-point extraction and refinement, IDW-based ground surface reconstruction, and height above ground (HAG) generation. Includes CSF, SA-CSF, and two local low-percentile comparison methods. |
| `scripts/03_maize_legume_rf_independent.py` | Random forest classification of maize and legumes with cross-experiment independent validation and full-area prediction. |
| `scripts/04_plot_segmentation.py` | Shapefile-based plot segmentation and point-count filtering. |
| `scripts/05_plant_height_estimation.py` | Plot-level plant height estimation using P90, P95, P99, P99.5, P99.9, and P100 height percentiles. |

## Installation

Python 3.10 is recommended.

Install the required Python packages using:

```bash
python -m pip install -r requirements.txt
```

The interactive classification mode also requires Tkinter, which is normally included in standard Windows Python installations.

## Usage

Configure the input and output paths at the beginning of each script according to your local data directory.

Run the five scripts in numerical order:

```bash
python scripts/01_point_cloud_multispectral_fusion.py
python scripts/02_ground_point_refinement_HAG.py
python scripts/03_maize_legume_rf_independent.py
python scripts/04_plot_segmentation.py
python scripts/05_plant_height_estimation.py
```

The complete workflow requires UAV-derived point clouds, multispectral imagery, and plot boundary shapefiles. These original datasets are not included in this repository.

The crop classification script can also be executed independently using the provided annotated point cloud datasets.

For independent validation, annotated samples from Experiment 2 are used for model training, and annotated samples from Experiment 1 are used for independent testing.

Two feature combinations are evaluated:

- HAG: height above ground.
- HAG+SF: HAG, five multispectral bands, NDVI, and OSAVI.

The original experiment boundaries or the corresponding training and testing subsets are required to reproduce the exact independent validation results.

## Annotated datasets

The manually annotated multispectral point cloud datasets are provided in the [Releases](../../releases) section of this repository.

| Dataset | Maize growth stage |
| --- | --- |
| `V6_annotated.las` | V6 |
| `V12_annotated.las` | V12 |
| `VT_annotated.las` | VT |
| `R3_annotated.las` | R3 |

Each dataset contains geometric and spectral attributes and manually assigned crop classification labels.

### Data attributes

| Attribute | Description |
| --- | --- |
| X, Y, Z | Three-dimensional spatial coordinates |
| HAG | Height above ground |
| Blue | Blue band |
| Green | Green band |
| Red | Red band |
| RedEdge | Red-edge band |
| NIR | Near-infrared band |
| NDVI | Normalized difference vegetation index |
| OSAVI | Optimized soil-adjusted vegetation index |
| Classification | Manual crop classification label |

### Classification labels

| Class ID | Crop type |
| --- | --- |
| 1 | Legumes |
| 2 | Maize |

## Data availability

The source code for the five point cloud processing stages and the annotated data used for crop classification are available in this repository. The remaining data supporting the findings of this study are available from the corresponding author upon reasonable request.

## License and usage

For permission to reuse, modify, or redistribute the source code and annotated datasets, please contact the authors.


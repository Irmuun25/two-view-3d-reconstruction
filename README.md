# Two-View 3D Reconstruction & Incremental SfM

An implementation of two-view 3D reconstruction from feature correspondences—covering the 8-point Fundamental Matrix with RANSAC, Essential Matrix recovery, pose extraction, linear triangulation, and cheirality verification—alongside an off-the-shelf incremental Structure-from-Motion (SfM) script using `pycolmap`.

## Pipeline

1. **Feature Matching Visualization**: Loads two views, pre-computed 2D correspondences, and camera intrinsics, then renders side-by-side match overlays.
2. **Fundamental Matrix & RANSAC**: Estimates $F$ via normalized/SVD 8-point estimation with rank-2 enforcement, filters outliers with RANSAC, and plots epipolar lines.
3. **Essential Matrix**: Computes $E = K_2^\top F K_1$ and projects singular values onto $(1, 1, 0)$.
4. **Pose Extraction**: Decomposes $E$ with SVD to generate the four candidate $(R, t)$ configurations.
5. **Linear Triangulation**: Solves $AX = 0$ via SVD for each candidate pose using both $K_1$ and $K_2$.
6. **Cheirality Check & RGB Cloud**: Selects the pose with the most points in front of both cameras ($Z_1 > 0$ and $R_3 X + t_z > 0$) and colors the 3D points from the source image.
7. **Custom Multi-View SfM (`pycolmap`)**: Runs feature extraction, exhaustive matching, incremental mapping, and exports a rotating 3D point-cloud GIF.

## Setup

```bash
pip install -r requirements.txt
```

## Usage
Run the scripts as modules from the repository root so the `src` package resolves.

**Two-view reconstruction** (images, a `.npz` of matched points with `pts1` and `pts2`, and a `.npz` of intrinsics with `K1` and `K2`):
```bash
python -m scripts.run_two_view --img1 path/to/view1.jpg --img2 path/to/view2.jpg \
    --matches path/to/matches.npz --intrinsics path/to/intrinsics.npz
```

**Multi-view SfM with COLMAP** (a folder of images; writes the reconstruction and a rotating point-cloud GIF):
```bash
python -m scripts.run_colmap_scene --images path/to/images --output colmap_output --gif custom_reconstruction.gif
```

## Repository Structure
* `src/epipolar.py`: Fundamental matrix estimation with RANSAC, Essential matrix recovery, and pose decomposition.
* `src/triangulation.py`: Linear triangulation and cheirality-based pose selection.
* `src/visualization.py`: Match overlays, epipolar lines, and colored point cloud plots.
* `scripts/run_two_view.py`: End-to-end two-view pipeline.
* `scripts/run_colmap_scene.py`: Incremental SfM with `pycolmap`.

## Author
**Munkh-Irmuun Munkhbat** · [GitHub](https://github.com/Irmuun25) · [LinkedIn](https://linkedin.com/in/munkh-irmuun-munkhbat)

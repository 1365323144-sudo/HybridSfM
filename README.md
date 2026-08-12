# HybridSfM

HybridSfM is a compact learning project for following the path from calibrated multi-view images to a renderable 3D Gaussian representation.

The repository has two complementary parts:

- **Mini-SfM** is a small, readable implementation of essential-matrix RANSAC, relative pose recovery, triangulation, PnP, tracks, and bundle adjustment.
- **COLMAP and Vanilla 3DGS bridges** make it possible to use the same feature front end with a mature mapper and then optimize its sparse model with the official Gaussian Splatting implementation.

It is intended for studying the handoff between geometry and neural rendering, not as a replacement for COLMAP or a production reconstruction system.

## Pipeline

```text
Calibrated images
  -> SIFT or SuperPoint features
  -> nearest-neighbor or LightGlue matching
  -> Mini-SfM or COLMAP sparse reconstruction
  -> COLMAP cameras.bin / images.bin / points3D.bin
  -> Vanilla 3D Gaussian Splatting
  -> Gaussian PLY, novel-view renders, PSNR / SSIM / LPIPS
```

The sparse SfM PLY contains triangulated 3D points and colors. The final 3DGS PLY is a different representation: each vertex stores a Gaussian center, anisotropic scale, rotation, opacity, and spherical-harmonic appearance coefficients.

## Results Gallery

The images below are exported from the project's own runs. They are kept small
enough for a repository page; full-resolution outputs remain local under `runs/`.

### Feature Matching

SIFT tentative matches after geometric verification on the Rathaus sequence:

![Verified SIFT matches](assets/results/sift_geometry_matches.jpg)

### Sparse Reconstruction

The same SIFT feature and matching front end passed to the educational Mini-SfM
mapper and to COLMAP:

| Mini-SfM | COLMAP |
| --- | --- |
| ![Mini-SfM sparse reconstruction](assets/results/mini_sfm_sparse.jpg) | ![COLMAP sparse reconstruction](assets/results/colmap_sparse.jpg) |

### 3D Gaussian Splatting

Vanilla 3DGS results on the four selected Mip-NeRF 360 scenes. Each pair shows
the rendered test view on the left and the reference image on the right.

![Mip-NeRF 360 3DGS results](assets/results/mipnerf360_3dgs_gallery.jpg)

## What Is Implemented Here

| Area | Components |
| --- | --- |
| Feature front end | OpenCV SIFT, official SuperPoint, nearest-neighbor matching, official LightGlue |
| Classical geometry | Essential matrix, pose disambiguation, DLT triangulation, PnP RANSAC, reprojection checks |
| Mini-SfM | Incremental registration, feature tracks, bundle adjustment, sparse point-cloud export |
| Mature backend | External features and matches written to a COLMAP database through PyCOLMAP |
| Neural rendering bridge | COLMAP model staging plus official Vanilla 3DGS train, render, and metric commands |

## Setup

Python 3.10+ is recommended. Install a CUDA-compatible PyTorch build first, then install this package and the runtime dependencies:

```bash
git clone https://github.com/1365323144-sudo/HybridSfM.git
cd HybridSfM
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
pip install -r requirements.txt
git clone https://github.com/cvg/LightGlue.git external/LightGlue
pip install -e external/LightGlue
```

`SuperPoint + LightGlue` needs the last two commands. The SIFT + nearest-neighbor baseline does not. Official pretrained weights are fetched by LightGlue on first use.

## Calibrated Dataset Format

Mini-SfM experiments use a small YAML manifest with images and calibrated camera files. Paths are relative to the manifest.

```yaml
name: example_scene
images:
  - images/frame_000.png
  - images/frame_001.png
  - images/frame_002.png
cameras:
  - cameras/frame_000.camera
  - cameras/frame_001.camera
  - cameras/frame_002.camera
```

The `.camera` files use the EPFL/Strecha layout: intrinsic matrix, three zero distortion values, world-to-camera rotation stored transposed, camera center, and image width/height. See `docs/data_contracts.md` and `docs/camera_geometry.md` for the exact convention.

## Mini-SfM

Run the educational incremental mapper on a calibrated sequence:

```bash
python -m scripts.run_incremental \
  --config configs/sift_nn.yaml \
  --dataset-manifest path/to/manifest.yaml \
  --output-dir runs/mini_sfm_example
```

The output includes an incremental sparse PLY, a camera/point-cloud plot, and a compressed reconstruction record. It is useful for inspecting the geometry steps, but it deliberately has fewer recovery heuristics than COLMAP.

## Comparing Mini-SfM and COLMAP

The controlled experiment computes one front end and passes its features and matches to both backends. Known intrinsics are fixed for both mappers.

```bash
python -m scripts.run_experiment \
  --dataset-manifest path/to/manifest.yaml \
  --output-dir runs/backend_comparison \
  --overwrite
```

It writes `results.json`, `results.csv`, a short `analysis.md`, native COLMAP models, and Mini-SfM outputs. Use a finite `pair_window` in the YAML config for long sequences; all-pairs matching grows quadratically with the number of images.

## Preparing a COLMAP Model for 3DGS

The official 3DGS trainer consumes an `images/` directory and a COLMAP sparse model under `sparse/0/`. Stage a model produced by the COLMAP backend as follows:

```bash
python -m scripts.prepare_3dgs \
  --model runs/backend_comparison/sift_nn/colmap/model \
  --image-root path/to/images \
  --output-dir runs/scene_3dgs \
  --link-images
```

`--link-images` avoids duplicating large image sets.

## Running Vanilla 3DGS

Clone the official implementation with submodules and install its CUDA extensions in the same environment. The exact compiler and CUDA toolkit must be compatible with the installed PyTorch build.

```bash
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git external/gaussian-splatting
pip install plyfile tqdm joblib lpips
pip install --no-build-isolation external/gaussian-splatting/submodules/simple-knn external/gaussian-splatting/submodules/diff-gaussian-rasterization external/gaussian-splatting/submodules/fused-ssim
```

Then train, render, and evaluate a prepared scene:

```bash
python -m scripts.run_3dgs \
  --source-dir runs/scene_3dgs \
  --output-dir runs/scene_3dgs/model \
  --gs-repo external/gaussian-splatting \
  --iterations 30000
```

The runner invokes the official `train.py`, `render.py`, and `metrics.py`. Results are written to `results.json`; the final Gaussian representation is `point_cloud/iteration_30000/point_cloud.ply`.

## Mip-NeRF 360 Results

Vanilla 3DGS was run for 30,000 iterations on four Mip-NeRF 360 scenes using the dataset-provided COLMAP reconstructions. These numbers validate the 3DGS integration, not the Mini-SfM mapper.

| Scene | PSNR (dB) | SSIM | LPIPS |
| --- | ---: | ---: | ---: |
| bonsai | 32.26 | 0.9468 | 0.1800 |
| garden | 27.37 | 0.8578 | 0.1214 |
| bicycle | 25.17 | 0.7467 | 0.2425 |
| kitchen | 31.36 | 0.9313 | 0.1162 |
| **mean** | **29.04** | **0.8707** | **0.1650** |

The dataset and trained models are intentionally not versioned. See the official [MultiNeRF repository](https://github.com/google-research/multinerf) for dataset information and the [3D Gaussian Splatting repository](https://github.com/graphdeco-inria/gaussian-splatting) for the training implementation.

## Tests

```bash
python -m unittest discover -s tests
```

Most tests cover geometry, data contracts, track handling, and the 3DGS command builders. Tests that require third-party model weights are skipped only when their dependency is unavailable.

## Limitations

- Mini-SfM is intentionally compact and will not match COLMAP on difficult sequences, large camera baselines, or weakly connected views.
- The dataset manifest path targets calibrated image sequences. The Mip-NeRF 360 benchmark uses its supplied COLMAP model directly for 3DGS.
- 3DGS quality depends strongly on camera poses, view coverage, scene dynamics, and photometric consistency.

## License and Credits

The HybridSfM code in this repository is released under the MIT License. LightGlue and the official Gaussian Splatting implementation are external projects with their own licenses and must be installed separately.

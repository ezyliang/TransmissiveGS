# TransmissiveGS: Residual-Guided Disentangled Gaussian Splatting for Transmissive Scene Reconstruction and Rendering

Zhenyu Liang, Xiao Zhang, Tianchao Li, Jack C.P. Cheng, Chi-Keung Tang<br>
The Hong Kong University of Science and Technology<br>
Accepted at NeurIPS 2026 Main Track as oral 🎉

[Paper (arXiv)](https://arxiv.org/abs/2605.10705)

TransmissiveGS reconstructs scenes seen through transmissive surfaces such as glass. It models the scene with two
sets of 2D Gaussians: **reflection Gaussians** that carry the transmissive surface and its near-field reflections, and
**scattering Gaussians** that carry the content behind it. They are composited by a deferred shading function
`I = (1 - R) I_scat + R I_refl`. The two are separated by training in three stages: the scattering Gaussians first fit
the multi-view-consistent content, and the residuals they leave guide the reflection Gaussians. A reflection light field
then models near-field reflections, and a high-frequency regularization keeps fine details.

This repository contains the training and evaluation code. The datasets and the per-scene
configuration files (`configs/<scene>.yaml`) are being prepared and will be released soon.

## Installation

Tested on Ubuntu with CUDA 11.8, an RTX 4090, Python 3.9 and PyTorch 2.0.0.

```bash
git clone https://github.com/ezyliang/TransmissiveGS.git
cd TransmissiveGS

conda create -n TransmissiveGS python=3.9 -y
conda activate TransmissiveGS
pip install "pip<25" setuptools==69.5.1 wheel ninja
pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# CUDA extensions (need the CUDA 11.8 toolkit; set CUDA_HOME if nvcc is not on PATH)
pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git@v0.3.3"
pip install --no-build-isolation submodules/diff-surfel-rasterization
pip install --no-build-isolation submodules/simple-knn
```

The nvdiffrast plugin and the cube-map filtering kernels in `scene/cubemap_filter` are compiled the first time
training starts, which takes a few minutes. Set `TORCH_EXTENSIONS_DIR` to choose where they are cached, and
`TORCH_CUDA_ARCH_LIST` (e.g. `8.9` for an RTX 4090) to compile for your GPU only.

## Data

The datasets are being prepared and will be released soon. The code expects them in the following layout:

```
data/
├── blender_far_field/{bookshelf, car, computer, house}
├── blender_near_field/{pyramid, garage, circle}     # "circle" is the dome scene of the paper
│   └── <scene>/
│       ├── train/*.png, test/*.png                 # 800x600 RGB images
│       ├── transforms_train.json, transforms_test.json
│       ├── points3d.ply                            # initial point cloud
│       └── test_normal/*.png                       # ground-truth normals of the test views (evaluation only)
└── real_world/{compact, hatchback, facade, glazing}
    └── <scene>/
        ├── images/                                 # captured images
        └── sparse/0/                               # COLMAP reconstruction (cameras, images, points3D)
```

The ground-truth normal maps are RGBA PNGs: world-space normals mapped to [0, 1], and an alpha channel that marks
the transmissive surface. They are used only to compute the normal MAE.

The real-world scenes are COLMAP scenes. Every eighth image (sorted by name) is held out for testing. The images
are downsampled by the integer factor `resolution` of the config (4 for compact and hatchback, 2 for facade and
glazing), which gives about 900x560 pixels.

## Training and evaluation

The commands below use the per-scene configuration files `configs/<scene>.yaml`. Options that a configuration file
does not set use the defaults in `arguments/__init__.py`.

One scene (train, render the test views, report the metrics):

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_scene.sh bookshelf            # -> output/bookshelf
```

All Blender scenes: `bash scripts/run_all.sh`. The scene names are `bookshelf car computer house pyramid garage dome`
(Blender) and `compact hatchback facade glazing` (real world).

The same steps by hand:

```bash
python train.py --config configs/bookshelf.yaml -s data/blender_far_field/bookshelf -m output/bookshelf
python render.py -m output/bookshelf
```

Every option in a config file can be overridden on the command line (e.g. `--iterations 20000`). `render.py`
writes `results_test_<iteration>.json` (PSNR, SSIM, LPIPS-VGG and, where ground-truth normals exist, the normal MAE in degrees: mean and per view) and the
rendered maps of every test view to `test/iteration_<iteration>/`. The maps are `render`, `scattering`, `reflection`,
`reflectivity`, `fresnel`, `normal` and `normal_scattering`.

Training writes the following to the model folder:

| Path | Content |
|---|---|
| `point_cloud/iteration_<N>/` | scattering and reflection Gaussians, environment maps, reflection light field |
| `mesh/reflection_<N>.ply` | TSDF mesh of the reflection Gaussians at the end of Stage II and at the end of training |
| `visualize/` | a training view every 1000 iterations: GT, render, I_scat, R·I_refl, normals, R, F, error |
| `events.*` | TensorBoard logs |

### Training schedule

The options that set the stages (default values):

| Option | Value | Meaning |
|---|---|---|
| `stage1_until` | 10000 | Stage I: scattering Gaussians only |
| `forward_shading_until` | 15000 | Stage II: reflection Gaussians are cloned from the scattering Gaussians and shaded with an environment map, per Gaussian until this iteration and per pixel afterwards |
| `stage2_until` | 18000 | end of Stage II; then the reflection light field replaces the environment map (Stage III) |
| `iterations` | 30000 | end of training |

## Results

Produced with this code and the per-scene configuration files. Training is not deterministic; repeated runs differ
by about 0.3 dB in PSNR and 0.5° in MAE.

Blender scenes, test views at 800x600 (MAE: mean angular error of the normals of the reflection Gaussians on the
transmissive surfaces):

| Scene | PSNR | SSIM | LPIPS | MAE (°) |
|---|---|---|---|---|
| bookshelf | 36.99 | 0.984 | 0.030 | 3.00 |
| car | 34.76 | 0.971 | 0.033 | 2.28 |
| computer | 36.96 | 0.981 | 0.025 | 1.18 |
| house | 34.67 | 0.972 | 0.034 | 6.17 |
| pyramid | 33.86 | 0.947 | 0.071 | 6.43 |
| garage | 24.27 | 0.723 | 0.413 | 6.54 |
| dome | 21.01 | 0.702 | 0.232 | 4.05 |

Real-world scenes, held-out test views at the resolution given above (no ground-truth normals, no object masks):

| Scene | PSNR | SSIM | LPIPS |
|---|---|---|---|
| compact | 30.07 | 0.881 | 0.174 |
| hatchback | 27.25 | 0.841 | 0.194 |
| facade | 24.03 | 0.828 | 0.140 |
| glazing | 30.04 | 0.916 | 0.088 |

## Code structure

| Path | Content |
|---|---|
| `train.py`, `render.py` | three-stage training; test-view rendering and evaluation |
| `arguments/` | command-line / config options |
| `configs/` | per-scene settings (to be released) |
| `scene/scattering_gaussians.py`, `scene/reflection_gaussians.py`, `scene/dual_gaussian_model.py` | the dual-Gaussian representation and its optimizer |
| `scene/environment_map.py`, `scene/cubemap_filter/` | prefiltered environment cube map (Stage II) |
| `scene/reflection_light_field.py` | reflection light field Φ_refl (Stage III) |
| `renderer/` | rasterization of the two Gaussian sets and the deferred shading |
| `utils/loss_utils.py` | colour, normal-consistency and high-frequency losses |
| `utils/mesh_utils.py` | TSDF mesh extraction |

## Citation

```bibtex
@inproceedings{liang2026transmissivegs,
  title     = {TransmissiveGS: Residual-Guided Disentangled Gaussian Splatting for Transmissive Scene Reconstruction and Rendering},
  author    = {Liang, Zhenyu and Zhang, Xiao and Li, Tianchao and Cheng, Jack C.P. and Tang, Chi-Keung},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## License and acknowledgements

This code is released for non-commercial research and evaluation use; see [LICENSE.md](LICENSE.md). It builds on
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Inria),
[2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting),
[Ref-Gaussian](https://github.com/fudan-zvg/ref-gaussian) and
[GaussianShader](https://github.com/Asparagus15/GaussianShader). The cube-map filtering kernels and the BSDF look-up table
(`assets/bsdf_256_256.bin`) come from [nvdiffrec](https://github.com/NVlabs/nvdiffrec) (NVIDIA), and texture lookups use
[nvdiffrast](https://github.com/NVlabs/nvdiffrast). The spherical-harmonics constants come from
[PlenOctrees](https://github.com/sxyu/plenoctree), and LPIPS uses [lpips-pytorch](https://github.com/S-aiueo32/lpips-pytorch).
Each of these keeps its own license.

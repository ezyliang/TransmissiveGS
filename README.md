<h1 align="center">TransmissiveGS</h1>

<h3 align="center">Residual-Guided Disentangled Gaussian Splatting for<br>Transmissive Scene Reconstruction and Rendering</h3>

<p align="center">
  Zhenyu Liang, Xiao Zhang, Tianchao Li, Jack C.P. Cheng, Chi-Keung Tang<br>
  The Hong Kong University of Science and Technology<br>
  <b>Accepted at NeurIPS 2026 Main Track as oral 🎉</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.10705"><img src="https://img.shields.io/badge/arXiv-2605.10705-b31b1b.svg" alt="arXiv"></a>
  <img src="https://img.shields.io/badge/NeurIPS%202026-Oral-4b44ce.svg" alt="NeurIPS 2026 Oral">
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/license-non--commercial%20research-lightgrey.svg" alt="License"></a>
</p>

TransmissiveGS reconstructs scenes seen through transmissive surfaces such as glass. It models the scene with two
sets of 2D Gaussians: **reflection Gaussians** that carry the transmissive surface and its near-field reflections, and
**scattering Gaussians** that carry the content behind it. They are composited by a deferred shading function
`I = (1 - R) I_scat + R I_refl`. The two are separated by training in three stages: the scattering Gaussians first fit
the multi-view-consistent content, and the residuals they leave guide the reflection Gaussians. A reflection light field
then models near-field reflections, and a high-frequency regularization keeps fine details.

This repository contains the training and evaluation code. The datasets and the per-scene
configuration files (`configs/<scene>.yaml`) are being prepared and will be released soon.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Pipeline of TransmissiveGS">
</p>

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
├── blender_near_field/{pyramid, garage, dome}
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

### Configuration options

A configuration file lists the options that differ from the defaults in `arguments/__init__.py`. The ones worth
tuning for a new scene, with their default values:

**Data**

| Option | Default | Meaning and effect |
|---|---|---|
| `eval` | false | hold out the test views (Blender: the test split; COLMAP: every eighth image) |
| `white_background` | false | composite on white; set it for object-centric scenes with a transparent background |
| `resolution` | -1 | integer downsampling factor of the images (1, 2, 4, 8); larger is faster and uses less memory but loses detail |

**Schedule.** A larger or more complex scene needs a longer Stage I; shift every later milestone (the densification
ranges and the `*_from_iter` options below) by the same amount.

| Option | Default | Meaning and effect |
|---|---|---|
| `stage1_until` | 10000 | Stage I: scattering Gaussians only. Too short leaves a noisy residual to guide Stage II |
| `forward_shading_until` | 15000 | Stage II: the reflection Gaussians are cloned from the scattering Gaussians and shaded with an environment map, per Gaussian until this iteration and per pixel afterwards |
| `stage2_until` | 18000 | end of Stage II; the reflection light field then replaces the environment map (Stage III). A longer Stage II gives the surface more time to converge |
| `iterations` | 30000 | end of training; more iterations give the reflection light field of Stage III more time |
| `refl_clone_iter` | 0 | clone the reflection Gaussians from this early iteration of Stage I instead of its end; use it when the converged scattering Gaussians keep nothing on the glass itself |

**Learning rates and density control**

| Option | Default | Meaning and effect |
|---|---|---|
| `refl_position_lr_init`, `refl_position_lr_final` | 1.6e-4, 1.6e-6 | position learning rate of the reflection Gaussians. Raise it (up to 10-20x) when the surface has to move far from where the scattering Gaussians left it; lower it if the surface becomes unstable |
| `refl_position_lr_offset` | 0 | iteration from which the decay of that rate is counted. Set it when Stage I is long, otherwise Stage II starts with an already small rate |
| `scat_position_lr_init` | 1.6e-4 | position learning rate of the scattering Gaussians; lower keeps them closer to the initial point cloud |
| `scat_densify_until_iter`, `scat_max_num` | 10000, 3e7 | end of the densification of the scattering Gaussians and their maximum number (memory) |
| `scat_opacity_reset_interval` | 3000 | opacity reset of the scattering Gaussians; shorter removes floaters more aggressively |
| `refl_densify_from_iter`, `refl_densify_until_iter` | 10500, 15000 | densification range of the reflection Gaussians; keep it inside Stage II |
| `refl_densify_grad_threshold` | 2e-4 | higher densifies less, i.e. fewer reflection Gaussians |
| `refl_prune_opacity_threshold` | 0.05 | opacity below which reflection Gaussians are pruned; 0 keeps them all, also on panes that reflect only weakly |

**Losses**

| Option | Default | Meaning and effect |
|---|---|---|
| `lambda_normal_scat`, `scat_normal_from_iter` | 0.05, 5000 | normal consistency of the scattering Gaussians and its start. Higher or earlier gives smoother geometry behind the glass but may remove thin structures |
| `lambda_normal_refl`, `refl_normal_from_iter` | 0.1, 10500 | normal consistency of the reflection Gaussians, starting shortly after `stage1_until`. Higher gives a smoother transmissive surface; too high flattens curved glass and bridges it to its surroundings |
| `lambda_hf` | 5.0 | high-frequency loss of Stage III. Higher gives sharper reflections and details; too high adds noise |

**Residual guidance in Stage II** (all off by default). These options help where the transmissive surface leaves
little photometric evidence of its own, e.g. real-world captures. The guided region is where the Stage I residual
`I_GT - I_scat` is large.

| Option | Meaning and effect |
|---|---|
| `refl_normal_residual_threshold` | restrict the normal consistency of the reflection Gaussians to the guided region (weight 0 below the threshold, 1 above twice the threshold). Lower covers weaker reflections but also more of the diffuse surroundings; typical values are 0.006-0.025 |
| `refl_normal_residual_radius`, `refl_normal_residual_floor` | extend the guided region in 3D to Gaussians within this radius (fraction of the camera extent) whose own residual reaches the floor; increase to cover parts that reflect weakly |
| `refl_normal_weight_outside` | weight of the normal consistency outside the guided region; a small value keeps the diffuse surfaces smooth |
| `refl_fix_residual_below`, `refl_fix_reflectivity` | reflection Gaussians cloned where the residual is below this value keep their inherited geometry (and, with the flag, `R ≈ 0`). Raise it if they drift on diffuse surfaces; lower it if parts of the glass stay frozen |
| `refl_basin_margin`, `refl_basin_min_width`, `refl_basin_radius` | basin guidance: regions that the scattering Gaussians reconstruct behind a nearer enclosing rim (the content seen through a pane) also count as guided. A smaller margin (relative disparity gap) detects shallower basins; the minimum width (fraction of the image width) ignores narrow gaps; the radius (multiple of the camera extent) ignores the far background |
| `lambda_anchor_refl` | outside the guided region the reflection Gaussians must not lie in front of the scattering Gaussians. Raise it if the surface inflates or floaters appear |
| `lambda_floor_refl` | inside the guided region the reflection Gaussians must not lie behind the scattering Gaussians. Raise it if the surface caves in |
| `lambda_rim_refl`, `refl_rim_gap` | for glazing made of several panes: additionally ties the reflection Gaussians to the frames between the basins, so every pane keeps its own orientation |
| `lambda_smooth_refl`, `refl_smooth_guide` | smoothness of the normals of the reflection Gaussians in the basins (with the flag: in the whole guided region). Raise it to close panes that leave no evidence; too high rounds off creases |
| `lambda_curv_refl`, `refl_curv_scales` | piecewise planarity of the reflection Gaussians in the guided region, on this many octaves of an image pyramid. Raise it to remove pits and steps; more octaves act across wider regions |
| `refl_freeze_opacity` | Stage III also freezes the opacity of the reflection Gaussians; set it if the content behind a pane reappears in the normals |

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

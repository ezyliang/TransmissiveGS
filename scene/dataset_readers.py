#
# TransmissiveGS: Residual-Guided Disentangled Gaussian Splatting for
# Transmissive Scene Reconstruction and Rendering (NeurIPS 2026)
#
# Copyright (C) 2026, Zhenyu Liang, Xiao Zhang, Tianchao Li, Jack C.P. Cheng, Chi-Keung Tang,
# The Hong Kong University of Science and Technology. All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# Derived from 3D Gaussian Splatting, Copyright (C) 2023, Inria, GRAPHDECO research group
# (https://team.inria.fr/graphdeco), distributed under the same license terms.
#

"""Readers for Blender (NeRF-synthetic format) and COLMAP scenes."""

import json
import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

from scene.colmap_loader import (read_extrinsics_text, read_intrinsics_text, qvec2rotmat, read_extrinsics_binary,
                                 read_intrinsics_binary, read_points3D_binary, read_points3D_text)
from utils.graphics_utils import BasicPointCloud, get_world2view, focal2fov, fov2focal
from utils.sh_utils import SH2RGB


class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    K: np.array
    FovY: float
    FovX: float
    image: Image.Image
    image_path: str
    image_name: str
    width: int
    height: int


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str


def get_nerfpp_norm(cam_infos):
    """Centre and radius (1.1 x the largest distance to the mean camera centre) of the camera rig."""
    cam_centers = []
    for cam in cam_infos:
        C2W = np.linalg.inv(get_world2view(cam.R, cam.T))
        cam_centers.append(C2W[:3, 3:4])
    cam_centers = np.hstack(cam_centers)
    center = np.mean(cam_centers, axis=1, keepdims=True)
    diagonal = np.max(np.linalg.norm(cam_centers - center, axis=0, keepdims=True))
    return {"translate": -center.flatten(), "radius": diagonal * 1.1}


def fetch_ply(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    try:
        colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
        normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    except (ValueError, KeyError):
        print('Point cloud has no colour / normal attributes, using random values')
        colors = np.random.rand(*positions.shape) / 255.0
        normals = np.random.rand(*positions.shape)
        normals = normals / np.linalg.norm(normals, axis=-1, keepdims=True)
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def store_ply(path, xyz, rgb):
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    elements = np.empty(xyz.shape[0], dtype=dtype)
    elements[:] = list(map(tuple, np.concatenate((xyz, np.zeros_like(xyz), rgb), axis=1)))
    PlyData([PlyElement.describe(elements, 'vertex')]).write(path)


# ---------------------------------------------------------------------------------------------------- COLMAP
def read_colmap_cameras(cam_extrinsics, cam_intrinsics, images_folder):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\rReading camera {}/{}'.format(idx + 1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height, width = intr.height, intr.width
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):   # radial distortion of SIMPLE_RADIAL is ignored
            fx = fy = intr.params[0]
            cx, cy = intr.params[1], intr.params[2]
        elif intr.model == "PINHOLE":
            fx, fy = intr.params[0], intr.params[1]
            cx, cy = intr.params[2], intr.params[3]
        else:
            raise ValueError(f"COLMAP camera model {intr.model} not handled: only undistorted (PINHOLE / "
                             f"SIMPLE_PINHOLE) cameras are supported")
        FovY, FovX = focal2fov(fy, height), focal2fov(fx, width)
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(image_path)
        K[:2] *= image.size[0] / width   # the images may have been resized after running COLMAP

        cam_infos.append(CameraInfo(uid=intr.id, R=R, T=T, K=K, FovY=FovY, FovX=FovX, image=image,
                                    image_path=image_path, image_name=image_name, width=width, height=height))
    sys.stdout.write('\n')
    return cam_infos


def read_colmap_scene_info(path, images, eval, llffhold=8):
    """COLMAP scene; with `eval`, every `llffhold`-th image (sorted by name) is held out for testing."""
    try:
        cam_extrinsics = read_extrinsics_binary(os.path.join(path, "sparse/0", "images.bin"))
        cam_intrinsics = read_intrinsics_binary(os.path.join(path, "sparse/0", "cameras.bin"))
    except FileNotFoundError:
        cam_extrinsics = read_extrinsics_text(os.path.join(path, "sparse/0", "images.txt"))
        cam_intrinsics = read_intrinsics_text(os.path.join(path, "sparse/0", "cameras.txt"))

    cam_infos = read_colmap_cameras(cam_extrinsics, cam_intrinsics, os.path.join(path, images or "images"))
    cam_infos = sorted(cam_infos, key=lambda x: x.image_name)
    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos, test_cam_infos = cam_infos, []

    ply_path = os.path.join(path, "sparse/0/points3D.ply")
    if not os.path.exists(ply_path):
        print("Converting points3D.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _ = read_points3D_binary(os.path.join(path, "sparse/0/points3D.bin"))
        except FileNotFoundError:
            xyz, rgb, _ = read_points3D_text(os.path.join(path, "sparse/0/points3D.txt"))
        store_ply(ply_path, xyz, rgb)

    return SceneInfo(point_cloud=fetch_ply(ply_path), train_cameras=train_cam_infos, test_cameras=test_cam_infos,
                     nerf_normalization=get_nerfpp_norm(train_cam_infos), ply_path=ply_path)


# ---------------------------------------------------------------------------------------------------- Blender
def read_cameras_from_transforms(path, transformsfile, white_background, extension=".png"):
    """Cameras of a NeRF-synthetic `transforms_*.json`; RGBA images are composited over the background colour."""
    cam_infos = []
    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
    fovx = contents["camera_angle_x"]
    bg = np.array([1, 1, 1]) if white_background else np.array([0, 0, 0])

    for idx, frame in enumerate(contents["frames"]):
        image_path = os.path.join(path, frame["file_path"] + extension)

        # NeRF 'transform_matrix' is camera-to-world in OpenGL/Blender axes (Y up, Z back); convert to COLMAP axes
        c2w = np.array(frame["transform_matrix"])
        c2w[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3, :3])   # stored transposed, as expected by the CUDA rasterizer (glm)
        T = w2c[:3, 3]

        im_data = np.array(Image.open(image_path).convert("RGBA")) / 255.0
        arr = im_data[:, :, :3] * im_data[:, :, 3:4] + bg * (1 - im_data[:, :, 3:4])
        image = Image.fromarray(np.array(arr * 255.0, dtype=np.byte), "RGB")

        W, H = image.size
        focal = fov2focal(fovx, W)
        K = np.array([[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]])
        cam_infos.append(CameraInfo(uid=idx, R=R, T=T, K=K, FovY=focal2fov(focal, H), FovX=fovx, image=image,
                                    image_path=image_path, image_name=Path(image_path).stem, width=W, height=H))
    return cam_infos


def read_blender_scene_info(path, white_background, eval, extension=".png"):
    """Blender scene with transforms_train.json / transforms_test.json and an initial point cloud points3d.ply."""
    print("Reading Training Transforms")
    train_cam_infos = read_cameras_from_transforms(path, "transforms_train.json", white_background, extension)
    print("Reading Test Transforms")
    test_cam_infos = read_cameras_from_transforms(path, "transforms_test.json", white_background, extension)
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        store_ply(ply_path, xyz, SH2RGB(shs) * 255)

    return SceneInfo(point_cloud=fetch_ply(ply_path), train_cameras=train_cam_infos, test_cameras=test_cam_infos,
                     nerf_normalization=get_nerfpp_norm(train_cam_infos), ply_path=ply_path)


scene_load_type_callbacks = {
    "Colmap": read_colmap_scene_info,
    "Blender": read_blender_scene_info,
}

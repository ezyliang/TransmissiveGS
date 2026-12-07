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
# Derived from 2D Gaussian Splatting (https://github.com/hbb1/2d-gaussian-splatting),
# Copyright (C) 2024, ShanghaiTech, SVIP research group, distributed under the same license terms.
#

"""TSDF fusion of rendered depth maps into a triangle mesh (2DGS mesh extraction)."""

import copy

import numpy as np
import open3d as o3d
import torch
from tqdm import tqdm


def _open3d_camera(camera):
    W, H = camera.image_width, camera.image_height
    ndc2pix = torch.tensor([
        [W / 2, 0, 0, (W - 1) / 2],
        [0, H / 2, 0, (H - 1) / 2],
        [0, 0, 0, 1]]).float().cuda().T
    intrins = (camera.projection_matrix @ ndc2pix)[:3, :3].T
    intrinsic = o3d.camera.PinholeCameraIntrinsic(width=W, height=H, cx=intrins[0, 2].item(), cy=intrins[1, 2].item(),
                                                  fx=intrins[0, 0].item(), fy=intrins[1, 1].item())
    extrinsic = np.asarray((camera.world_view_transform.T).cpu().numpy())
    return intrinsic, extrinsic


def _focus_point(poses):
    """Point closest to the optical axes of all cameras (poses: (N, 3, 4) camera-to-world)."""
    directions, origins = poses[:, :3, 2:3], poses[:, :3, 3:4]
    m = np.eye(3) - directions * np.transpose(directions, [0, 2, 1])
    mt_m = np.transpose(m, [0, 2, 1]) @ m
    return np.linalg.inv(mt_m.mean(0)) @ (mt_m @ origins).mean(0)[:, 0]


def bounding_radius(cameras):
    """Smallest distance between a camera centre and the common focus point of all cameras."""
    c2ws = np.array([np.linalg.inv(np.asarray((cam.world_view_transform.T).cpu().numpy())) for cam in cameras])
    poses = c2ws[:, :3, :] @ np.diag([1, -1, -1, 1])
    center = _focus_point(poses)
    return np.linalg.norm(c2ws[:, :3, 3] - center, axis=-1).min()


@torch.no_grad()
def extract_mesh_tsdf(cameras, render_fn, mesh_res=512, num_cluster=1):
    """Fuse the colour / depth maps returned by `render_fn(camera) -> (rgb (3, H, W), depth (1, H, W))` into a mesh.

    The truncation depth is twice the bounding radius of the cameras, the voxel size depth_trunc / mesh_res and the
    SDF truncation five voxels. Only the `num_cluster` largest connected components are kept."""
    depth_trunc = 2.0 * bounding_radius(cameras)
    voxel_size = depth_trunc / mesh_res
    sdf_trunc = 5.0 * voxel_size
    print(f"TSDF fusion (voxel_size {voxel_size:.5f}, sdf_trunc {sdf_trunc:.5f}, depth_trunc {depth_trunc:.3f})")
    volume = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=voxel_size, sdf_trunc=sdf_trunc,
                                                          color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for camera in tqdm(cameras, desc="TSDF integration"):
        rgb, depth = render_fn(camera)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.asarray(rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255, order="C",
                                          dtype=np.uint8)),
            o3d.geometry.Image(np.asarray(depth.permute(1, 2, 0).cpu().numpy(), order="C")),
            depth_trunc=depth_trunc, convert_rgb_to_intensity=False, depth_scale=1.0)
        intrinsic, extrinsic = _open3d_camera(camera)
        volume.integrate(rgbd, intrinsic=intrinsic, extrinsic=extrinsic)
    return keep_largest_clusters(volume.extract_triangle_mesh(), num_cluster)


def keep_largest_clusters(mesh, num_cluster=1):
    """Keep the `num_cluster` largest connected components (and none with fewer than 50 triangles)."""
    mesh_0 = copy.deepcopy(mesh)
    triangle_clusters, cluster_n_triangles, _ = mesh_0.cluster_connected_triangles()
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    n_cluster = max(np.sort(cluster_n_triangles.copy())[-num_cluster], 50)
    mesh_0.remove_triangles_by_mask(cluster_n_triangles[triangle_clusters] < n_cluster)
    mesh_0.remove_unreferenced_vertices()
    mesh_0.remove_degenerate_triangles()
    print(f"mesh vertices: {len(mesh.vertices)} -> {len(mesh_0.vertices)} after keeping {num_cluster} cluster(s)")
    return mesh_0

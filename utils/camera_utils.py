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

"""Creation of Camera objects from the dataset readers' CameraInfo records."""

import numpy as np

from scene.cameras import Camera
from utils.general_utils import pil_to_torch
from utils.graphics_utils import fov2focal


def load_camera(args, uid, cam_info):
    """Load one camera, resizing its image according to `args.resolution`.

    resolution in {1, 2, 4, 8}: downscale by that factor; -1: keep the original size;
    any other value: target width in pixels."""
    orig_w, orig_h = cam_info.image.size
    if args.resolution in [1, 2, 4, 8]:
        scale = float(args.resolution)
        resolution = round(orig_w / scale), round(orig_h / scale)
    else:
        scale = 1.0 if args.resolution == -1 else orig_w / args.resolution
        resolution = (int(orig_w / scale), int(orig_h / scale))

    K = cam_info.K.copy()
    K[:2] = K[:2] / scale
    gt_image = pil_to_torch(cam_info.image, resolution)[:3]

    return Camera(uid=uid, R=cam_info.R, T=cam_info.T, FoVx=cam_info.FovX, FoVy=cam_info.FovY, K=K,
                  image=gt_image, image_name=cam_info.image_name, data_device=args.data_device)


def camera_list_from_cam_infos(cam_infos, args):
    return [load_camera(args, uid, c) for uid, c in enumerate(cam_infos)]


def camera_to_json(uid, camera):
    """Camera pose and focal lengths in the cameras.json format of 3DGS."""
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0
    W2C = np.linalg.inv(Rt)
    return {
        'id': uid,
        'img_name': camera.image_name,
        'width': camera.width,
        'height': camera.height,
        'position': W2C[:3, 3].tolist(),
        'rotation': [x.tolist() for x in W2C[:3, :3]],
        'fy': fov2focal(camera.FovY, camera.height),
        'fx': fov2focal(camera.FovX, camera.width),
    }

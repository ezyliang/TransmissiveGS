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

"""Scene: cameras of a dataset plus the dual-Gaussian model that is trained on them."""

import json
import os
import random
import shutil

from scene.dataset_readers import scene_load_type_callbacks
from scene.dual_gaussian_model import DualGaussianModel
from utils.camera_utils import camera_list_from_cam_infos, camera_to_json
from utils.system_utils import search_for_max_iteration


class Scene:
    def __init__(self, args, model: DualGaussianModel, load_iteration=None, shuffle=True):
        """Read the dataset at `args.source_path`; initialise `model` from the point cloud, or load the checkpoint
        `point_cloud/iteration_<load_iteration>` of `args.model_path` (-1: latest)."""
        self.model_path = args.model_path
        self.model = model
        self.loaded_iter = None
        if load_iteration:
            self.loaded_iter = (search_for_max_iteration(os.path.join(self.model_path, "point_cloud"))
                                if load_iteration == -1 else load_iteration)
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        if os.path.exists(os.path.join(args.source_path, "sparse")):
            scene_info = scene_load_type_callbacks["Colmap"](args.source_path, args.images, args.eval)
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            print("Found transforms_train.json file, assuming Blender data set!")
            scene_info = scene_load_type_callbacks["Blender"](args.source_path, args.white_background, args.eval)
        else:
            raise ValueError(f"Could not recognize scene type of {args.source_path}")

        if not self.loaded_iter:
            shutil.copyfile(scene_info.ply_path, os.path.join(self.model_path, "input.ply"))
            cam_list = list(scene_info.test_cameras) + list(scene_info.train_cameras)
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump([camera_to_json(i, cam) for i, cam in enumerate(cam_list)], file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)
            random.shuffle(scene_info.test_cameras)

        self.cameras_extent = scene_info.nerf_normalization["radius"]
        print("Loading Training Cameras")
        self.train_cameras = camera_list_from_cam_infos(scene_info.train_cameras, args)
        print("Loading Test Cameras")
        self.test_cameras = camera_list_from_cam_infos(scene_info.test_cameras, args)

        if self.loaded_iter:
            self.model.load(os.path.join(self.model_path, "point_cloud", "iteration_" + str(self.loaded_iter)), args)
        else:
            self.model.create_from_pcd(scene_info.point_cloud, self.cameras_extent, args)

    def save(self, iteration):
        self.model.save(os.path.join(self.model_path, "point_cloud", "iteration_{}".format(iteration)))

    def get_train_cameras(self):
        return self.train_cameras

    def get_test_cameras(self):
        return self.test_cameras

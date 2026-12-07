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
# (https://team.inria.fr/graphdeco), distributed under the same license terms. The readers follow
# https://github.com/colmap/colmap/blob/dev/scripts/python/read_write_model.py
#

"""Readers for COLMAP sparse reconstructions (cameras, images, points3D in binary or text format)."""

import collections
import struct

import numpy as np

CameraModel = collections.namedtuple("CameraModel", ["model_id", "model_name", "num_params"])
Camera = collections.namedtuple("Camera", ["id", "model", "width", "height", "params"])
Image = collections.namedtuple("Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])
CAMERA_MODELS = {
    CameraModel(model_id=0, model_name="SIMPLE_PINHOLE", num_params=3),
    CameraModel(model_id=1, model_name="PINHOLE", num_params=4),
    CameraModel(model_id=2, model_name="SIMPLE_RADIAL", num_params=4),
    CameraModel(model_id=3, model_name="RADIAL", num_params=5),
    CameraModel(model_id=4, model_name="OPENCV", num_params=8),
    CameraModel(model_id=5, model_name="OPENCV_FISHEYE", num_params=8),
    CameraModel(model_id=6, model_name="FULL_OPENCV", num_params=12),
    CameraModel(model_id=7, model_name="FOV", num_params=5),
    CameraModel(model_id=8, model_name="SIMPLE_RADIAL_FISHEYE", num_params=4),
    CameraModel(model_id=9, model_name="RADIAL_FISHEYE", num_params=5),
    CameraModel(model_id=10, model_name="THIN_PRISM_FISHEYE", num_params=12)
}
CAMERA_MODEL_IDS = {camera_model.model_id: camera_model for camera_model in CAMERA_MODELS}


def qvec2rotmat(qvec):
    """Rotation matrix of a unit quaternion (w, x, y, z)."""
    return np.array([
        [1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2]])


def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    """Read and unpack the next `num_bytes` bytes of a binary file."""
    return struct.unpack(endian_character + format_char_sequence, fid.read(num_bytes))


def _data_lines(path):
    with open(path, "r") as fid:
        for line in fid:
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                yield line


def read_points3D_text(path):
    xyzs, rgbs, errors = [], [], []
    for line in _data_lines(path):
        elems = line.split()
        xyzs.append(tuple(map(float, elems[1:4])))
        rgbs.append(tuple(map(int, elems[4:7])))
        errors.append(float(elems[7]))
    return np.array(xyzs, dtype=np.float64), np.array(rgbs, dtype=np.float64), np.array(errors)[:, None]


def read_points3D_binary(path_to_model_file):
    with open(path_to_model_file, "rb") as fid:
        num_points = read_next_bytes(fid, 8, "Q")[0]
        xyzs = np.empty((num_points, 3))
        rgbs = np.empty((num_points, 3))
        errors = np.empty((num_points, 1))
        for p_id in range(num_points):
            properties = read_next_bytes(fid, num_bytes=43, format_char_sequence="QdddBBBd")
            xyzs[p_id] = np.array(properties[1:4])
            rgbs[p_id] = np.array(properties[4:7])
            errors[p_id] = np.array(properties[7])
            track_length = read_next_bytes(fid, num_bytes=8, format_char_sequence="Q")[0]
            fid.seek(8 * track_length, 1)   # skip the track (image id, point2D index) pairs
    return xyzs, rgbs, errors


def read_intrinsics_text(path):
    cameras = {}
    for line in _data_lines(path):
        elems = line.split()
        camera_id = int(elems[0])
        cameras[camera_id] = Camera(id=camera_id, model=elems[1], width=int(elems[2]), height=int(elems[3]),
                                    params=np.array(tuple(map(float, elems[4:]))))
    return cameras


def read_intrinsics_binary(path_to_model_file):
    cameras = {}
    with open(path_to_model_file, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_id, model_id, width, height = read_next_bytes(fid, num_bytes=24, format_char_sequence="iiQQ")
            num_params = CAMERA_MODEL_IDS[model_id].num_params
            params = read_next_bytes(fid, num_bytes=8 * num_params, format_char_sequence="d" * num_params)
            cameras[camera_id] = Camera(id=camera_id, model=CAMERA_MODEL_IDS[model_id].model_name, width=width,
                                        height=height, params=np.array(params))
        assert len(cameras) == num_cameras
    return cameras


def read_extrinsics_binary(path_to_model_file):
    images = {}
    with open(path_to_model_file, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            properties = read_next_bytes(fid, num_bytes=64, format_char_sequence="idddddddi")
            image_id, camera_id = properties[0], properties[8]
            image_name = ""
            current_char = read_next_bytes(fid, 1, "c")[0]
            while current_char != b"\x00":   # null-terminated image name
                image_name += current_char.decode("utf-8")
                current_char = read_next_bytes(fid, 1, "c")[0]
            num_points2D = read_next_bytes(fid, num_bytes=8, format_char_sequence="Q")[0]
            x_y_id_s = read_next_bytes(fid, num_bytes=24 * num_points2D, format_char_sequence="ddq" * num_points2D)
            images[image_id] = Image(id=image_id, qvec=np.array(properties[1:5]), tvec=np.array(properties[5:8]),
                                     camera_id=camera_id, name=image_name,
                                     xys=np.column_stack([tuple(map(float, x_y_id_s[0::3])),
                                                          tuple(map(float, x_y_id_s[1::3]))]),
                                     point3D_ids=np.array(tuple(map(int, x_y_id_s[2::3]))))
    return images


def read_extrinsics_text(path):
    images = {}
    with open(path, "r") as fid:
        content = fid.read().splitlines()
    i = 0
    while i < len(content):
        line = content[i].strip()
        i += 1
        if len(line) == 0 or line[0] == "#":
            continue
        elems = line.split()
        image_id = int(elems[0])
        points = content[i].split() if i < len(content) else []   # the points2D line may be empty
        i += 1
        images[image_id] = Image(id=image_id, qvec=np.array(tuple(map(float, elems[1:5]))),
                                 tvec=np.array(tuple(map(float, elems[5:8]))), camera_id=int(elems[8]),
                                 name=elems[9],
                                 xys=np.column_stack([tuple(map(float, points[0::3])), tuple(map(float, points[1::3]))]),
                                 point3D_ids=np.array(tuple(map(int, points[2::3]))))
    return images

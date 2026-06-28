import math

import torch
import torch.nn.functional as F


def rotation_6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    a1 = x[..., 0:3]
    a2 = x[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)


def identity_rotation_6d(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    eye = torch.eye(3, device=device, dtype=dtype)
    return matrix_to_rotation_6d(eye)


def box_vertices(scale: torch.Tensor) -> torch.Tensor:
    device = scale.device
    dtype = scale.dtype
    corners = torch.tensor(
        [
            [-0.5, -0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, 0.5, 0.5],
            [0.5, -0.5, -0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, -0.5],
            [0.5, 0.5, 0.5],
        ],
        device=device,
        dtype=dtype,
    )
    return corners.unsqueeze(0) * scale.unsqueeze(-2)


def world_box_vertices(center: torch.Tensor, rotation_6d: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    local = box_vertices(scale)
    rotation = rotation_6d_to_matrix(rotation_6d)
    rotated = local @ rotation.transpose(-1, -2)
    return rotated + center.unsqueeze(-2)


def transform_world_to_camera(points_world: torch.Tensor, camera_position: torch.Tensor, camera_rotation_6d: torch.Tensor) -> torch.Tensor:
    rotation = rotation_6d_to_matrix(camera_rotation_6d)
    translated = points_world - camera_position.unsqueeze(-2)
    return translated @ rotation


def project_points(points_camera: torch.Tensor, fov_degrees: float, image_size: int, near_plane: float) -> tuple[torch.Tensor, torch.Tensor]:
    tan_half = math.tan(math.radians(fov_degrees) * 0.5)
    z = points_camera[..., 2].clamp(min=near_plane)
    x_ndc = points_camera[..., 0] / (z * tan_half)
    y_ndc = points_camera[..., 1] / (z * tan_half)
    x_pix = (x_ndc + 1.0) * 0.5 * (image_size - 1)
    y_pix = (1.0 - (y_ndc + 1.0) * 0.5) * (image_size - 1)
    points_2d = torch.stack((x_pix, y_pix), dim=-1)
    visible = (
        (points_camera[..., 2] > near_plane)
        & (x_ndc >= -1.0)
        & (x_ndc <= 1.0)
        & (y_ndc >= -1.0)
        & (y_ndc <= 1.0)
    )
    return points_2d, visible


def project_boxes(
    camera_position: torch.Tensor,
    camera_rotation_6d: torch.Tensor,
    object_center: torch.Tensor,
    object_rotation_6d: torch.Tensor,
    object_scale: torch.Tensor,
    image_size: int,
    fov_degrees: float,
    near_plane: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, frames, _ = camera_position.shape
    objects = object_center.shape[1]

    world_vertices = world_box_vertices(
        object_center.reshape(batch * objects, 3),
        object_rotation_6d.reshape(batch * objects, 6),
        object_scale.reshape(batch * objects, 3),
    ).reshape(batch, objects, 8, 3)

    world_vertices = world_vertices.unsqueeze(1).expand(batch, frames, objects, 8, 3)
    camera_position = camera_position.unsqueeze(2).expand(batch, frames, objects, 3)
    camera_rotation_6d = camera_rotation_6d.unsqueeze(2).expand(batch, frames, objects, 6)

    camera_vertices = transform_world_to_camera(
        world_vertices.reshape(batch * frames * objects, 8, 3),
        camera_position.reshape(batch * frames * objects, 3),
        camera_rotation_6d.reshape(batch * frames * objects, 6),
    ).reshape(batch, frames, objects, 8, 3)

    projected, visible_vertices = project_points(
        camera_vertices.reshape(batch * frames * objects, 8, 3),
        fov_degrees=fov_degrees,
        image_size=image_size,
        near_plane=near_plane,
    )
    projected = projected.reshape(batch, frames, objects, 8, 2)
    visible_vertices = visible_vertices.reshape(batch, frames, objects, 8)

    x_min = projected[..., 0].amin(dim=-1)
    y_min = projected[..., 1].amin(dim=-1)
    x_max = projected[..., 0].amax(dim=-1)
    y_max = projected[..., 1].amax(dim=-1)
    boxes = torch.stack((x_min, y_min, x_max, y_max), dim=-1)
    visibility = visible_vertices.any(dim=-1).float()
    boxes = boxes.clamp(min=0.0, max=float(image_size - 1))
    return boxes, visibility


def soft_box_masks(boxes: torch.Tensor, image_size: int, softness: float = 4.0) -> torch.Tensor:
    device = boxes.device
    dtype = boxes.dtype
    coords = torch.arange(image_size, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    xx = xx.view(1, 1, 1, image_size, image_size)
    yy = yy.view(1, 1, 1, image_size, image_size)

    x1 = boxes[..., 0].unsqueeze(-1).unsqueeze(-1)
    y1 = boxes[..., 1].unsqueeze(-1).unsqueeze(-1)
    x2 = boxes[..., 2].unsqueeze(-1).unsqueeze(-1)
    y2 = boxes[..., 3].unsqueeze(-1).unsqueeze(-1)

    left = torch.sigmoid((xx - x1) / softness)
    right = torch.sigmoid((x2 - xx) / softness)
    top = torch.sigmoid((yy - y1) / softness)
    bottom = torch.sigmoid((y2 - yy) / softness)
    return left * right * top * bottom

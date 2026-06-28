import torch
from torch import nn

from .config import Box3DConfig
from .geometry import identity_rotation_6d, project_boxes, soft_box_masks, world_box_vertices


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FrameEncoder(nn.Module):
    def __init__(self, config: Box3DConfig):
        super().__init__()
        self.mlp = MLP(config.frame_feature_dim, config.frame_hidden_dim, config.frame_hidden_dim)

    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        pooled = frame_features.mean(dim=(-1, -2))
        return self.mlp(pooled)


class TemporalTransformer(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, layers: int):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class CameraPoseNetwork(nn.Module):
    def __init__(self, config: Box3DConfig):
        super().__init__()
        self.temporal = TemporalTransformer(config.frame_hidden_dim, config.temporal_heads, config.temporal_layers)
        self.head = MLP(config.frame_hidden_dim, config.camera_mlp_dim, 9)

    def forward(self, frame_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, frames, _ = frame_tokens.shape
        encoded = self.temporal(frame_tokens)
        camera_params = self.head(encoded)
        pred_positions = camera_params[..., :3]
        pred_rotations = camera_params[..., 3:]

        positions = pred_positions.clone()
        rotations = pred_rotations.clone()
        positions[:, 0] = positions.new_tensor([0.0, 0.0, -1.0])
        rotations[:, 0] = identity_rotation_6d(positions.device, positions.dtype)

        if frames > 1:
            positions[:, 1:] = positions[:, 1:] + positions[:, :1]

        return positions, rotations


class MaskEncoder(nn.Module):
    def __init__(self, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, output_dim),
        )

    def forward(self, masks: torch.Tensor) -> torch.Tensor:
        return self.net(masks)


class ObjectTrackEncoder(nn.Module):
    def __init__(self, config: Box3DConfig):
        super().__init__()
        self.mask_encoder = MaskEncoder(config.mask_embedding_dim)
        input_dim = 4 + 1 + config.mask_embedding_dim + config.object_feature_dim + config.frame_hidden_dim
        self.input_proj = nn.Linear(input_dim, config.track_hidden_dim)
        self.temporal = TemporalTransformer(config.track_hidden_dim, config.track_heads, config.track_layers)

    def forward(
        self,
        boxes: torch.Tensor,
        masks: torch.Tensor,
        object_features: torch.Tensor,
        frame_positional: torch.Tensor,
    ) -> torch.Tensor:
        batch, frames, objects, height, width = masks.shape
        flat_masks = masks.reshape(batch * frames * objects, 1, height, width)
        mask_embed = self.mask_encoder(flat_masks).reshape(batch, frames, objects, -1)
        areas = masks.float().mean(dim=(-1, -2), keepdim=False).unsqueeze(-1)
        frame_pos = frame_positional.unsqueeze(2).expand(batch, frames, objects, frame_positional.shape[-1])
        track_tokens = torch.cat((boxes, areas, mask_embed, object_features, frame_pos), dim=-1)
        track_tokens = self.input_proj(track_tokens)

        tokens = track_tokens.permute(0, 2, 1, 3).reshape(batch * objects, frames, -1)
        encoded = self.temporal(tokens)
        return encoded.mean(dim=1).reshape(batch, objects, -1)


class Object3DLayoutDecoder(nn.Module):
    def __init__(self, config: Box3DConfig):
        super().__init__()
        self.head = MLP(config.track_hidden_dim, config.object_mlp_dim, 12)
        self.config = config

    def forward(self, track_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        params = self.head(track_features)
        center = params[..., :3]
        rotation_6d = params[..., 3:9]
        scale_raw = params[..., 9:]
        scale = self.config.min_scale + (self.config.max_scale - self.config.min_scale) * torch.sigmoid(scale_raw)
        return center, rotation_6d, scale


class PrimitiveShapeDecoder(nn.Module):
    def forward(
        self,
        object_centers: torch.Tensor,
        object_rotations_6d: torch.Tensor,
        object_scales: torch.Tensor,
    ) -> torch.Tensor:
        batch, objects, _ = object_centers.shape
        return world_box_vertices(
            object_centers.reshape(batch * objects, 3),
            object_rotations_6d.reshape(batch * objects, 6),
            object_scales.reshape(batch * objects, 3),
        ).reshape(batch, objects, 8, 3)


class ProjectionRenderer(nn.Module):
    def __init__(self, config: Box3DConfig):
        super().__init__()
        self.config = config

    def forward(
        self,
        camera_positions: torch.Tensor,
        camera_rotations_6d: torch.Tensor,
        object_centers: torch.Tensor,
        object_rotations_6d: torch.Tensor,
        object_scales: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        projected_boxes, projected_visibility = project_boxes(
            camera_position=camera_positions,
            camera_rotation_6d=camera_rotations_6d,
            object_center=object_centers,
            object_rotation_6d=object_rotations_6d,
            object_scale=object_scales,
            image_size=self.config.image_size,
            fov_degrees=self.config.fov_degrees,
            near_plane=self.config.near_plane,
        )
        projected_masks = soft_box_masks(projected_boxes, image_size=self.config.image_size)
        return projected_boxes, projected_masks, projected_visibility


class Box3DModel(nn.Module):
    def __init__(self, config: Box3DConfig):
        super().__init__()
        self.config = config
        self.frame_encoder = FrameEncoder(config)
        self.camera_net = CameraPoseNetwork(config)
        self.object_encoder = ObjectTrackEncoder(config)
        self.object_decoder = Object3DLayoutDecoder(config)
        self.shape_decoder = PrimitiveShapeDecoder()
        self.renderer = ProjectionRenderer(config)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        frame_features = batch["frame_features"]
        object_features = batch["object_features"]
        boxes = batch["boxes"]
        masks = batch["masks"]

        frame_tokens = self.frame_encoder(frame_features)
        camera_positions, camera_rotations = self.camera_net(frame_tokens)
        track_features = self.object_encoder(boxes, masks, object_features, frame_tokens)
        object_centers, object_rotations, object_scales = self.object_decoder(track_features)
        object_vertices = self.shape_decoder(object_centers, object_rotations, object_scales)
        projected_boxes, projected_masks, projected_visibility = self.renderer(
            camera_positions,
            camera_rotations,
            object_centers,
            object_rotations,
            object_scales,
        )

        return {
            "camera_positions": camera_positions,
            "camera_rotations_6d": camera_rotations,
            "object_centers": object_centers,
            "object_rotations_6d": object_rotations,
            "object_scales": object_scales,
            "object_vertices": object_vertices,
            "projected_boxes": projected_boxes,
            "projected_masks": projected_masks,
            "projected_visibility": projected_visibility,
        }

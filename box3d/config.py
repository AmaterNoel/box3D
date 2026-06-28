from dataclasses import dataclass
from pathlib import Path


@dataclass
class Box3DConfig:
    save_pt_root: str = str(Path(__file__).resolve().parents[1] / "save_pt")
    dinov2_model_dir: str = "dinov2-small"
    ultralytics_checkpoint: str = "checkpoints/yolo11n-seg.pt"
    ultralytics_tracker: str = "bytetrack.yaml"
    ultralytics_conf: float = 0.25
    ultralytics_iou: float = 0.45
    frontend_cache_dir: str = "cache"
    enforce_local_pretrained: bool = True
    frame_feature_dim: int = 384
    object_feature_dim: int = 384
    frame_hidden_dim: int = 256
    track_hidden_dim: int = 256
    temporal_layers: int = 2
    temporal_heads: int = 8
    track_layers: int = 2
    track_heads: int = 8
    mask_embedding_dim: int = 64
    camera_mlp_dim: int = 256
    object_mlp_dim: int = 256
    frame_grid_size: int = 8
    image_size: int = 128
    max_track_slots: int = 8
    fov_degrees: float = 45.0
    near_plane: float = 0.05
    far_plane: float = 100.0
    min_scale: float = 0.05
    max_scale: float = 2.0
    lambda_box: float = 1.0
    lambda_mask: float = 0.5
    lambda_vis: float = 0.2
    lambda_cam: float = 0.1
    lambda_scale: float = 0.05

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F

from .assets import LocalPretrainedAssets


@dataclass
class FrontendBatch:
    frame_features: torch.Tensor
    track_ids: torch.Tensor
    boxes: torch.Tensor
    masks: torch.Tensor
    object_features: torch.Tensor


def boxes_from_masks(masks: torch.Tensor) -> torch.Tensor:
    batch, frames, slots, height, width = masks.shape
    coords_x = torch.arange(width, device=masks.device, dtype=masks.dtype).view(1, 1, 1, 1, width)
    coords_y = torch.arange(height, device=masks.device, dtype=masks.dtype).view(1, 1, 1, height, 1)

    valid = masks > 0.5
    x_min = torch.where(valid, coords_x, coords_x.new_full((1, 1, 1, 1, 1), float(width))).amin(dim=(-1, -2))
    y_min = torch.where(valid, coords_y, coords_y.new_full((1, 1, 1, 1, 1), float(height))).amin(dim=(-1, -2))
    x_max = torch.where(valid, coords_x, coords_x.new_zeros((1, 1, 1, 1, 1))).amax(dim=(-1, -2))
    y_max = torch.where(valid, coords_y, coords_y.new_zeros((1, 1, 1, 1, 1))).amax(dim=(-1, -2))

    empty = ~valid.flatten(start_dim=-2).any(dim=-1)
    x_min = torch.where(empty, x_min.new_zeros(()), x_min)
    y_min = torch.where(empty, y_min.new_zeros(()), y_min)
    x_max = torch.where(empty, x_max.new_zeros(()), x_max)
    y_max = torch.where(empty, y_max.new_zeros(()), y_max)
    return torch.stack((x_min, y_min, x_max, y_max), dim=-1)


def masked_average_pool(frame_features: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    batch, frames, channels, height, width = frame_features.shape
    _, _, objects, mask_h, mask_w = masks.shape
    flat_features = frame_features.reshape(batch * frames, channels, height, width)
    flat_masks = masks.reshape(batch * frames * objects, 1, mask_h, mask_w)
    resized_masks = F.interpolate(flat_masks, size=(height, width), mode="bilinear", align_corners=False)
    resized_masks = resized_masks.reshape(batch * frames, objects, height, width)

    feats = flat_features.unsqueeze(1)
    weighted = feats * resized_masks.unsqueeze(2)
    denom = resized_masks.sum(dim=(-1, -2), keepdim=False).clamp_min(1e-6).unsqueeze(-1)
    pooled = weighted.sum(dim=(-1, -2)) / denom
    return pooled.reshape(batch, frames, objects, channels)


def pack_track_slots(frontend: FrontendBatch) -> dict[str, torch.Tensor]:
    batch, frames, slots = frontend.track_ids.shape
    image_size = frontend.masks.shape[-1]
    packed_frame_features = []
    packed_object_features = []
    packed_boxes = []
    packed_masks = []
    packed_visibility = []

    for batch_index in range(batch):
        sample_ids = frontend.track_ids[batch_index]
        unique_ids = sorted({int(v) for v in sample_ids.reshape(-1).tolist() if int(v) >= 0})
        objects = len(unique_ids)
        id_to_object = {track_id: object_index for object_index, track_id in enumerate(unique_ids)}

        frame_feature_sample = frontend.frame_features[batch_index]
        object_feature_sample = frontend.object_features.new_zeros(frames, objects, frontend.object_features.shape[-1])
        box_sample = frontend.boxes.new_zeros(frames, objects, 4)
        mask_sample = frontend.masks.new_zeros(frames, objects, image_size, image_size)
        visibility_sample = frontend.track_ids.new_zeros(frames, objects, dtype=torch.float32)

        for frame_index in range(frames):
            for slot_index in range(slots):
                track_id = int(frontend.track_ids[batch_index, frame_index, slot_index].item())
                if track_id < 0:
                    continue
                object_index = id_to_object[track_id]
                object_feature_sample[frame_index, object_index] = frontend.object_features[batch_index, frame_index, slot_index]
                box_sample[frame_index, object_index] = frontend.boxes[batch_index, frame_index, slot_index]
                mask_sample[frame_index, object_index] = frontend.masks[batch_index, frame_index, slot_index]
                visibility_sample[frame_index, object_index] = 1.0

        packed_frame_features.append(frame_feature_sample)
        packed_object_features.append(object_feature_sample)
        packed_boxes.append(box_sample)
        packed_masks.append(mask_sample)
        packed_visibility.append(visibility_sample)

    return {
        "frame_features": torch.stack(packed_frame_features, dim=0),
        "object_features": torch.stack(packed_object_features, dim=0),
        "boxes": torch.stack(packed_boxes, dim=0),
        "masks": torch.stack(packed_masks, dim=0),
        "visibility": torch.stack(packed_visibility, dim=0),
    }


class LocalOnlyDINOv2Extractor:
    def __init__(self, assets: LocalPretrainedAssets, device: str | torch.device = "cpu"):
        from transformers import AutoImageProcessor, AutoModel

        self.assets = assets
        model_dir = self.assets.require("dinov2_dir", self.assets.dinov2_dir)
        self.processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True)
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def extract_frame_features(self, images: Iterable) -> torch.Tensor:
        inputs = self.processor(images=list(images), return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        outputs = self.model(**inputs)
        tokens = outputs.last_hidden_state[:, 1:, :]
        grid = int(tokens.shape[1] ** 0.5)
        frame_features = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[-1], grid, grid)
        return frame_features.cpu()


class LocalUltralyticsTrackerSegmenter:
    def __init__(self, assets: LocalPretrainedAssets, device: str | torch.device = "cpu"):
        from ultralytics import YOLO

        self.assets = assets
        self.checkpoint = self.assets.require("ultralytics_checkpoint", self.assets.ultralytics_checkpoint)
        self.device = torch.device(device)
        self.model = YOLO(str(self.checkpoint))

    @torch.inference_mode()
    def track(self, source, persist: bool = True, tracker: str = "bytetrack.yaml", **kwargs) -> list[dict[str, torch.Tensor]]:
        results = self.model.track(source=source, persist=persist, tracker=tracker, verbose=False, **kwargs)
        parsed = []
        for result in results:
            if result.boxes is None or result.boxes.xyxy is None:
                parsed.append(
                    {
                        "track_ids": torch.empty(0, dtype=torch.int64),
                        "boxes": torch.empty(0, 4, dtype=torch.float32),
                        "scores": torch.empty(0, dtype=torch.float32),
                        "masks": torch.empty(0, *result.orig_shape, dtype=torch.float32),
                    }
                )
                continue

            boxes = result.boxes.xyxy.detach().cpu().to(torch.float32)
            scores = result.boxes.conf.detach().cpu().to(torch.float32)
            if result.boxes.id is not None:
                track_ids = result.boxes.id.detach().cpu().to(torch.int64)
            else:
                track_ids = torch.full((boxes.shape[0],), -1, dtype=torch.int64)

            if result.masks is not None and result.masks.data is not None:
                masks = result.masks.data.detach().cpu().to(torch.float32)
                masks = F.interpolate(
                    masks.unsqueeze(1),
                    size=result.orig_shape,
                    mode="nearest",
                ).squeeze(1)
            else:
                masks = torch.zeros((boxes.shape[0], *result.orig_shape), dtype=torch.float32)

            parsed.append(
                {
                    "track_ids": track_ids,
                    "boxes": boxes,
                    "scores": scores,
                    "masks": masks,
                }
            )
        return parsed

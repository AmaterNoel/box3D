from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from .assets import LocalPretrainedAssets
from .config import Box3DConfig
from .frontend import FrontendBatch, LocalOnlyDINOv2Extractor, LocalUltralyticsTrackerSegmenter, masked_average_pool


class TUMFrontendPipeline:
    def __init__(self, config: Box3DConfig, device: str | torch.device = "cpu"):
        self.config = config
        self.assets = LocalPretrainedAssets.from_config(config)
        self.assets.ensure_root()
        self.device = torch.device(device)
        self.feature_extractor = LocalOnlyDINOv2Extractor(self.assets, device=self.device)
        self.tracker = LocalUltralyticsTrackerSegmenter(self.assets, device=self.device)
        self.cache_dir = self.assets.root / self.config.frontend_cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, sample: dict) -> Path:
        key = {
            "video_name": sample["video_name"],
            "clip_index": int(sample["clip_index"]),
            "frame_indices": [int(v) for v in sample["frame_indices"]],
            "image_size": self.config.image_size,
            "max_track_slots": self.config.max_track_slots,
        }
        digest = hashlib.md5(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()
        return self.cache_dir / f"{sample['video_name']}_clip{int(sample['clip_index']):04d}_{digest[:8]}.pt"

    def build_frontend_batch(self, sample: dict, use_cache: bool = True) -> FrontendBatch:
        cache_path = self._cache_path(sample)
        if use_cache and cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu")
            return FrontendBatch(**payload)

        frames = sample["frames"]
        pil_frames = [Image.fromarray(frame) for frame in frames]
        frame_features = self.feature_extractor.extract_frame_features(pil_frames)
        tracked = self.tracker.track(
            source=list(frames),
            tracker=self.config.ultralytics_tracker,
            conf=self.config.ultralytics_conf,
            iou=self.config.ultralytics_iou,
            imgsz=self.config.image_size,
            device=str(self.device),
        )
        frontend_batch = self._pack_frontend(frame_features, tracked)

        if use_cache:
            torch.save(
                {
                    "frame_features": frontend_batch.frame_features,
                    "track_ids": frontend_batch.track_ids,
                    "boxes": frontend_batch.boxes,
                    "masks": frontend_batch.masks,
                    "object_features": frontend_batch.object_features,
                },
                cache_path,
            )

        return frontend_batch

    def _pack_frontend(self, frame_features: torch.Tensor, tracked: list[dict[str, torch.Tensor]]) -> FrontendBatch:
        frames = len(tracked)
        image_size = self.config.image_size
        score_per_id: dict[int, float] = {}
        count_per_id: dict[int, int] = {}
        fallback_scores: list[tuple[float, int, int]] = []

        for frame_index, result in enumerate(tracked):
            track_ids = result["track_ids"]
            scores = result["scores"]
            for det_index in range(track_ids.shape[0]):
                raw_id = int(track_ids[det_index].item())
                score = float(scores[det_index].item())
                if raw_id >= 0:
                    score_per_id[raw_id] = score_per_id.get(raw_id, 0.0) + score
                    count_per_id[raw_id] = count_per_id.get(raw_id, 0) + 1
                else:
                    fallback_scores.append((score, frame_index, det_index))

        ranked_ids = sorted(
            score_per_id.keys(),
            key=lambda track_id: (count_per_id[track_id], score_per_id[track_id]),
            reverse=True,
        )
        selected_ids = ranked_ids[: self.config.max_track_slots]

        if len(selected_ids) < self.config.max_track_slots:
            for _, frame_index, det_index in sorted(fallback_scores, reverse=True):
                pseudo_id = 1_000_000 + frame_index * 1000 + det_index
                selected_ids.append(pseudo_id)
                if len(selected_ids) >= self.config.max_track_slots:
                    break

        slots = len(selected_ids)
        id_to_slot = {track_id: slot_index for slot_index, track_id in enumerate(selected_ids)}

        track_ids = torch.full((1, frames, slots), -1, dtype=torch.int64)
        boxes = torch.zeros((1, frames, slots, 4), dtype=torch.float32)
        masks = torch.zeros((1, frames, slots, image_size, image_size), dtype=torch.float32)

        for frame_index, result in enumerate(tracked):
            used_slots: set[int] = set()
            for det_index in range(result["boxes"].shape[0]):
                raw_id = int(result["track_ids"][det_index].item())
                if raw_id not in id_to_slot:
                    if raw_id >= 0:
                        continue
                    pseudo_id = 1_000_000 + frame_index * 1000 + det_index
                    if pseudo_id not in id_to_slot:
                        continue
                    raw_id = pseudo_id

                slot_index = id_to_slot[raw_id]
                if slot_index in used_slots:
                    continue
                used_slots.add(slot_index)
                track_ids[0, frame_index, slot_index] = raw_id
                boxes[0, frame_index, slot_index] = result["boxes"][det_index].clamp(0.0, float(image_size - 1))

                mask = result["masks"][det_index : det_index + 1].unsqueeze(1)
                mask = F.interpolate(mask, size=(image_size, image_size), mode="nearest").squeeze(1).squeeze(0)
                masks[0, frame_index, slot_index] = (mask > 0.5).to(torch.float32)

        object_features = masked_average_pool(frame_features.unsqueeze(0), masks)
        return FrontendBatch(
            frame_features=frame_features.unsqueeze(0),
            track_ids=track_ids,
            boxes=boxes,
            masks=masks,
            object_features=object_features,
        )

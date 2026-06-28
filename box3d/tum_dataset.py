from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset


@dataclass(frozen=True)
class TUMClipRecord:
    video_path: Path
    clip_index: int
    start_frame: int
    frame_indices: tuple[int, ...]


def _read_frame(cap: cv2.VideoCapture, frame_index: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame_bgr = cap.read()
    if not ok or frame_bgr is None:
        raise RuntimeError(f"Failed to read frame {frame_index}")
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return frame_rgb


class TUMRGBMovieDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        clip_length: int = 4,
        frame_step: int = 8,
        clip_stride: int = 16,
        image_size: int = 128,
        include_validation: bool = False,
        max_videos: int | None = None,
    ):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")

        self.clip_length = clip_length
        self.frame_step = frame_step
        self.clip_stride = clip_stride
        self.image_size = image_size

        all_videos = sorted(self.root.glob("*-rgb.avi"))
        if not include_validation:
            all_videos = [path for path in all_videos if "validation" not in path.name.lower()]
        if max_videos is not None:
            all_videos = all_videos[:max_videos]

        if not all_videos:
            raise RuntimeError(f"No AVI videos found under {self.root}")

        self.records: list[TUMClipRecord] = []
        for video_path in all_videos:
            frame_count = self._probe_frame_count(video_path)
            span = (clip_length - 1) * frame_step + 1
            if frame_count < span:
                continue
            clip_index = 0
            last_start = frame_count - span
            for start_frame in range(0, last_start + 1, clip_stride):
                frame_indices = tuple(start_frame + i * frame_step for i in range(clip_length))
                self.records.append(
                    TUMClipRecord(
                        video_path=video_path,
                        clip_index=clip_index,
                        start_frame=start_frame,
                        frame_indices=frame_indices,
                    )
                )
                clip_index += 1

        if not self.records:
            raise RuntimeError("No valid clips could be constructed from the dataset")

    @staticmethod
    def _probe_frame_count(video_path: Path) -> int:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        try:
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        return frame_count

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        cap = cv2.VideoCapture(str(record.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {record.video_path}")

        frames = []
        try:
            for frame_index in record.frame_indices:
                frame_rgb = _read_frame(cap, frame_index)
                if self.image_size is not None:
                    frame_rgb = cv2.resize(
                        frame_rgb,
                        (self.image_size, self.image_size),
                        interpolation=cv2.INTER_AREA,
                    )
                frames.append(frame_rgb)
        finally:
            cap.release()

        return {
            "video_path": str(record.video_path),
            "video_name": record.video_path.stem,
            "clip_index": record.clip_index,
            "start_frame": record.start_frame,
            "frame_indices": np.asarray(record.frame_indices, dtype=np.int64),
            "frames": np.stack(frames, axis=0),
        }

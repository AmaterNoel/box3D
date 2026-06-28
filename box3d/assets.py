from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import Box3DConfig


@dataclass(frozen=True)
class LocalAssetStatus:
    name: str
    path: Path
    exists: bool


@dataclass(frozen=True)
class LocalPretrainedAssets:
    root: Path
    dinov2_dir: Path
    ultralytics_checkpoint: Path

    @classmethod
    def from_config(cls, config: Box3DConfig) -> "LocalPretrainedAssets":
        root = Path(config.save_pt_root).resolve()
        return cls(
            root=root,
            dinov2_dir=root / config.dinov2_model_dir,
            ultralytics_checkpoint=root / config.ultralytics_checkpoint,
        )

    def ensure_root(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def statuses(self) -> list[LocalAssetStatus]:
        return [
            LocalAssetStatus("dinov2_dir", self.dinov2_dir, self.dinov2_dir.exists()),
            LocalAssetStatus(
                "ultralytics_checkpoint",
                self.ultralytics_checkpoint,
                self.ultralytics_checkpoint.exists(),
            ),
        ]

    def require(self, name: str, path: Path) -> Path:
        if not path.exists():
            raise FileNotFoundError(f"Missing local asset '{name}': {path}")
        return path

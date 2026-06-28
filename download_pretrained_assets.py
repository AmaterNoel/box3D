from __future__ import annotations

from modelscope import snapshot_download

from box3d import Box3DConfig, LocalPretrainedAssets


def main() -> None:
    config = Box3DConfig()
    assets = LocalPretrainedAssets.from_config(config)
    assets.ensure_root()

    snapshot_download(
        model_id="facebook/dinov2-small",
        local_dir=str(assets.dinov2_dir),
    )
    assets.ultralytics_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        model_id="ultralytics/YOLO11",
        local_dir=str(assets.ultralytics_checkpoint.parent),
        allow_patterns=["yolo11n-seg.pt", "README.md", "configuration.json"],
    )

    for status in assets.statuses():
        print(f"{status.name}: {status.exists} -> {status.path}")


if __name__ == "__main__":
    main()

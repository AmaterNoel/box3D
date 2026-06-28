from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from box3d import Box3DConfig, Box3DModel, TUMFrontendPipeline, TUMRGBMovieDataset, compute_losses, pack_track_slots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the box3D model on TUM RGB AVI clips")
    parser.add_argument("--dataset-dir", default=r"E:\Dataset\TUM_RGBD\rgb_movies")
    parser.add_argument("--output-dir", default="outputs/train_tum")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip-length", type=int, default=4)
    parser.add_argument("--frame-step", type=int, default=8)
    parser.add_argument("--clip-stride", type=int, default=24)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-track-slots", type=int, default=8)
    parser.add_argument("--max-videos", type=int, default=4)
    parser.add_argument("--max-clips-per-epoch", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--include-validation", action="store_true")
    parser.add_argument("--disable-cache", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    return parser.parse_args()


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = Box3DConfig(image_size=args.image_size, max_track_slots=args.max_track_slots)
    device = torch.device(args.device)
    dataset = TUMRGBMovieDataset(
        root=args.dataset_dir,
        clip_length=args.clip_length,
        frame_step=args.frame_step,
        clip_stride=args.clip_stride,
        image_size=config.image_size,
        include_validation=args.include_validation,
        max_videos=args.max_videos,
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=lambda items: items)
    frontend = TUMFrontendPipeline(config, device=device)
    model = Box3DModel(config).to(device)

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        model.load_state_dict(state_dict)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    weights = {
        "box": config.lambda_box,
        "mask": config.lambda_mask,
        "vis": config.lambda_vis,
        "cam": config.lambda_cam,
        "scale": config.lambda_scale,
    }

    metrics_path = output_dir / "metrics.jsonl"
    for epoch in range(args.epochs):
        model.train()
        epoch_loss_sum = 0.0
        epoch_steps = 0
        skipped = 0
        epoch_clips_seen = 0

        for batch_samples in dataloader:
            for sample in batch_samples:
                if epoch_clips_seen >= args.max_clips_per_epoch:
                    break

                frontend_batch = frontend.build_frontend_batch(sample, use_cache=not args.disable_cache)
                if frontend_batch.track_ids.numel() == 0:
                    skipped += 1
                    continue

                packed = pack_track_slots(frontend_batch)
                if packed["object_features"].shape[2] == 0 or packed["visibility"].sum().item() <= 0:
                    skipped += 1
                    continue

                packed = move_batch_to_device(packed, device)
                outputs = model(packed)
                losses = compute_losses(outputs, packed, weights)

                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                optimizer.step()

                epoch_steps += 1
                epoch_clips_seen += 1
                loss_value = float(losses["total"].detach().cpu())
                epoch_loss_sum += loss_value

                record = {
                    "epoch": epoch,
                    "step": epoch_steps,
                    "video_name": sample["video_name"],
                    "clip_index": int(sample["clip_index"]),
                    "loss_total": loss_value,
                    "loss_box": float(losses["box"].detach().cpu()),
                    "loss_mask": float(losses["mask"].detach().cpu()),
                    "loss_vis": float(losses["vis"].detach().cpu()),
                    "loss_cam": float(losses["cam"].detach().cpu()),
                    "loss_scale": float(losses["scale"].detach().cpu()),
                    "objects": int(packed["object_features"].shape[2]),
                }
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

                print(
                    f"epoch={epoch} step={epoch_steps} video={sample['video_name']} "
                    f"loss={loss_value:.4f} objects={record['objects']}"
                )

            if epoch_clips_seen >= args.max_clips_per_epoch:
                break

        average_loss = epoch_loss_sum / max(epoch_steps, 1)
        checkpoint = {
            "epoch": epoch,
            "config": config.__dict__,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "average_loss": average_loss,
        }
        torch.save(checkpoint, output_dir / f"checkpoint_epoch_{epoch:03d}.pt")
        torch.save(checkpoint, output_dir / "checkpoint_latest.pt")
        print(f"epoch={epoch} avg_loss={average_loss:.4f} steps={epoch_steps} skipped={skipped}")


if __name__ == "__main__":
    main()

import torch

from box3d import Box3DConfig, Box3DModel, FrontendBatch, LocalPretrainedAssets, compute_losses, pack_track_slots


def make_dummy_frontend_batch(
    batch_size: int = 2,
    frames: int = 4,
    slots: int = 3,
    image_size: int = 128,
    frame_feature_dim: int = 384,
    object_feature_dim: int = 384,
) -> FrontendBatch:
    frame_features = torch.randn(batch_size, frames, frame_feature_dim, 8, 8)
    object_features = torch.randn(batch_size, frames, slots, object_feature_dim)
    track_ids = torch.arange(slots).view(1, 1, slots).expand(batch_size, frames, slots).clone()

    x1y1 = torch.rand(batch_size, frames, slots, 2) * (image_size * 0.5)
    wh = torch.rand(batch_size, frames, slots, 2) * (image_size * 0.4) + 8.0
    x2y2 = (x1y1 + wh).clamp(max=image_size - 1)
    boxes = torch.cat((x1y1, x2y2), dim=-1)

    coords = torch.arange(image_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    xx = xx.view(1, 1, 1, image_size, image_size)
    yy = yy.view(1, 1, 1, image_size, image_size)
    masks = (
        (xx >= boxes[..., 0].unsqueeze(-1).unsqueeze(-1))
        & (xx <= boxes[..., 2].unsqueeze(-1).unsqueeze(-1))
        & (yy >= boxes[..., 1].unsqueeze(-1).unsqueeze(-1))
        & (yy <= boxes[..., 3].unsqueeze(-1).unsqueeze(-1))
    ).float()

    return FrontendBatch(
        frame_features=frame_features,
        track_ids=track_ids,
        boxes=boxes,
        masks=masks,
        object_features=object_features,
    )


def main() -> None:
    config = Box3DConfig()
    assets = LocalPretrainedAssets.from_config(config)
    assets.ensure_root()
    model = Box3DModel(config)

    frontend_batch = make_dummy_frontend_batch(
        image_size=config.image_size,
        frame_feature_dim=config.frame_feature_dim,
        object_feature_dim=config.object_feature_dim,
    )
    batch = pack_track_slots(frontend_batch)
    outputs = model(batch)
    losses = compute_losses(
        outputs,
        batch,
        weights={
            "box": config.lambda_box,
            "mask": config.lambda_mask,
            "vis": config.lambda_vis,
            "cam": config.lambda_cam,
            "scale": config.lambda_scale,
        },
    )

    print("save_pt_root", assets.root)
    for status in assets.statuses():
        print(f"{status.name}: {status.exists} -> {status.path}")
    print("camera_positions", outputs["camera_positions"].shape)
    print("object_centers", outputs["object_centers"].shape)
    print("object_vertices", outputs["object_vertices"].shape)
    print("projected_boxes", outputs["projected_boxes"].shape)
    print("total_loss", float(losses["total"].detach()))


if __name__ == "__main__":
    main()

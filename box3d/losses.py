import torch
import torch.nn.functional as F


def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred.flatten(start_dim=-2)
    target = target.flatten(start_dim=-2)
    intersection = (pred * target).sum(dim=-1)
    union = pred.sum(dim=-1) + target.sum(dim=-1)
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice


def rotation_smoothness_loss(rotations: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(rotations[:, 1:], rotations[:, :-1])


def acceleration_loss(positions: torch.Tensor) -> torch.Tensor:
    if positions.shape[1] < 3:
        return positions.new_tensor(0.0)
    accel = positions[:, 2:] - 2.0 * positions[:, 1:-1] + positions[:, :-2]
    return (accel.square().sum(dim=-1)).mean()


def compute_losses(outputs: dict, batch: dict, weights: dict) -> dict[str, torch.Tensor]:
    observed = batch["visibility"].float()
    pred_boxes = outputs["projected_boxes"]
    true_boxes = batch["boxes"]
    pred_masks = outputs["projected_masks"]
    true_masks = batch["masks"].float()
    pred_visibility = outputs["projected_visibility"]

    box_error = (pred_boxes - true_boxes).abs().sum(dim=-1)
    loss_box = (box_error * observed).sum() / observed.sum().clamp_min(1.0)

    mask_error = dice_loss(pred_masks, true_masks)
    loss_mask = (mask_error * observed).sum() / observed.sum().clamp_min(1.0)

    loss_vis = F.binary_cross_entropy(pred_visibility.clamp(1e-5, 1.0 - 1e-5), observed)

    positions = outputs["camera_positions"]
    rotations = outputs["camera_rotations_6d"]
    loss_cam = ((positions[:, 1:] - positions[:, :-1]).square().sum(dim=-1)).mean() + rotation_smoothness_loss(rotations)
    loss_cam = loss_cam + acceleration_loss(positions)

    scales = outputs["object_scales"]
    loss_scale = scales.log().square().mean()

    total = (
        weights["box"] * loss_box
        + weights["mask"] * loss_mask
        + weights["vis"] * loss_vis
        + weights["cam"] * loss_cam
        + weights["scale"] * loss_scale
    )

    return {
        "total": total,
        "box": loss_box,
        "mask": loss_mask,
        "vis": loss_vis,
        "cam": loss_cam,
        "scale": loss_scale,
    }

from __future__ import annotations

import argparse
from pathlib import Path

import plotly.graph_objects as go
import torch

from box3d import Box3DConfig, Box3DModel, TUMFrontendPipeline, TUMRGBMovieDataset, pack_track_slots
from box3d.geometry import rotation_6d_to_matrix


BOX_EDGES = [
    (0, 1),
    (0, 2),
    (0, 4),
    (1, 3),
    (1, 5),
    (2, 3),
    (2, 6),
    (3, 7),
    (4, 5),
    (4, 6),
    (5, 7),
    (6, 7),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize predicted 3D boxes and camera poses")
    parser.add_argument("--dataset-dir", default=r"E:\Dataset\TUM_RGBD\rgb_movies")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-html", default="outputs/visualizations/prediction_viewer.html")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dataset-index", type=int, default=0)
    parser.add_argument("--clip-length", type=int, default=4)
    parser.add_argument("--frame-step", type=int, default=8)
    parser.add_argument("--clip-stride", type=int, default=24)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-track-slots", type=int, default=8)
    parser.add_argument("--max-videos", type=int, default=1)
    return parser.parse_args()


def _box_trace(vertices: torch.Tensor, name: str, color: str) -> go.Scatter3d:
    xs = []
    ys = []
    zs = []
    for start, end in BOX_EDGES:
        xs.extend([float(vertices[start, 0]), float(vertices[end, 0]), None])
        ys.extend([float(vertices[start, 1]), float(vertices[end, 1]), None])
        zs.extend([float(vertices[start, 2]), float(vertices[end, 2]), None])
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name=name, line={"width": 5, "color": color})


def _camera_frustum(position: torch.Tensor, rotation_6d: torch.Tensor, fov_degrees: float, scale: float = 0.25) -> torch.Tensor:
    tan_half = torch.tan(torch.tensor(fov_degrees * torch.pi / 360.0, dtype=position.dtype))
    half = float(tan_half * scale)
    corners_cam = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [-half, -half, scale],
            [half, -half, scale],
            [half, half, scale],
            [-half, half, scale],
        ],
        dtype=position.dtype,
    )
    rotation = rotation_6d_to_matrix(rotation_6d.unsqueeze(0)).squeeze(0)
    world = corners_cam @ rotation.transpose(0, 1) + position.unsqueeze(0)
    return world


def _camera_trace(position: torch.Tensor, rotation_6d: torch.Tensor, frame_index: int, fov_degrees: float) -> go.Scatter3d:
    frustum = _camera_frustum(position, rotation_6d, fov_degrees)
    segments = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    xs = []
    ys = []
    zs = []
    for start, end in segments:
        xs.extend([float(frustum[start, 0]), float(frustum[end, 0]), None])
        ys.extend([float(frustum[start, 1]), float(frustum[end, 1]), None])
        zs.extend([float(frustum[start, 2]), float(frustum[end, 2]), None])
    return go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode="lines",
        name=f"camera_{frame_index}",
        line={"width": 6, "color": "#111827"},
    )


def main() -> None:
    args = parse_args()
    output_html = Path(args.output_html)
    output_html.parent.mkdir(parents=True, exist_ok=True)

    config = Box3DConfig(image_size=args.image_size, max_track_slots=args.max_track_slots)
    dataset = TUMRGBMovieDataset(
        root=args.dataset_dir,
        clip_length=args.clip_length,
        frame_step=args.frame_step,
        clip_stride=args.clip_stride,
        image_size=config.image_size,
        max_videos=args.max_videos,
    )
    sample = dataset[args.dataset_index]
    frontend = TUMFrontendPipeline(config, device=args.device)
    frontend_batch = frontend.build_frontend_batch(sample, use_cache=True)
    packed = pack_track_slots(frontend_batch)
    if packed["object_features"].shape[2] == 0:
        raise RuntimeError("No tracked objects were found for this clip")
    packed = {key: value.to(args.device) for key, value in packed.items()}

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model = Box3DModel(config).to(args.device)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.inference_mode():
        outputs = model(packed)

    object_vertices = outputs["object_vertices"][0].cpu()
    camera_positions = outputs["camera_positions"][0].cpu()
    camera_rotations = outputs["camera_rotations_6d"][0].cpu()

    base_traces = [
        go.Scatter3d(
            x=camera_positions[:, 0].tolist(),
            y=camera_positions[:, 1].tolist(),
            z=camera_positions[:, 2].tolist(),
            mode="lines+markers",
            name="camera_path",
            line={"width": 4, "color": "#2563eb"},
            marker={"size": 4, "color": "#2563eb"},
        )
    ]
    colors = ["#ef4444", "#10b981", "#f59e0b", "#8b5cf6", "#14b8a6", "#ec4899", "#f97316", "#22c55e"]
    for object_index, vertices in enumerate(object_vertices):
        base_traces.append(_box_trace(vertices, f"box_{object_index}", colors[object_index % len(colors)]))

    frames = []
    slider_steps = []
    for frame_index in range(camera_positions.shape[0]):
        frame_traces = base_traces + [_camera_trace(camera_positions[frame_index], camera_rotations[frame_index], frame_index, config.fov_degrees)]
        frames.append(go.Frame(data=frame_traces, name=str(frame_index)))
        slider_steps.append(
            {
                "args": [[str(frame_index)], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                "label": f"kf-{frame_index}",
                "method": "animate",
            }
        )

    fig = go.Figure(data=frames[0].data, frames=frames)
    fig.update_layout(
        title=f"{sample['video_name']} clip {sample['clip_index']} | predicted 3D layout",
        scene={
            "xaxis_title": "X",
            "yaxis_title": "Y",
            "zaxis_title": "Z",
            "aspectmode": "data",
        },
        sliders=[{"steps": slider_steps, "active": 0, "currentvalue": {"prefix": "keyframe: "}}],
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
    )
    fig.write_html(output_html, include_plotlyjs="cdn")
    print(output_html.resolve())


if __name__ == "__main__":
    main()

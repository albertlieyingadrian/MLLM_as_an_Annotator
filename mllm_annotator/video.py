"""Video frames: uniformly spaced frame indices, and decoding at a size the Qwen3-VL processor keeps."""
import numpy as np
import torch

from .config import path


def uniform_indices(n_total, n_frames):
    """n_frames indices evenly over [0, n_total)."""
    return np.linspace(0, n_total - 1, n_frames).round().astype(int).tolist()


def fit_size(h, w, max_pixels, factor):
    """Aspect kept, at most max_pixels, both sides multiples of factor, never upscaled."""
    scale = min(1.0, (max_pixels / (h * w)) ** 0.5)
    return max(factor, int(h * scale // factor) * factor), max(factor, int(w * scale // factor) * factor)


def decode(video_path, indices, max_pixels, factor):
    """uint8 frames [T, C, H, W] at a fixed size, plus the metadata the Qwen3-VL processor reads (fps and frame indices
    give each frame's timestamp)."""
    import decord
    reader = decord.VideoReader(path(video_path), ctx=decord.cpu(0), num_threads=2)
    n_total, fps = len(reader), float(reader.get_avg_fps()) or 30.0
    frames = torch.from_numpy(reader.get_batch(list(indices)).asnumpy()).permute(0, 3, 1, 2).contiguous()
    h, w = fit_size(frames.shape[2], frames.shape[3], max_pixels, factor)
    if (h, w) != tuple(frames.shape[2:]):
        frames = torch.nn.functional.interpolate(frames.float(), size=(h, w), mode="bicubic", antialias=True,
                                                 align_corners=False)
        frames = frames.round().clamp(0, 255).to(torch.uint8)
    return frames, {"total_num_frames": n_total, "fps": fps, "duration": n_total / fps, "frames_indices": list(indices)}

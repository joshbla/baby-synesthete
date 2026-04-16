"""
Generate images from audio using a trained model.

Usage:
    uv run python generate.py                    # grid + animation from procedural audio
    uv run python generate.py song.wav           # generate from your own audio file
"""

import os
import sys

import numpy as np
import torch
from PIL import Image

from data import IMG_SIZE, compute_spectrogram, generate_clip, random_params, render_visual
from model import UNet
from train import ddim_sample, make_schedule

OUT_DIR = "outputs"
T = 500


def _device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _to_pil(tensor, upscale=4):
    arr = (tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    img = Image.fromarray(arr)
    if upscale > 1:
        img = img.resize((img.width * upscale, img.height * upscale), Image.NEAREST)
    return img


# ---------------------------------------------------------------------------
# Generation modes
# ---------------------------------------------------------------------------

@torch.no_grad()
def grid(model, sched, device, n=4, path=None):
    """n columns: target on top, generated on bottom."""
    path = path or os.path.join(OUT_DIR, "grid.png")
    targets, gens = [], []
    for _ in range(n):
        p = random_params()
        spec = compute_spectrogram(generate_clip(p))
        targets.append(render_visual(p))
        img, _ = ddim_sample(model, spec, sched, device, steps=80)
        gens.append(img)

    row_t = torch.cat(targets, dim=2)
    row_g = torch.cat(gens, dim=2)
    full = torch.cat([row_t, row_g], dim=1)
    _to_pil(full).save(path)
    print(f"Grid saved → {path}")


@torch.no_grad()
def animation(model, sched, device, path=None):
    """Denoising process as an animated GIF."""
    path = path or os.path.join(OUT_DIR, "denoise.gif")
    p = random_params()
    spec = compute_spectrogram(generate_clip(p))
    _, intermediates = ddim_sample(model, spec, sched, device, steps=100, record_every=2)

    frames = [_to_pil(f) for f in intermediates]
    if frames:
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=80, loop=0)
        print(f"Animation saved → {path}")


@torch.no_grad()
def from_file(model, sched, device, audio_path, path=None):
    """Generate an image from an arbitrary audio file."""
    import torchaudio

    path = path or os.path.join(OUT_DIR, "from_audio.png")
    wav, sr = torchaudio.load(audio_path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.transforms.Resample(sr, 16000)(wav)
    wav = wav[:, :16000]  # first second

    spec = compute_spectrogram(wav)
    img, _ = ddim_sample(model, spec, sched, device, steps=80)
    _to_pil(img).save(path)
    print(f"Image saved → {path}")


# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = _device()

    ckpt = os.path.join(OUT_DIR, "model_final.pt")
    if not os.path.exists(ckpt):
        print(f"No checkpoint at {ckpt} — train first:  uv run python train.py")
        sys.exit(1)

    model = UNet()
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.to(device).eval()
    print(f"Loaded {ckpt}  (device={device})")

    sched = make_schedule(T)

    grid(model, sched, device)
    animation(model, sched, device)

    if len(sys.argv) > 1:
        from_file(model, sched, device, sys.argv[1])


if __name__ == "__main__":
    main()

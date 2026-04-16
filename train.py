"""
DDPM training loop + diffusion utilities.
"""

import os
import random
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from data import (
    IMG_SIZE,
    BabySynestheteDataset,
    compute_spectrogram,
    generate_clip,
    random_params,
    render_visual,
)
from model import UNet

# ---------------------------------------------------------------------------
# Diffusion schedule
# ---------------------------------------------------------------------------

def make_schedule(T=500, beta_start=1e-4, beta_end=0.02):
    betas = torch.linspace(beta_start, beta_end, T)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, 0)
    return {
        "T": T,
        "betas": betas,
        "alphas": alphas,
        "alpha_bar": alpha_bar,
        "sqrt_ab": alpha_bar.sqrt(),
        "sqrt_one_minus_ab": (1.0 - alpha_bar).sqrt(),
    }


def q_sample(x0, t, sched, noise=None):
    """Forward process: add noise to x0 at timestep t."""
    if noise is None:
        noise = torch.randn_like(x0)
    a = sched["sqrt_ab"][t][:, None, None, None].to(x0.device)
    b = sched["sqrt_one_minus_ab"][t][:, None, None, None].to(x0.device)
    return a * x0 + b * noise, noise


# ---------------------------------------------------------------------------
# DDIM sampler (supports step-skipping for fast generation)
# ---------------------------------------------------------------------------

@torch.no_grad()
def ddim_sample(model, spec, sched, device, steps=50, record_every=0):
    """
    Returns (image_01, intermediates).
    image_01 is in [0, 1].  intermediates is a list of [0, 1] tensors.
    """
    T = sched["T"]
    ab = sched["alpha_bar"].to(device)
    ts = torch.linspace(T - 1, 0, steps + 1).long()

    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    s = spec.unsqueeze(0).to(device) if spec.dim() == 3 else spec.to(device)

    intermediates = []
    for i in range(len(ts) - 1):
        t_now, t_next = ts[i], ts[i + 1]
        pred = model(x, s, torch.tensor([t_now], device=device))

        ab_now = ab[t_now]
        ab_next = ab[t_next]
        x0_pred = ((x - (1 - ab_now).sqrt() * pred) / ab_now.sqrt()).clamp(-1, 1)
        x = ab_next.sqrt() * x0_pred + (1 - ab_next).sqrt() * pred

        if record_every and (i % record_every == 0):
            intermediates.append(((x.squeeze(0).cpu().clamp(-1, 1) + 1) / 2))

    img = (x.squeeze(0).cpu().clamp(-1, 1) + 1) / 2
    intermediates.append(img)
    return img, intermediates


# ---------------------------------------------------------------------------
# Training-time sample preview
# ---------------------------------------------------------------------------

_preview_params = None

def _get_preview_params(n=4):
    global _preview_params
    if _preview_params is None:
        rng = random.Random(42)
        old = random.getstate()
        random.setstate(rng.getstate())
        _preview_params = [random_params() for _ in range(n)]
        random.setstate(old)
    return _preview_params


@torch.no_grad()
def save_preview(model, sched, device, step, out_dir):
    model.eval()
    params_list = _get_preview_params(4)
    targets, generated = [], []

    for p in params_list:
        audio = generate_clip(p)
        spec = compute_spectrogram(audio)
        target = render_visual(p)

        img, _ = ddim_sample(model, spec, sched, device, steps=50)
        targets.append(target)
        generated.append(img)

    row1 = torch.cat(targets, dim=2)
    row2 = torch.cat(generated, dim=2)
    grid = torch.cat([row1, row2], dim=1)

    arr = (grid.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)
    Image.fromarray(arr).save(os.path.join(out_dir, "samples", f"step_{step:06d}.png"))
    model.train()
    print(f"  → preview saved (step {step})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

DEFAULTS = dict(
    steps=5000,
    batch_size=16,
    lr=2e-4,
    T=500,
    dataset_size=4096,
    save_every=2500,
    sample_every=500,
    out_dir="outputs",
)


def train(**kw):
    cfg = {**DEFAULTS, **kw}
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    device = (
        torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cuda") if torch.cuda.is_available()
        else torch.device("cpu")
    )
    print(f"Device: {device}")

    sched = make_schedule(cfg["T"])
    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    dataset = BabySynestheteDataset(size=cfg["dataset_size"])
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)

    model.train()
    t0 = time.time()
    step = 0
    while step < cfg["steps"]:
        for spec, x0 in loader:
            step += 1
            if step > cfg["steps"]:
                break

            spec, x0 = spec.to(device), x0.to(device)
            x0 = x0 * 2 - 1  # [0,1] → [-1,1]

            t = torch.randint(0, cfg["T"], (x0.shape[0],))
            x_noisy, noise = q_sample(x0, t, sched)
            pred = model(x_noisy, spec, t.to(device))
            loss = torch.nn.functional.mse_loss(pred, noise.to(device))

            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % 100 == 0 or step == 1:
                elapsed = time.time() - t0
                rate = step / elapsed
                eta = (cfg["steps"] - step) / rate if rate > 0 else 0
                print(f"[{step:>6}/{cfg['steps']}]  loss={loss.item():.4f}  "
                      f"{rate:.1f} it/s  ETA {eta/60:.0f}m")

            if step % cfg["sample_every"] == 0:
                save_preview(model, sched, device, step, out_dir)

            if step % cfg["save_every"] == 0:
                torch.save(model.state_dict(), os.path.join(out_dir, f"model_{step}.pt"))

    torch.save(model.state_dict(), os.path.join(out_dir, "model_final.pt"))
    print(f"\nDone — model saved to {out_dir}/model_final.pt")


if __name__ == "__main__":
    train()

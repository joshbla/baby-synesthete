"""
Procedural audio-visual pair generation.
Generates short audio clips and deterministically matching abstract visuals.
"""

import math
import random

import torch
import torch.nn.functional as F
import torchaudio.transforms as T
from torch.utils.data import Dataset

SAMPLE_RATE = 16000
IMG_SIZE = 64
DURATION = 1.0
WAVE_TYPES = ["sine", "square", "triangle", "saw"]
SHAPE_MAP = {"sine": "circle", "square": "square", "triangle": "triangle", "saw": "diamond"}


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

def _envelope(n, sr=SAMPLE_RATE, attack=0.02, release=0.02):
    env = torch.ones(n)
    att = min(int(attack * sr), n // 4)
    rel = min(int(release * sr), n // 4)
    if att > 0:
        env[:att] = torch.linspace(0, 1, att)
    if rel > 0:
        env[-rel:] = torch.linspace(1, 0, rel)
    return env


def generate_tone(freq, duration=DURATION, sr=SAMPLE_RATE, wave_type="sine"):
    n = int(duration * sr)
    t = torch.linspace(0, duration, n)
    phase = 2 * math.pi * freq * t

    if wave_type == "sine":
        w = torch.sin(phase)
    elif wave_type == "square":
        w = torch.sign(torch.sin(phase))
    elif wave_type == "triangle":
        w = 2.0 * torch.abs(2.0 * (freq * t - torch.floor(freq * t + 0.5))) - 1.0
    elif wave_type == "saw":
        w = 2.0 * (freq * t - torch.floor(freq * t + 0.5))
    else:
        w = torch.sin(phase)

    return w * _envelope(n, sr)


def generate_clip(params, duration=DURATION, sr=SAMPLE_RATE):
    freq = params["freq"]
    amp = params["amplitude"]
    wave = generate_tone(freq, duration, sr, params["wave_type"]) * amp

    for i, h_amp in enumerate(params.get("harmonics", []), start=2):
        h_freq = freq * i
        if h_freq < sr / 2:
            wave = wave + generate_tone(h_freq, duration, sr, "sine") * h_amp * amp * 0.4

    peak = wave.abs().max()
    if peak > 1e-6:
        wave = wave * (amp / peak)
    return wave.unsqueeze(0)  # (1, samples)


# ---------------------------------------------------------------------------
# Spectrogram
# ---------------------------------------------------------------------------

_mel_cache = {}

def compute_spectrogram(waveform, sr=SAMPLE_RATE, n_mels=IMG_SIZE, target_w=IMG_SIZE):
    key = (sr, n_mels)
    if key not in _mel_cache:
        _mel_cache[key] = T.MelSpectrogram(sample_rate=sr, n_fft=1024, hop_length=256, n_mels=n_mels)
    spec = _mel_cache[key](waveform)  # (1, n_mels, time)
    spec = torch.log(spec + 1e-8)
    spec = spec - spec.min()
    mx = spec.max()
    if mx > 0:
        spec = spec / mx
    return F.interpolate(
        spec.unsqueeze(0), size=(n_mels, target_w), mode="bilinear", align_corners=False,
    ).squeeze(0)  # (1, n_mels, target_w)


# ---------------------------------------------------------------------------
# Visuals
# ---------------------------------------------------------------------------

def _hsv(h, s, v):
    h6 = h * 6.0
    c = v * s
    x = c * (1 - abs(h6 % 2 - 1))
    m = v - c
    if h6 < 1:   r, g, b = c, x, 0
    elif h6 < 2: r, g, b = x, c, 0
    elif h6 < 3: r, g, b = 0, c, x
    elif h6 < 4: r, g, b = 0, x, c
    elif h6 < 5: r, g, b = x, 0, c
    else:        r, g, b = c, 0, x
    return torch.tensor([r + m, g + m, b + m])


def render_visual(params, size=IMG_SIZE):
    freq = params["freq"]
    wave_type = params["wave_type"]
    amplitude = params["amplitude"]
    harmonics = params.get("harmonics", [])

    img = torch.zeros(3, size, size)
    cy = cx = size / 2.0

    y, x = torch.meshgrid(
        torch.arange(size, dtype=torch.float32),
        torch.arange(size, dtype=torch.float32),
        indexing="ij",
    )
    dist = torch.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    max_dist = math.sqrt(2) * size / 2

    hue = max(0.0, min(0.83, (freq - 100) / 700 * 0.83))

    # Dark radial-gradient background in complementary hue
    bg = _hsv((hue + 0.5) % 1.0, 0.4, 0.06)
    bg_fade = 1.0 - dist / max_dist * 0.4
    for c in range(3):
        img[c] = bg[c] * bg_fade

    # Shape distance field
    shape = SHAPE_MAP[wave_type]
    if shape == "circle":
        d = dist
    elif shape == "square":
        d = torch.max((y - cy).abs(), (x - cx).abs())
    elif shape == "triangle":
        ry = (y - cy) / (size / 2)
        rx = (x - cx) / (size / 2)
        d = torch.max(ry * 0.866 + 0.5, -ry * 0.433 + rx.abs() * 0.75) * (size / 2)
    elif shape == "diamond":
        d = ((y - cy).abs() + (x - cx).abs()) / 1.4

    radius = size * 0.22 * amplitude
    if radius > 1:
        # Outer glow
        glow = torch.clamp(1.0 - d / (radius * 1.4), 0.0, 1.0) ** 2
        color = _hsv(hue, 0.9, 0.6 + 0.4 * amplitude)
        for c in range(3):
            img[c] = img[c] + glow * color[c]
        # Bright core
        core = torch.clamp(1.0 - d / (radius * 0.6), 0.0, 1.0) ** 3
        core_col = _hsv(hue, 0.5, 1.0)
        for c in range(3):
            img[c] = img[c] + core * core_col[c] * 0.4

    # Harmonic rings
    for i, h_amp in enumerate(harmonics, start=2):
        ring_r = radius * (0.6 + i * 0.35)
        ring_w = max(1.5, radius * 0.06)
        ring = torch.exp(-((dist - ring_r) ** 2) / (2 * ring_w ** 2))
        ring_col = _hsv((hue + i * 0.618) % 1.0, 0.8, 0.5 * h_amp)
        for c in range(3):
            img[c] = img[c] + ring * ring_col[c]

    return torch.clamp(img, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def random_params():
    freq = random.uniform(100, 800)
    wave_type = random.choice(WAVE_TYPES)
    amplitude = random.uniform(0.3, 1.0)
    harmonics = []
    if random.random() > 0.4:
        harmonics = [random.uniform(0.3, 0.8) for _ in range(random.randint(1, 3))]
    return {"freq": freq, "wave_type": wave_type, "amplitude": amplitude, "harmonics": harmonics}


class BabySynestheteDataset(torch.utils.data.Dataset):
    """Pre-generated dataset cached in memory for fast training."""

    def __init__(self, size=4096, img_size=IMG_SIZE, sr=SAMPLE_RATE):
        self.specs = []
        self.images = []
        print(f"Generating {size} training pairs...")
        for i in range(size):
            params = random_params()
            audio = generate_clip(params)
            spec = compute_spectrogram(audio, sr, img_size, img_size)
            image = render_visual(params, img_size)
            self.specs.append(spec)
            self.images.append(image)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{size}")
        self.specs = torch.stack(self.specs)
        self.images = torch.stack(self.images)
        print(f"Dataset ready — {self.specs.shape[0]} pairs cached")

    def __len__(self):
        return self.specs.shape[0]

    def __getitem__(self, idx):
        return self.specs[idx], self.images[idx]

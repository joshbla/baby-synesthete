# Baby Synesthete

Audio in, visuals out. A small conditional diffusion model that learns to generate abstract art from sound.

## What It Does

You give it audio. It generates an image that "matches" the sound.

The model learns this mapping from scratch by training on procedurally generated audio-visual pairs: simple tones produce glowing shapes whose color, form, and size are tied to the audio's frequency, timbre, and energy. After training, the model generalizes — you can feed it any audio and it'll produce a visual response.

```
Audio Waveform → Mel Spectrogram → ┐
                                    ├─ U-Net (denoises) → Image
                  Random Noise    → ┘
```

The spectrogram is concatenated as an extra input channel — the simplest possible audio conditioning. One model, one training loop.

## Quick Start

```bash
uv sync                    # install dependencies
uv run python train.py     # train (~30 min on Apple Silicon)
uv run python generate.py  # generate images + denoising animation
```

To generate from your own audio:

```bash
uv run python generate.py path/to/song.wav
```

## How It Works

### Training Data

Generated procedurally at startup — no dataset download needed:

- **Audio**: sine, square, triangle, and saw tones with random frequency (100–800 Hz), amplitude, and harmonics
- **Visuals**: the same parameters deterministically produce a matching 64×64 image:
  - Frequency → color hue (red through violet)
  - Wave type → shape (circle, square, triangle, diamond)
  - Amplitude → size and brightness
  - Harmonics → concentric rings at golden-ratio-shifted hues
- 4,096 pairs are pre-generated and cached in memory before training begins

### Model

A conditional U-Net (~677K parameters) trained with DDPM (Denoising Diffusion Probabilistic Models). The mel spectrogram of each audio clip is resized to 64×64 and concatenated with the noisy image as an extra input channel. The model learns to predict the noise added at each diffusion timestep, conditioned on the audio.

- **Architecture**: encoder (2 down blocks) → bottleneck (2 res blocks) → decoder (2 up blocks) with skip connections
- **Timestep conditioning**: sinusoidal positional embedding projected into each residual block
- **Schedule**: 500 linear beta steps from 1e-4 to 0.02

### Sampling

Uses DDIM (Denoising Diffusion Implicit Models) for generation — 50–100 denoising steps instead of the full 500, with deterministic sampling.

## Training Details

| Setting | Value |
|---|---|
| Parameters | ~677K |
| Image size | 64×64 |
| Batch size | 16 |
| Training steps | 5,000 |
| Learning rate | 2e-4 (AdamW) |
| Dataset | 4,096 cached pairs |
| Device | MPS (Apple Silicon), CUDA, or CPU |
| Speed | ~3 it/s on MPS |

Preview images are saved to `outputs/samples/` every 500 steps (top row = target, bottom row = generated).

## Project Structure

```
data.py       Procedural audio generation, spectrogram computation, visual rendering, cached dataset
model.py      Conditional U-Net with sinusoidal timestep embedding
train.py      DDPM noise schedule, training loop, DDIM sampler, preview saving
generate.py   Load trained model, generate grids / denoising animations / images from audio files
```

## Outputs

After training, `outputs/` contains:

- `samples/step_NNNNNN.png` — training progress snapshots (top = target, bottom = generated)
- `model_final.pt` — trained model checkpoint

After running `generate.py`:

- `grid.png` — side-by-side target vs generated comparison
- `denoise.gif` — animation of noise resolving into an image
- `from_audio.png` — generated from a user-provided audio file (if one was passed)

## Background

This is a scoped-down version of [synesthete](https://github.com/joshbla/synesthete), a larger audio-to-video generation project. Baby synesthete isolates a single building block — conditional diffusion — to learn it in depth without the complexity of VAEs, temporal modeling, learned audio encoders, or cross-attention conditioning.

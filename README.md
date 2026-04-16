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

The spectrogram is just concatenated as an extra input channel — the simplest possible conditioning. One model, one training loop.

## Quick Start

```bash
brew install ffmpeg        # if you don't have it
uv sync                    # install dependencies
uv run python train.py     # train (~20-30 min on Apple Silicon)
uv run python generate.py  # generate images + denoising animation
```

To generate from your own audio:
```bash
uv run python generate.py path/to/song.wav
```

## How It Works

**Training data** is generated on the fly — no dataset download needed:
- **Audio**: procedural tones (sine, square, triangle, saw) with random frequency, amplitude, and harmonics
- **Visuals**: the same parameters deterministically produce a matching image (frequency → color, wave type → shape, amplitude → size, harmonics → rings)
- **Conditioning**: the audio clip's mel spectrogram is resized to 64×64 and concatenated with the noisy image

**The model** is a small U-Net (~1.5M parameters) that learns to denoise images given a spectrogram. During generation, it starts from pure random noise and iteratively refines it into a coherent image, guided by the audio's spectrogram.

**Sampling** uses DDIM (Denoising Diffusion Implicit Models) for fast generation — 50-100 steps instead of the full 500.

## Project Structure

```
data.py       Audio generation, spectrogram computation, visual rendering, dataset
model.py      Conditional U-Net with timestep embedding
train.py      DDPM training loop, diffusion schedule, DDIM sampler
generate.py   Load trained model, generate grids/animations/from audio files
```

## Outputs

After training, check the `outputs/` folder:
- `samples/step_NNNNNN.png` — training progress (top row = target, bottom = generated)
- `grid.png` — generated vs target comparison
- `denoise.gif` — animation of noise becoming art
- `from_audio.png` — generated from your own audio file

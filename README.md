# pytorch-stable-diffusion
PyTorch implementation of a Stable Diffusion–style latent diffusion pipeline, built from first principles.  
The repository contains a minimal but complete stack: latent autoencoder (VAE), UNet denoiser with DDPM sampling, CLIP-style text conditioning, and a simple end-to-end pipeline for prompt-to-image sampling and image reconstruction.

---


## Overview

This project reproduces the core ideas behind Stable Diffusion in a compact, readable codebase. Images are encoded into a low-resolution latent space with a VAE; denoising diffusion (DDPM) operates on these latents for efficiency; text prompts are embedded with a CLIP-like encoder and used to condition the denoiser; a small orchestration layer ties the components together into an easy-to-use pipeline.

The code is organized for experimentation: components are modular, schedules and guidance can be swapped at runtime, and demos illustrate common workflows.

---

## Features

- **Latent-space diffusion** for reduced compute and memory footprint.
- **Modular components**: VAE encoder/decoder, UNet denoiser, text encoder, diffusion scheduler, and pipeline.
- **Text conditioning** via CLIP-style embeddings; classifier-free guidance supported.
- **Shape-safe downsampling** and stable training/inference defaults.
- **Runnable demos** for prompt-to-image generation and image reconstruction.

---

## Architecture Summary

- **Latent Autoencoder (VAE)**  
  Encodes RGB images to a compact latent grid and decodes latents back to pixel space. The encoder outputs mean and log-variance; sampling uses the standard reparameterization trick.

- **Denoiser (UNet) with DDPM Sampling**  
  The UNet predicts noise at a given timestep and condition. Sampling follows the DDPM reverse process over a user-chosen schedule (e.g., linear or cosine).

- **Text Conditioning (CLIP-style)**  
  A tokenizer and transformer encoder produce prompt embeddings. The denoiser is conditioned on these embeddings; classifier-free guidance mixes conditional and unconditional predictions at inference.

- **Pipeline**  
  A thin orchestration layer: tokenize → encode prompt → sample latents → decode image. Also exposes image-to-latent and latent-to-image utilities.

---

## Getting Started

### 1) Environment

```bash
# Python 3.10+ recommended
python -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # choose the wheel matching your CUDA/CPU
pip install -r requirements.txt
```
## Download Weights and Tokenizer Files

Place the following artifacts in the project’s `data/` directory.

### Tokenizer files

Download `vocab.json` and `merges.txt` from:  
https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/main/tokenizer

Download `v1-5-pruned-emaonly.ckpt` from 
https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/main 
and save it in the data folder

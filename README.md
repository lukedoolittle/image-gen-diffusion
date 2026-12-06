# ProxyFirefly

A personal studio for text-to-image and image-to-image, in the spirit of a private Firefly. Sampling and LoRA training both run on **PyTorch**. [Hugging Face Diffusers](https://github.com/huggingface/diffusers) loads the checkpoints and the samplers. The training step itself is a PyTorch loop: corrupt a latent, predict the noise, take a mean-squared step on a low-rank update.

Nothing trains until you run the command. The first sample also waits until you ask for one, because the base weights are several gigabytes.

## Models

| Key | Checkpoint | Use |
| --- | --- | --- |
| `sdxl` | `stabilityai/stable-diffusion-xl-base-1.0` | Default for finished images. About 8 GB of GPU memory to sample. |
| `sd15` | `sd-legacy/stable-diffusion-v1-5` | Lighter base. The practical first LoRA. |

Both are latent diffusion models. Set `PROXYFIREFLY_SDXL_ID` or `PROXYFIREFLY_SD15_ID` to point either slot at another Diffusers checkpoint of the same architecture.

## Run the studio

On your own machine, put the checkout in `~/Projects`:

```bash
mkdir -p ~/Projects
git clone <your ProxyFirefly repository URL> ~/Projects/ProxyFirefly
cd ~/Projects/ProxyFirefly
```

This environment cannot see your laptop's home folder. The GitHub connection available here can read the `lukedoolittle` account and cannot create a repository, so the upload to github.com still needs a push from a machine where `gh` is logged in:

```bash
gh repo create ProxyFirefly --private --source=. --remote=github --push
```

Python 3.11+ and Node 20+ are required. A CUDA GPU is optional. Apple Silicon uses the MPS device. CPU works and is slow.

```bash
python3 -m venv backend/.venv
source backend/.venv/bin/activate
python -m pip install -e "./backend"

# Smaller CPU-only PyTorch wheel, if you have no NVIDIA GPU:
# python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

npm install
npm run dev
```

Open the studio at `http://127.0.0.1:47421`.

- **Create** draws a new image from noise.
- **Remix** starts from a picture you provide. Strength is how far the redraw is allowed to go.
- **Train** checks a dataset and writes `configs/local-lora.yaml`. It does not launch training.

`npm run dev` starts Next.js on port 47421 and the PyTorch API on `127.0.0.1:47422`. The API only accepts connections from this machine.

## Train later

Put images in a folder inside the project:

```text
data/my-style/
  bowl.png
  bowl.txt          # one caption
  cup.jpg
  cup.txt
```

Or a `metadata.jsonl` where each line is `{"file_name": "bowl.png", "text": "an ember bowl"}`. When that file exists, it wins over sidecar captions.

`data/example-dataset` is a format sample: four drawings and their captions. It shows the layout. It is too small, and the pictures are too simple, to teach a style.

Check it, then train:

```bash
source backend/.venv/bin/activate
export PYTHONPATH=backend
python -m proxyfirefly train validate --dataset data/my-style
python -m proxyfirefly train run --config configs/sd15-lora.yaml
```

Or write a config from the Train page and run:

```bash
python -m proxyfirefly train run --config configs/local-lora.yaml
```

The adapter is saved to `outputs/lora/<name>/`, including `pytorch_lora_weights.safetensors` and `adapter.json`. Restart is unnecessary: refresh the studio and the adapter appears under Sampler → LoRA, as long as you pick the same base model it was trained on.

SD 1.5 LoRA training is comfortable around 8–12 GB. SDXL wants closer to 16 GB with gradient checkpointing, batch size 1, and gradient accumulation. On a machine without CUDA the script drops to float32 and warns you.

## How a sample is made

A latent diffusion model does not paint pixels directly. It learns to remove noise from a compressed image.

1. A variational autoencoder (VAE) encodes an RGB image into a smaller latent. The spatial size drops by 8, so a 512×512 picture becomes a 64×64×4 tensor, and a 1024×1024 SDXL picture becomes 128×128×4. Sampling happens in that space, then the VAE decoder turns the clean latent back into pixels.
2. The forward process adds Gaussian noise on a schedule of about 1,000 levels. At step `t` the noisy latent is

   `x_t = sqrt(ᾱ_t) · x_0 + sqrt(1 − ᾱ_t) · ε`

   where `ε` is standard normal noise and `ᾱ_t` shrinks toward 0 as `t` grows. By the last step, `x_T` is nearly pure noise.
3. The UNet is trained to look at `x_t`, the step `t`, and a text condition, and predict `ε`. The loss is mean squared error between the predicted noise and the noise that was added. That is the PyTorch training step in `backend/proxyfirefly/trainer.py`.
4. The prompt is encoded by CLIP. SD 1.5 uses one CLIP text encoder: 77 tokens, each a 768-wide vector. Those vectors are the keys and values in the UNet's cross-attention, and the spatial features of the image are the queries. That is how "ceramic bowl" can change the picture without being a pixel recipe. SDXL uses two encoders. Their penultimate hidden states are concatenated (2048-wide), and a pooled vector from the second encoder is added to the timestep embedding, along with the original size, crop, and target size.
5. Classifier-free guidance runs the UNet twice at sample time: once with the prompt, once with an empty prompt. The sampler steps along

   `ε_guided = ε_empty + guidance · (ε_prompt − ε_empty)`

   Guidance around 6–8 pulls the image toward the words. Higher values follow the prompt more rigidly and can look harsh.
6. Inference does not walk all 1,000 training steps. A scheduler (Euler ancestral, DPM++ 2M Karras, or DDIM) integrates the same reverse process in 20–40 steps.
7. Image-to-image encodes your picture with the VAE, adds noise only up to a fraction of the schedule, and denoises from there. That fraction is **strength**. `0.3` keeps the composition. `0.85` lets the prompt rewrite most of the image. The starting picture is still the thing being denoised, which is why remix is not a separate model.

A LoRA does not change that procedure. It freezes the pretrained UNet and learns a low-rank update `BA` on the attention projections `to_q`, `to_k`, `to_v`, and `to_out.0`. Rank 8 is a few million parameters instead of the full UNet. At sample time those weights are loaded on top of the same base checkpoint.

Style chips in the studio are not extra models. They append a short phrase to your prompt before it reaches CLIP.

## Layout

```text
src/                         Next.js studio
src/app/backend/[...path]    localhost proxy to the PyTorch API, allowlisted routes only
backend/proxyfirefly/        sampler, dataset checks, LoRA trainer
configs/                     example training configs
data/example-dataset/        caption-format sample
outputs/                     generated images and saved adapters
```

Paths the API accepts have to stay inside the project. Dataset checks, config writes, and adapter loads all refuse `..` escapes.

## Tests

```bash
cd backend && .venv/bin/pytest
npm run lint
```

The tests cover captions, config files, the API, and the noise-prediction loss. They do not download SDXL or SD 1.5.

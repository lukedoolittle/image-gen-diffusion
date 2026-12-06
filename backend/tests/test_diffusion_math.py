"""The training step, without a checkpoint: noise a latent and score the error."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")


def test_noise_prediction_loss_is_a_scalar():
    from diffusers import DDPMScheduler

    scheduler = DDPMScheduler(num_train_timesteps=1000)
    latents = torch.randn(2, 4, 8, 8)
    noise = torch.randn_like(latents)
    timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (latents.shape[0],))
    noisy = scheduler.add_noise(latents, noise, timesteps)
    assert noisy.shape == latents.shape
    # A perfect epsilon-predictor would score zero. Here the "prediction" is the noise itself.
    loss = torch.nn.functional.mse_loss(noise, noise)
    assert loss.ndim == 0
    assert float(loss) == 0.0
    # The noisy latent is not the clean one, so a model that guessed x_0 = x_t would be wrong.
    wrong = torch.nn.functional.mse_loss(noisy, latents)
    assert float(wrong) > 0.0


def test_inference_schedulers_share_a_training_config():
    from diffusers import DDIMScheduler, DDPMScheduler, DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler

    base = DDPMScheduler(num_train_timesteps=1000)
    EulerAncestralDiscreteScheduler.from_config(base.config)
    DDIMScheduler.from_config(base.config)
    DPMSolverMultistepScheduler.from_config(base.config, use_karras_sigmas=True)

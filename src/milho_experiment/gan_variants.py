"""Controlled adversarial variants for the paired temporal R5 experiment."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time

import torch
import torch.nn.functional as F

from milho_experiment.gan_losses import discriminator_features, feature_matching_loss


@dataclass(frozen=True)
class GanVariant:
    mode: str = "vanilla"
    diffaugment: bool = False
    feature_matching: bool = False
    discriminator_scales: int = 1
    lambda_fm: float = 10.0

    def __post_init__(self):
        if self.mode not in {"vanilla", "hinge", "lsgan"}:
            raise ValueError(f"perda adversarial desconhecida: {self.mode}")
        if self.discriminator_scales not in {1, 2}:
            raise ValueError("discriminator_scales deve ser 1 ou 2")
        if self.lambda_fm < 0:
            raise ValueError("lambda_fm deve ser não negativo")

    def manifest(self) -> dict:
        return asdict(self)


def adversarial_losses(real: torch.Tensor, fake: torch.Tensor, mode: str):
    """Return discriminator and generator losses for one PatchGAN scale."""
    if mode == "hinge":
        return 0.5 * (F.relu(1.0 - real).mean() + F.relu(1.0 + fake).mean()), -fake.mean()
    if mode == "lsgan":
        return 0.5 * (F.mse_loss(real, torch.ones_like(real)) +
                      F.mse_loss(fake, torch.zeros_like(fake))), F.mse_loss(fake, torch.ones_like(fake))
    if mode == "vanilla":
        return 0.5 * (F.binary_cross_entropy_with_logits(real, torch.ones_like(real)) +
                      F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake))), \
               F.binary_cross_entropy_with_logits(fake, torch.ones_like(fake))
    raise ValueError(mode)


def generator_adversarial_loss(fake: torch.Tensor, mode: str):
    if mode == "hinge":
        return -fake.mean()
    if mode == "lsgan":
        return F.mse_loss(fake, torch.ones_like(fake))
    if mode == "vanilla":
        return F.binary_cross_entropy_with_logits(fake, torch.ones_like(fake))
    raise ValueError(mode)


def sample_spatial_augment(batch: int, height: int, width: int, device):
    """One geometric transform per paired example, shared by real and fake."""
    max_shift = max(1, round(min(height, width) * 0.05))
    cut_h, cut_w = max(1, height // 8), max(1, width // 8)
    shift_y = torch.randint(-max_shift, max_shift + 1, (batch,), device=device)
    shift_x = torch.randint(-max_shift, max_shift + 1, (batch,), device=device)
    cut_y = torch.randint(0, height - cut_h + 1, (batch,), device=device)
    cut_x = torch.randint(0, width - cut_w + 1, (batch,), device=device)
    return shift_y, shift_x, cut_y, cut_x, cut_h, cut_w, max_shift


def augment_pair(source: torch.Tensor, image: torch.Tensor, params):
    """Differentiably translate and cut out matching regions of a conditional pair."""
    shift_y, shift_x, cut_y, cut_x, cut_h, cut_w, pad = params
    pair = torch.cat([source, image], dim=1)
    padded = F.pad(pair, (pad, pad, pad, pad), mode="constant", value=-1.0)
    batch, channels, height, width = pair.shape
    rows = (torch.arange(height, device=pair.device)[None, :] + pad - shift_y[:, None])
    columns = (torch.arange(width, device=pair.device)[None, :] + pad - shift_x[:, None])
    rows = rows[:, None, :, None].expand(batch, channels, height, width + 2 * pad)
    shifted = padded.gather(2, rows)
    columns = columns[:, None, None, :].expand(batch, channels, height, width)
    shifted = shifted.gather(3, columns)
    y = torch.arange(height, device=pair.device)[None, None, :, None]
    x = torch.arange(width, device=pair.device)[None, None, None, :]
    inside_y = (y >= cut_y[:, None, None, None]) & (y < (cut_y + cut_h)[:, None, None, None])
    inside_x = (x >= cut_x[:, None, None, None]) & (x < (cut_x + cut_w)[:, None, None, None])
    mask = (~(inside_y & inside_x)).to(pair.dtype)
    return shifted * mask - (1 - mask)


def train_variant(generator, loader, variant: GanVariant, input_nc: int, device,
                  epochs: int, progress_callback=None):
    """Train a Pix2Pix variant while keeping the historical G and L1 protocol."""
    from models.networks import define_D

    discriminators = torch.nn.ModuleList([
        define_D(input_nc + 3, 64, "basic", norm="batch").to(device)
        for _ in range(variant.discriminator_scales)
    ])
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminators.parameters(), lr=2e-4, betas=(0.5, 0.999))
    generator.train()
    discriminators.train()
    history = []
    started = time.monotonic()
    for epoch in range(epochs):
        sums = {"d": 0.0, "g": 0.0, "l1": 0.0, "adversarial": 0.0, "feature_matching": 0.0}
        batches = 0
        for source, target in loader:
            source, target = source.to(device), target.to(device)
            fake = generator(source)
            params = (sample_spatial_augment(len(source), source.shape[-2], source.shape[-1], device)
                      if variant.diffaugment else None)
            opt_d.zero_grad(set_to_none=True)
            d_terms = []
            for scale, discriminator in enumerate(discriminators):
                pair_real = augment_pair(source, target, params) if params else torch.cat([source, target], 1)
                pair_fake = augment_pair(source, fake.detach(), params) if params else torch.cat([source, fake.detach()], 1)
                pair_real = F.avg_pool2d(pair_real, 2 ** scale) if scale else pair_real
                pair_fake = F.avg_pool2d(pair_fake, 2 ** scale) if scale else pair_fake
                d_loss, _ = adversarial_losses(discriminator(pair_real), discriminator(pair_fake), variant.mode)
                d_terms.append(d_loss)
            loss_d = torch.stack(d_terms).mean()
            loss_d.backward()
            opt_d.step()

            for parameter in discriminators.parameters():
                parameter.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            fake = generator(source)
            params = (sample_spatial_augment(len(source), source.shape[-2], source.shape[-1], device)
                      if variant.diffaugment else None)
            adv_terms, fm_terms = [], []
            for scale, discriminator in enumerate(discriminators):
                pair_fake = augment_pair(source, fake, params) if params else torch.cat([source, fake], 1)
                pair_real = augment_pair(source, target, params) if params else torch.cat([source, target], 1)
                pair_fake = F.avg_pool2d(pair_fake, 2 ** scale) if scale else pair_fake
                pair_real = F.avg_pool2d(pair_real, 2 ** scale) if scale else pair_real
                if variant.feature_matching:
                    pred_fake, fake_features = discriminator_features(discriminator, pair_fake)
                    with torch.no_grad():
                        _, real_features = discriminator_features(discriminator, pair_real)
                    fm_terms.append(feature_matching_loss(fake_features, real_features))
                else:
                    pred_fake = discriminator(pair_fake)
                adv_terms.append(generator_adversarial_loss(pred_fake, variant.mode))
            loss_adv = torch.stack(adv_terms).mean()
            loss_fm = torch.stack(fm_terms).mean() if fm_terms else fake.new_zeros(())
            loss_l1 = F.l1_loss(fake, target)
            loss_g = loss_adv + 100.0 * loss_l1 + variant.lambda_fm * loss_fm
            loss_g.backward()
            opt_g.step()
            for parameter in discriminators.parameters():
                parameter.requires_grad_(True)
            for key, value in (("d", loss_d), ("g", loss_g), ("l1", loss_l1),
                               ("adversarial", loss_adv), ("feature_matching", loss_fm)):
                sums[key] += float(value.detach())
            batches += 1
        history.append({"epoch": epoch + 1, **{key: value / batches for key, value in sums.items()}})
        if progress_callback is not None:
            progress_callback(epoch + 1, epochs)
    return generator.eval(), history, time.monotonic() - started

"""Explicit paired-GAN adaptations of pinned restoration backbones.

These are experimental 12->3 temporal generators, not published AnyIR/MambaIR
GAN recipes. RGB identity skips and RGB means are deliberately not transferred.
"""
from __future__ import annotations

import torch
from torch import nn

ARCHITECTURES = ('pix2pix_unet', 'anyir_gan', 'mambairv2_gan', 'resnet6_gan', 'restormer_gan')
CONFIGS = {
    'resnet6_gan': {'width': 64, 'norm': 'batch', 'generator': 'resnet_6blocks'},
    'restormer_gan': {'dim': 24, 'num_blocks': [2, 2, 2, 2],
                      'num_refinement_blocks': 2, 'heads': [1, 2, 4, 8]},
    'pix2pix_unet': {'width': 64, 'norm': 'batch', 'generator': 'unet_256'},
    'anyir_gan': {'dim': 28, 'num_blocks': [3, 5, 5, 7],
                  'num_refinement_blocks': 4, 'heads': [1, 2, 4, 8]},
    'mambairv2_gan': {'embed_dim': 48, 'd_state': 8, 'depths': [2, 2, 2, 2],
                      'num_heads': [4, 4, 4, 4], 'window_size': 16,
                      'inner_rank': 32, 'num_tokens': 64, 'mlp_ratio': 2.},
}


def make_generator(architecture, input_channels=12, config=None):
    if architecture not in ARCHITECTURES:
        raise ValueError(f'Unknown generator architecture: {architecture}')
    if input_channels != 12:
        raise ValueError('This ablation requires four RRENIR stages (12 channels).')
    settings = dict(CONFIGS[architecture])
    if config:
        settings.update(config)
    if architecture in ('pix2pix_unet', 'resnet6_gan'):
        from .pix2pix import enable_imports
        enable_imports()
        from models.networks import define_G
        return define_G(input_channels, 3, settings['width'], settings['generator'], norm=settings['norm'])
    if architecture == 'restormer_gan':
        from ._vendor.modern_gans.restormer_upstream import Restormer

        class TemporalRestormer(Restormer):
            def forward(self, x):
                e1 = self.encoder_level1(self.patch_embed(x))
                e2 = self.encoder_level2(self.down1_2(e1))
                e3 = self.encoder_level3(self.down2_3(e2))
                latent = self.latent(self.down3_4(e3))
                d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(latent), e3], 1)))
                d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
                d1 = self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1))
                return torch.tanh(self.output(self.refinement(d1)))

        return TemporalRestormer(inp_channels=input_channels, out_channels=3, **settings)
    if architecture == 'anyir_gan':
        from ._vendor.modern_gans.anyir_upstream import AnyIR

        class TemporalAnyIR(AnyIR):
            def forward(self, x):
                e1 = self.encoder_level1(self.patch_embed(x))
                e2 = self.encoder_level2(self.down1_2(e1))
                e3 = self.encoder_level3(self.down2_3(e2))
                latent = self.reduce_dim_level3(self.latent(self.down3_4(e3)))
                d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(latent), e3], 1)))
                d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
                d1 = self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1))
                return torch.tanh(self.output(self.refinement(d1)))

        return TemporalAnyIR(inp_channels=input_channels, out_channels=3, **settings)
    from ._vendor.modern_gans.mambairv2 import MambaIRv2

    class TemporalMambaIRv2(MambaIRv2):
        def forward(self, x):
            if x.shape[-2] % self.window_size or x.shape[-1] % self.window_size:
                raise ValueError('MambaIRv2 temporal inputs must be divisible by the window size.')
            params = {'attn_mask': self.calculate_mask(x.shape[-2:]).to(x.device),
                      'rpi_sa': self.relative_position_index_SA}
            first = self.conv_first(x)
            residual = self.conv_after_body(self.forward_features(first, params)) + first
            return torch.tanh(self.conv_last(residual))

    generator = TemporalMambaIRv2(img_size=256, in_chans=input_channels,
                                 upscale=1, upsampler='', img_range=1., **settings)
    generator.conv_last = nn.Conv2d(settings['embed_dim'], 3, 3, padding=1)
    return generator


def adversarial_step(generator, discriminator, source, target, optimizer_g, optimizer_d, *, check_gradients=False):
    """Original Pix2Pix vanilla + 100 L1; both networks are updated once."""
    from .pix2pix import enable_imports
    enable_imports()
    from models.networks import GANLoss
    objective = GANLoss('vanilla').to(source.device)
    # D consumes detached samples. Do not retain an unused G graph while
    # constructing the second G forward, especially for restoration backbones.
    with torch.no_grad():
        fake = generator(source)
    optimizer_d.zero_grad(set_to_none=True)
    loss_d = .5 * (objective(discriminator(torch.cat([source, fake.detach()], 1)), False) +
                   objective(discriminator(torch.cat([source, target], 1)), True))
    if not torch.isfinite(loss_d):
        raise FloatingPointError('Nonfinite discriminator loss')
    loss_d.backward()
    if check_gradients:
        norms = torch.stack([p.grad.norm() for p in discriminator.parameters() if p.grad is not None])
        if not torch.isfinite(norms).all():
            raise FloatingPointError('Nonfinite discriminator gradient')
    optimizer_d.step()
    del fake
    optimizer_g.zero_grad(set_to_none=True)
    fake = generator(source)
    l1 = nn.functional.l1_loss(fake, target)
    loss_g = objective(discriminator(torch.cat([source, fake], 1)), True) + 100 * l1
    if not torch.isfinite(loss_g):
        raise FloatingPointError('Nonfinite generator loss')
    loss_g.backward()
    if check_gradients:
        norms = torch.stack([p.grad.norm() for p in generator.parameters() if p.grad is not None])
        if not torch.isfinite(norms).all():
            raise FloatingPointError('Nonfinite generator gradient')
    optimizer_g.step()
    return {'loss_d': float(loss_d.detach()), 'loss_g': float(loss_g.detach()), 'l1': float(l1.detach())}

import pytest
import torch

from milho_experiment.gan_variants import (
    GanVariant, adversarial_losses, augment_pair, generator_adversarial_loss,
    sample_spatial_augment, train_variant,
)


@pytest.mark.parametrize("mode", ["vanilla", "hinge", "lsgan"])
def test_adversarial_losses_are_finite_and_differentiable(mode):
    real = torch.ones(2, 1, 3, 3, requires_grad=True)
    fake = torch.zeros(2, 1, 3, 3, requires_grad=True)
    d_loss, _ = adversarial_losses(real, fake, mode)
    g_loss = generator_adversarial_loss(fake, mode)
    assert torch.isfinite(d_loss) and torch.isfinite(g_loss)
    d_loss.backward(retain_graph=True)
    g_loss.backward()
    assert real.grad is not None and fake.grad is not None


def test_diffaugment_preserves_pair_alignment_and_generator_gradient():
    source = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8) / 32 - 1
    image = source.clone().requires_grad_()
    params = sample_spatial_augment(1, 8, 8, source.device)
    pair = augment_pair(source, image, params)
    torch.testing.assert_close(pair[:, :1], pair[:, 1:])
    pair[:, 1:].sum().backward()
    assert image.grad is not None and image.grad.abs().sum() > 0


def test_vectorized_diffaugment_matches_original_spatial_transform():
    source = torch.arange(2 * 8 * 8, dtype=torch.float32).reshape(2, 1, 8, 8)
    image = source + 100
    params = (torch.tensor([1, -1]), torch.tensor([-1, 1]),
              torch.tensor([2, 4]), torch.tensor([3, 1]), 1, 1, 1)
    actual = augment_pair(source, image, params)
    pair = torch.cat([source, image], 1)
    padded = torch.nn.functional.pad(pair, (1, 1, 1, 1), value=-1)
    expected = []
    for index in range(2):
        sy, sx, cy, cx = (int(params[k][index]) for k in range(4))
        result = padded[index:index + 1, :, 1 - sy:9 - sy, 1 - sx:9 - sx].clone()
        result[:, :, cy:cy + 1, cx:cx + 1] = -1
        expected.append(result)
    torch.testing.assert_close(actual, torch.cat(expected))


@pytest.mark.parametrize("mode,scales", [("vanilla", 1), ("hinge", 1), ("lsgan", 2)])
def test_short_variant_training(mode, scales):
    from milho_experiment.pix2pix import enable_imports
    enable_imports()
    generator = torch.nn.Sequential(torch.nn.Conv2d(3, 3, 1), torch.nn.Tanh())
    source = torch.randn(2, 3, 64, 64)
    target = torch.randn(2, 3, 64, 64).tanh()
    variant = GanVariant(mode, diffaugment=True, feature_matching=True,
                         discriminator_scales=scales)
    trained, history, duration = train_variant(generator, [(source, target)], variant, 3,
                                                torch.device("cpu"), 1)
    assert trained is generator and len(history) == 1 and duration >= 0
    assert all(torch.isfinite(torch.tensor(value)) for key, value in history[0].items()
               if key != "epoch")

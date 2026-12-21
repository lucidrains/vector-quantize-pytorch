#!/usr/bin/env uv run
# /// script
# dependencies = [
#   "torch",
#   "torchvision",
#   "tqdm",
#   "fire",
#   "einops",
#   "einx",
# ]
# ///

"""
Unified AutoEncoder example: swap ANY quantizer in vector-quantize-pytorch
on the same encoder / decoder with a single `--quantizer` flag.

    python examples/autoencoder_framework.py --quantizer vq|rvq|grvq|fsq|rfsq|grfsq|fsp|lfq|rlfq|grlfq|sim_vq|rsim_vq|latent|hq|binary
"""

from __future__ import annotations

import fire
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm.auto import tqdm

from vector_quantize_pytorch import (
    FSP,
    FSQ,
    LFQ,
    AutoEncoder,
    AutoEncoderTrainer,
    BinaryMapper,
    GroupedResidualFSQ,
    GroupedResidualLFQ,
    GroupedResidualVQ,
    HierarchicalVQ,
    LatentQuantize,
    ResidualFSQ,
    ResidualLFQ,
    ResidualSimVQ,
    ResidualVQ,
    SimVQ,
    VectorQuantize,
)

# encoder / decoder

def make_conv_encoder(dim = 32):
    return [
        nn.Conv2d(1, 16, kernel_size = 3, padding = 1),
        nn.MaxPool2d(kernel_size = 2, stride = 2),
        nn.GELU(),
        nn.Conv2d(16, dim, kernel_size = 3, padding = 1),
        nn.MaxPool2d(kernel_size = 2, stride = 2),
    ]

def make_conv_decoder(dim = 32):
    return [
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv2d(dim, 16, kernel_size = 3, padding = 1),
        nn.GELU(),
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv2d(16, 1, kernel_size = 3, padding = 1),
    ]

# quantizer presets

def make_quantizer(name, dim = 32, num_codes = 256):
    presets = dict(
        vq = lambda: VectorQuantize(dim = dim, codebook_size = num_codes, kmeans_init = True),
        rvq = lambda: ResidualVQ(dim = dim, num_quantizers = 4, codebook_size = num_codes, quantize_dropout = True),
        grvq = lambda: GroupedResidualVQ(dim = dim, groups = 2, num_quantizers = 4, codebook_size = num_codes),
        fsq = lambda: FSQ(levels = [8, 6, 5]),
        rfsq = lambda: ResidualFSQ(dim = dim, levels = [8, 6, 5], num_quantizers = 4),
        grfsq = lambda: GroupedResidualFSQ(dim = dim, groups = 2, levels = [8, 6, 5], num_quantizers = 4),
        fsp = lambda: FSP(levels = [8, 6, 5], quantize_rate = 0.5),
        lfq = lambda: LFQ(codebook_size = num_codes, spherical = True, entropy_loss_weight = 0.02),
        rlfq = lambda: ResidualLFQ(dim = dim, num_quantizers = 4, codebook_size = num_codes),
        grlfq = lambda: GroupedResidualLFQ(dim = dim, groups = 2, num_quantizers = 4, codebook_size = num_codes),
        sim_vq = lambda: SimVQ(dim = dim, codebook_size = num_codes),
        rsim_vq = lambda: ResidualSimVQ(dim = dim, num_quantizers = 4, codebook_size = num_codes),
        latent = lambda: LatentQuantize(levels = [5, 5, 8], dim = dim),
        hq = lambda: HierarchicalVQ(dim = dim, codebook_size = num_codes, scales = (1, 2, 4, 7), accept_image_fmap = True, kmeans_init = True),
        binary = lambda: BinaryMapper(bits = 8, deterministic_on_eval = True),
    )

    key = name.lower().strip()
    assert key in presets, f'unknown quantizer {name!r}; choose from {sorted(presets)}'
    return presets[key]()

# train

def train(
    quantizer = 'vq',
    steps = 500,
    eval_every = 100,
    lr = 3e-4,
    dim = 32,
    num_codes = 256,
    quantize_loss_weight = 1.,
    warmup_steps = 0,
    ema_decay = None,
    batch_size = 256,
    seed = 1234,
):
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    ae = AutoEncoder(
        encoder = make_conv_encoder(dim),
        quantizer = make_quantizer(quantizer, dim = dim, num_codes = num_codes),
        decoder = make_conv_decoder(dim),
        dim = dim,
        output_activation = nn.Tanh(),
        recon_loss = 'l1',
        quantize_loss_weight = quantize_loss_weight,
    )

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    train_loader = DataLoader(
        datasets.FashionMNIST(root = '~/data/fashion_mnist', train = True, download = True, transform = transform),
        batch_size = batch_size,
        shuffle = True,
    )

    val_loader = DataLoader(
        datasets.FashionMNIST(root = '~/data/fashion_mnist', train = False, download = True, transform = transform),
        batch_size = batch_size,
        shuffle = False,
    )

    trainer = AutoEncoderTrainer(
        ae,
        lr = lr,
        ema_decay = ema_decay,
        quantizer_warmup_steps = warmup_steps,
        kmeans_init_batches = 2,
        device = device,
    )

    pbar = tqdm(total = steps)

    def on_step(out):
        pbar.update(1)
        active = out.metrics.utilization * 100. if out.metrics else 0.
        pbar.set_description(
            f'[{quantizer}] rec: {out.recon_loss:.3f} | q: {out.quantize_loss:.3f} | active: {active:.1f}%'
        )

    def on_eval(step, ev):
        util = ev.metrics.utilization * 100. if ev.metrics else 0.
        perp = ev.metrics.perplexity if ev.metrics else 0.
        tqdm.write(f'[step {step}] val rec: {ev.recon_loss:.4f} | active: {util:.1f}% | perp: {perp:.1f}')

    trainer.fit(
        train_loader,
        steps = steps,
        val_loader = val_loader,
        eval_every = eval_every,
        eval_max_batches = 20,
        eval_use_ema = ema_decay is not None,
        metrics_every = 1,
        on_step_end = on_step,
        on_eval_end = on_eval,
    )
    pbar.close()

    # verify exact tokenize -> detokenize round-trip

    sample_x, _ = next(iter(val_loader))
    sample_x = sample_x[:4].to(device)
    tokens = ae.tokenize(sample_x)
    max_diff = (ae.detokenize(tokens) - ae.reconstruct(sample_x)).abs().max().item()
    print(f'round-trip max diff: {max_diff:.2e}')

if __name__ == '__main__':
    fire.Fire(train)

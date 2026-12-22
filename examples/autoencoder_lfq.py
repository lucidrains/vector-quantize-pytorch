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

from functools import partial

import fire
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm.auto import tqdm

from vector_quantize_pytorch import LFQ, AutoEncoder, AutoEncoderTrainer

# classes

def LFQAutoEncoder(codebook_size, **vq_kwargs):
    encoder = [
        nn.Conv2d(1, 16, kernel_size = 3, stride = 1, padding = 1),
        nn.MaxPool2d(kernel_size = 2, stride = 2),
        nn.GELU(),
        nn.Conv2d(16, 32, kernel_size = 3, stride = 1, padding = 1),
        nn.MaxPool2d(kernel_size = 2, stride = 2),
        nn.GroupNorm(4, 32, affine = False),
    ]

    decoder = [
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv2d(32, 16, kernel_size = 3, stride = 1, padding = 1),
        nn.GELU(),
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv2d(16, 1, kernel_size = 3, stride = 1, padding = 1),
    ]

    return AutoEncoder(
        encoder = encoder,
        quantizer = LFQ(codebook_size = codebook_size, **vq_kwargs),
        decoder = decoder,
        dim = 32,
        output_activation = partial(torch.clamp, min = -1., max = 1.),
        recon_loss = 'l1',
    )

def train(
    train_iter = 1000,
    lr = 3e-4,
    codebook_size = 256,
    seed = 1234,
    entropy_loss_weight = 0.02,
    diversity_gamma = 1.,
    spherical = True,
    batch_size = 256,
    orthogonal_rotation = False
):
    torch.random.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = LFQAutoEncoder(
        codebook_size = codebook_size,
        entropy_loss_weight = entropy_loss_weight,
        diversity_gamma = diversity_gamma,
        spherical = spherical,
        orthogonal_rotation = orthogonal_rotation,
    )

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = DataLoader(
        datasets.FashionMNIST(root = '~/data/fashion_mnist', train = True, download = True, transform = transform),
        batch_size = batch_size,
        shuffle = True,
    )

    trainer = AutoEncoderTrainer(
        model,
        lr = lr,
        max_grad_norm = None,
        device = device,
    )

    pbar = tqdm(total = train_iter)

    def on_step(out):
        pbar.update(1)
        active = out.metrics.utilization * 100. if out.metrics else 0.
        pbar.set_description(
            f'rec loss: {out.recon_loss:.3f} | '
            f'entropy aux loss: {out.quantize_loss:.3f} | '
            f'active %: {active:.3f}'
        )

    trainer.fit(
        train_dataset,
        steps = train_iter,
        metrics_every = 1,
        on_step_end = on_step,
    )
    pbar.close()

if __name__ == '__main__':
    fire.Fire(train)

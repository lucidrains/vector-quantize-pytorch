#!/usr/bin/env uv run
# /// script
# dependencies = [
#   "torch",
#   "torchvision",
#   "tqdm",
#   "fire",
# ]
# ///

from __future__ import annotations

from functools import partial

import fire
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm.auto import tqdm

from vector_quantize_pytorch import FSP, AutoEncoder, AutoEncoderTrainer

# classes

def SimpleFSPAutoEncoder(
    levels: list[int] | tuple[int, ...],
    act_name: str = 'tanh',
    quantize_rate: float = 0.5,
    need_inv_act: bool = False,
    vector_norm: str = 'var_tanh',
    norm_loss_weight: float = 1.,
):
    encoder = [
        nn.Conv2d(1, 16, kernel_size = 3, stride = 1, padding = 1),
        nn.MaxPool2d(kernel_size = 2, stride = 2),
        nn.GELU(),
        nn.Conv2d(16, 32, kernel_size = 3, stride = 1, padding = 1),
        nn.MaxPool2d(kernel_size = 2, stride = 2),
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
        quantizer = FSP(
            levels,
            act_name = act_name,
            quantize_rate = quantize_rate,
            need_inv_act = need_inv_act,
            vector_norm = vector_norm,
        ),
        decoder = decoder,
        dim = 32,
        output_activation = partial(torch.clamp, min = -1., max = 1.),
        recon_loss = 'l1',
        quantize_loss_weight = norm_loss_weight,
    )

def train(
    train_iter = 1000,
    lr = 3e-4,
    levels = (8, 6, 5),
    seed = 1234,
    batch_size = 256,
    act_name = 'tanh',
    quantize_rate = 0.5,
    need_inv_act = False,
    vector_norm = 'var_tanh',
    norm_loss_weight = 1.,
):
    torch.random.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = SimpleFSPAutoEncoder(
        levels,
        act_name = act_name,
        quantize_rate = quantize_rate,
        need_inv_act = need_inv_act,
        vector_norm = vector_norm,
        norm_loss_weight = norm_loss_weight,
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
            f'norm loss: {out.quantize_loss:.4f} | '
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

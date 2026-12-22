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

try:
    import fire
except ImportError:  # pragma: no cover
    fire = None

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm.auto import tqdm

from vector_quantize_pytorch import AutoEncoder, AutoEncoderTrainer, HierarchicalVQ

# classes

def SimpleHQAutoEncoder(
    dim = 32,
    scales = (1, 2, 4, 7),
    quant_resi = 0.5,
    share_quant_resi = 1,
    rotation_trick = False,
    alpha = 10.,
    **hq_kwargs
):
    encoder = [
        nn.Conv2d(1, 16, kernel_size = 3, stride = 1, padding = 1),
        nn.MaxPool2d(kernel_size = 2, stride = 2),
        nn.GELU(),
        nn.Conv2d(16, dim, kernel_size = 3, stride = 1, padding = 1),
        nn.MaxPool2d(kernel_size = 2, stride = 2),
    ]

    decoder = [
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv2d(dim, 16, kernel_size = 3, stride = 1, padding = 1),
        nn.GELU(),
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv2d(16, 1, kernel_size = 3, stride = 1, padding = 1),
    ]

    return AutoEncoder(
        encoder = encoder,
        quantizer = HierarchicalVQ(
            dim = dim,
            accept_image_fmap = True,
            scales = scales,
            quant_resi = quant_resi,
            share_quant_resi = share_quant_resi,
            rotation_trick = rotation_trick,
            **hq_kwargs
        ),
        decoder = decoder,
        output_activation = partial(torch.clamp, min = -1., max = 1.),
        recon_loss = 'l1',
        quantize_loss_weight = alpha,
    )

def train(
    train_iter = 1000,
    lr = 3e-4,
    dim = 32,
    num_codes = 512,
    seed = 1234,
    scales = (1, 2, 4, 7),
    quant_resi = 0.5,
    share_quant_resi = 1,
    rotation_trick = False,
    alpha = 10.,
    batch_size = 256
):
    torch.random.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = SimpleHQAutoEncoder(
        dim = dim,
        scales = scales,
        quant_resi = quant_resi,
        share_quant_resi = share_quant_resi,
        rotation_trick = rotation_trick,
        alpha = alpha,
        codebook_size = num_codes,
        kmeans_init = True,
        kmeans_iters = 10,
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
        kmeans_init_batches = 1,
        device = device,
    )

    pbar = tqdm(total = train_iter)

    def on_step(out):
        pbar.update(1)
        active = out.metrics.utilization * 100. if out.metrics else 0.
        pbar.set_description(
            f'rec loss: {out.recon_loss:.3f} | '
            f'cmt loss: {out.quantize_loss:.3f} | '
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
    if fire is None:
        raise ImportError('fire is required to use the CLI entrypoint for this example')
    fire.Fire(train)

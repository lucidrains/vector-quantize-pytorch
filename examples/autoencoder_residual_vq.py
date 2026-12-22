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

from vector_quantize_pytorch import AutoEncoder, AutoEncoderTrainer, ResidualVQ

# classes

def ResidualVQAutoEncoder(
    dim = 32,
    codebook_dim = 32,
    codebook_size = 512,
    num_quantizers = 4,
    beam_size = 2,
    eval_beam_size = 3,
    quantize_dropout = True,
    alpha = 10.,
    **vq_kwargs
):
    encoder = [
        nn.Conv2d(1, 16, kernel_size = 3, stride = 1, padding = 1),
        nn.MaxPool2d(kernel_size = 2, stride = 2),
        nn.GELU(),
        nn.Conv2d(16, dim, kernel_size = 3, stride = 1, padding = 1),
        nn.MaxPool2d(kernel_size = 2, stride = 2),
        nn.GELU(),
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
        quantizer = ResidualVQ(
            dim = dim,
            codebook_dim = codebook_dim,
            codebook_size = codebook_size,
            num_quantizers = num_quantizers,
            quantize_dropout = quantize_dropout,
            beam_size = beam_size,
            eval_beam_size = eval_beam_size,
            **vq_kwargs
        ),
        decoder = decoder,
        output_activation = partial(torch.clamp, min = -1., max = 1.),
        recon_loss = 'l1',
        quantize_loss_weight = alpha,
    )

def get_data_loader(
    root = '~/data/fashion_mnist',
    train = True,
    batch_size = 256
):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.FashionMNIST(
        root = root,
        train = train,
        download = True,
        transform = transform
    )

    return DataLoader(dataset, batch_size = batch_size, shuffle = train)

def train(
    train_iter = 2000,
    eval_every = 250,
    lr = 3e-4,
    dim = 32,
    codebook_dim = 32,
    num_codes = 512,
    num_quantizers = 4,
    beam_size = 2,
    eval_beam_size = 3,
    alpha = 10.,
    batch_size = 128,
    seed = 1234
):
    torch.random.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = ResidualVQAutoEncoder(
        dim = dim,
        codebook_dim = codebook_dim,
        codebook_size = num_codes,
        num_quantizers = num_quantizers,
        beam_size = beam_size,
        eval_beam_size = eval_beam_size,
        alpha = alpha,
    )

    train_data_loader = get_data_loader(train = True, batch_size = batch_size)
    test_data_loader = get_data_loader(train = False, batch_size = batch_size)

    trainer = AutoEncoderTrainer(
        model,
        lr = lr,
        max_grad_norm = None,
        device = device,
    )

    pbar = tqdm(total = train_iter)

    def on_step(out):
        pbar.update(1)
        pbar.set_description(
            f'train rec loss: {out.recon_loss:.3f} | '
            f'cmt loss: {out.quantize_loss:.3f}'
        )

    def on_eval(step, ev):
        usage = ev.metrics.utilization * 100. if ev.metrics else 0.
        tqdm.write(f'\n[step {step}] test rec loss: {ev.recon_loss:.3f} | codebook usage: {usage:.1f}%\n')

    trainer.fit(
        train_data_loader,
        steps = train_iter,
        val_loader = test_data_loader,
        eval_every = eval_every,
        eval_max_batches = 50,
        on_step_end = on_step,
        on_eval_end = on_eval,
    )
    pbar.close()

def verify_beam(
    train_iter = 200,
    iters = 20,
    beams = (1, 2, 3, 4, 8),
    lr = 3e-4,
    dim = 32,
    codebook_dim = 32,
    num_codes = 512,
    num_quantizers = 4,
    alpha = 10.,
    batch_size = 128,
    seed = 0
):
    """train residual vq autoencoder with beam search, then sweep eval beam sizes
    on the held-out split with fixed weights - loss should drop (or stay flat) with more beams"""

    torch.random.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = ResidualVQAutoEncoder(
        dim = dim,
        codebook_dim = codebook_dim,
        codebook_size = num_codes,
        num_quantizers = num_quantizers,
        beam_size = 2,
        eval_beam_size = 1,
        alpha = alpha,
    )

    train_data_loader = get_data_loader(train = True, batch_size = batch_size)
    test_data_loader = get_data_loader(train = False, batch_size = batch_size)

    trainer = AutoEncoderTrainer(
        model,
        lr = lr,
        max_grad_norm = None,
        device = device,
    )

    trainer.fit(train_data_loader, steps = train_iter)

    # note: commit loss is only reported for beam > 1, as topk ranking computes it; beam 1 is plain quantize

    print(f'\nbeam sweep (fixed weights):\n{"beam":>6} {"rec":>9} {"commit":>10}')

    for beam in beams:
        model.quantizer.eval_beam_size = beam
        ev = trainer.evaluate(test_data_loader, max_batches = iters)
        print(f'{beam:>6} {ev.recon_loss:>9.5f} {ev.quantize_loss:>10.5f}')

if __name__ == '__main__':
    fire.Fire({'train': train, 'verify_beam': verify_beam})

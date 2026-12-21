from __future__ import annotations

import math

import pytest
import torch
from einops import rearrange
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from vector_quantize_pytorch import (
    FSP,
    FSQ,
    LFQ,
    AutoEncoder,
    AutoEncoderReturn,
    AutoEncoderTrainer,
    BinaryMapper,
    CodebookMetrics,
    CodebookUsageTracker,
    GroupedResidualFSQ,
    GroupedResidualLFQ,
    GroupedResidualVQ,
    HierarchicalVQ,
    LatentQuantize,
    LossBreakdown,
    RandomProjectionQuantizer,
    ResidualFSQ,
    ResidualLFQ,
    ResidualSimVQ,
    ResidualVQ,
    SimVQ,
    VectorQuantize,
)
from vector_quantize_pytorch.autoencoder import needs_kmeans_init

# helpers

def conv2d_enc_dec(in_ch = 1, dim = 16):
    encoder = [
        nn.Conv2d(in_ch, dim, kernel_size = 3, stride = 2, padding = 1),
        nn.GELU(),
        nn.Conv2d(dim, dim, kernel_size = 3, stride = 2, padding = 1),
    ]
    decoder = [
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv2d(dim, dim, kernel_size = 3, padding = 1),
        nn.GELU(),
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv2d(dim, in_ch, kernel_size = 3, padding = 1),
    ]
    return encoder, decoder

def mlp_enc_dec(in_dim = 12, dim = 16):
    encoder = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.Linear(dim, dim))
    decoder = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, in_dim))
    return encoder, decoder

def conv1d_enc_dec(in_ch = 2, dim = 16):
    encoder = nn.Sequential(
        nn.Conv1d(in_ch, dim, kernel_size = 3, padding = 1),
        nn.GELU(),
        nn.Conv1d(dim, dim, kernel_size = 3, padding = 1),
    )
    decoder = nn.Sequential(
        nn.Conv1d(dim, dim, kernel_size = 3, padding = 1),
        nn.GELU(),
        nn.Conv1d(dim, in_ch, kernel_size = 3, padding = 1),
    )
    return encoder, decoder

def conv3d_enc_dec(in_ch = 1, dim = 16):
    encoder = nn.Sequential(
        nn.Conv3d(in_ch, dim, kernel_size = 3, stride = 2, padding = 1),
        nn.GELU(),
    )
    decoder = nn.Sequential(
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv3d(dim, in_ch, kernel_size = 3, padding = 1),
    )
    return encoder, decoder

# 1. Full quantizer matrix on 4D Conv2d image autoencoder

IMAGE_QUANTIZER_CASES = [
    pytest.param(lambda d: VectorQuantize(dim = d, codebook_size = 32), False, id = 'vq-default'),
    pytest.param(lambda d: VectorQuantize(dim = d, codebook_size = 32, accept_image_fmap = True), False, id = 'vq-image-fmap'),
    pytest.param(lambda d: VectorQuantize(dim = d, codebook_dim = 4, heads = 4, separate_codebook_per_head = True, codebook_size = 32), False, id = 'vq-multihead-sep'),
    pytest.param(lambda d: VectorQuantize(dim = d, codebook_dim = 4, heads = 4, separate_codebook_per_head = False, codebook_size = 32), False, id = 'vq-multihead-shared'),
    pytest.param(lambda d: VectorQuantize(dim = d, codebook_size = 32, affine_param = True), False, id = 'vq-affine'),
    pytest.param(lambda d: VectorQuantize(dim = d, codebook_size = 32, directional_reparam = True, dead_code_threshold_ratio = 0.1), False, id = 'vq-diveq'),
    pytest.param(
        lambda d: VectorQuantize(
            dim = d,
            codebook_size = 32,
            vq_bridge = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)),
            learnable_codebook = True,
            ema_update = False,
        ),
        False,
        id = 'vq-bridge',
    ),
    pytest.param(lambda d: ResidualVQ(dim = d, num_quantizers = 3, codebook_size = 32), False, id = 'rvq'),
    pytest.param(lambda d: ResidualVQ(dim = d, num_quantizers = 3, codebook_size = 32, shared_codebook = True), False, id = 'rvq-shared'),
    pytest.param(lambda d: ResidualVQ(dim = d, codebook_size = (8, 16, 32)), False, id = 'rvq-nonuniform'),
    pytest.param(lambda d: ResidualVQ(dim = d, num_quantizers = 3, codebook_size = 32, quantize_dropout = True), False, id = 'rvq-dropout'),
    pytest.param(lambda d: ResidualVQ(dim = d, num_quantizers = 3, codebook_size = 32, diveq = True), False, id = 'rvq-diveq'),
    pytest.param(lambda d: GroupedResidualVQ(dim = d, groups = 2, num_quantizers = 3, codebook_size = 32), False, id = 'grvq'),
    pytest.param(lambda d: FSQ(levels = [5, 4, 3], dim = d), False, id = 'fsq-with-dim'),
    pytest.param(lambda d: FSQ(levels = [5, 4, 3]), True, id = 'fsq-auto-proj'),
    pytest.param(lambda d: FSQ(levels = [5, 5, 5], dim = d, num_codebooks = 2, orthogonal_rotation = True), False, id = 'fsq-multicb-ortho'),
    pytest.param(lambda d: FSQ(levels = [5, 4, 3], dim = d, materialize_codebook = False), False, id = 'fsq-unmaterialized'),
    pytest.param(lambda d: ResidualFSQ(dim = d, levels = [5, 4, 3], num_quantizers = 3), False, id = 'rfsq'),
    pytest.param(lambda d: ResidualFSQ(dim = d, levels = [5, 4, 3], num_quantizers = 3, is_channel_first = True), False, id = 'rfsq-cf'),
    pytest.param(lambda d: GroupedResidualFSQ(dim = d, groups = 2, levels = [5, 4], num_quantizers = 3), False, id = 'grfsq'),
    pytest.param(lambda d: FSP(levels = [5, 4, 3], dim = d), False, id = 'fsp'),
    pytest.param(lambda d: FSP(levels = [5, 4, 3], channel_first = True), True, id = 'fsp-auto-proj-cf'),
    pytest.param(lambda d: LFQ(dim = d, codebook_size = 32), False, id = 'lfq'),
    pytest.param(lambda d: LFQ(codebook_size = 32, spherical = True), True, id = 'lfq-auto-proj-spherical'),
    pytest.param(lambda d: LFQ(dim = d, codebook_size = 16, num_codebooks = 2), False, id = 'lfq-multicb'),
    pytest.param(lambda d: ResidualLFQ(dim = d, num_quantizers = 3, codebook_size = 16), False, id = 'rlfq'),
    pytest.param(lambda d: GroupedResidualLFQ(dim = d, groups = 2, num_quantizers = 3, codebook_size = 16), False, id = 'grlfq'),
    pytest.param(lambda d: SimVQ(dim = d, codebook_size = 32), False, id = 'simvq'),
    pytest.param(lambda d: SimVQ(dim = d, codebook_size = 32, channel_first = True), False, id = 'simvq-cf'),
    pytest.param(
        lambda d: SimVQ(
            dim = d,
            codebook_size = 32,
            codebook_transform = nn.Sequential(nn.Linear(d, d * 2), nn.ReLU(), nn.Linear(d * 2, d)),
        ),
        False,
        id = 'simvq-mlp',
    ),
    pytest.param(lambda d: ResidualSimVQ(dim = d, num_quantizers = 3, codebook_size = 32), False, id = 'rsimvq'),
    pytest.param(lambda d: ResidualSimVQ(dim = d, num_quantizers = 3, codebook_size = 32, channel_first = True, quantize_dropout = True), False, id = 'rsimvq-cf-dropout'),
    pytest.param(lambda d: LatentQuantize(levels = [5, 5, 4], dim = d), False, id = 'latentq'),
    pytest.param(lambda d: LatentQuantize(levels = [5, 5], dim = d, num_codebooks = 2), False, id = 'latentq-multicb'),
    pytest.param(lambda d: HierarchicalVQ(dim = d, codebook_size = 32, scales = (1, 2, 4), accept_image_fmap = True, kmeans_init = False), False, id = 'hq-shared'),
    pytest.param(lambda d: HierarchicalVQ(dim = d, codebook_size = (8, 16, 32), scales = (1, 2, 4), accept_image_fmap = True, shared_codebook = False, kmeans_init = False), False, id = 'hq-per-level'),
    pytest.param(lambda d: BinaryMapper(bits = 5, deterministic_on_eval = True), True, id = 'binary-mapper'),
]

@pytest.mark.parametrize('make_q, needs_dim', IMAGE_QUANTIZER_CASES)
def test_4d_image_autoencoder_all_quantizers(make_q, needs_dim):
    torch.manual_seed(0)
    dim = 16
    enc, dec = conv2d_enc_dec(in_ch = 1, dim = dim)

    ae = AutoEncoder(
        encoder = enc,
        quantizer = make_q(dim),
        decoder = dec,
        dim = dim if needs_dim else None,
        recon_loss = 'l1',
        quantize_loss_weight = 0.5,
    )

    x = torch.randn(2, 1, 16, 16)

    # 1. Default forward: unpackable AND attribute-accessible NamedTuple

    out = ae(x)
    assert isinstance(out, AutoEncoderReturn)
    recon, indices, loss = out
    assert recon.shape == x.shape
    assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)

    loss.backward()
    enc_grads = [p.grad for p in ae.encoder.parameters() if p.grad is not None]
    dec_grads = [p.grad for p in ae.decoder.parameters() if p.grad is not None]
    assert enc_grads and all(torch.isfinite(g).all() for g in enc_grads)
    assert dec_grads and all(torch.isfinite(g).all() for g in dec_grads)

    # 2. return_loss, return_loss_breakdown, codebook_metrics

    ae.zero_grad()
    loss_only = ae(x, return_loss = True)
    assert torch.is_tensor(loss_only) and loss_only.ndim == 0

    loss_val, breakdown = ae(x, return_loss = True, return_loss_breakdown = True)
    assert isinstance(breakdown, LossBreakdown)
    assert torch.isfinite(loss_val) and torch.isfinite(breakdown.recon) and torch.isfinite(breakdown.quantize)

    recon_b, idx_b, loss_b, breakdown_b = ae(x, return_loss_breakdown = True)
    assert recon_b.shape == x.shape and breakdown_b is not None

    metrics = ae.codebook_metrics(idx_b)
    assert metrics is not None and 0. <= metrics.utilization <= 1.
    assert metrics.to_dict()

    # 3. Exact eval round-trip: detokenize(tokenize(x)) == reconstruct(x)

    is_stochastic_eval = isinstance(ae.quantizer, ResidualVQ) and ae.quantizer.diveq
    tokens = ae.tokenize(x)
    detok = ae.detokenize(tokens)
    recon_eval = ae.reconstruct(x)
    assert detok.shape == x.shape

    if not is_stochastic_eval:
        assert torch.allclose(detok, recon_eval, atol = 1e-4), (
            f'max diff = {(detok - recon_eval).abs().max().item()}'
        )

    # 4. Stateless decode on a fresh instance reloaded via state_dict

    enc2, dec2 = conv2d_enc_dec(in_ch = 1, dim = dim)
    ae_fresh = AutoEncoder(
        encoder = enc2,
        quantizer = make_q(dim),
        decoder = dec2,
        dim = dim if needs_dim else None,
        recon_loss = 'l1',
    )
    ae_fresh.load_state_dict(ae.state_dict())
    detok_fresh = ae_fresh.detokenize(tokens)
    assert torch.allclose(detok_fresh, detok if is_stochastic_eval else recon_eval, atol = 1e-4)

# 2. 2D vector, 3D sequence (channel-last & channel-first), 4D channel-last, and 5D video

GENERIC_QUANTIZERS = [
    pytest.param(lambda d: VectorQuantize(dim = d, codebook_size = 16), False, id = 'vq'),
    pytest.param(lambda d: ResidualVQ(dim = d, num_quantizers = 2, codebook_size = 16), False, id = 'rvq'),
    pytest.param(lambda d: GroupedResidualVQ(dim = d, groups = 2, num_quantizers = 2, codebook_size = 16), False, id = 'grvq'),
    pytest.param(lambda d: FSQ(levels = [5, 4], dim = d), False, id = 'fsq'),
    pytest.param(lambda d: ResidualFSQ(dim = d, levels = [5, 4], num_quantizers = 2), False, id = 'rfsq'),
    pytest.param(lambda d: GroupedResidualFSQ(dim = d, groups = 2, levels = [5, 4], num_quantizers = 2), False, id = 'grfsq'),
    pytest.param(lambda d: FSP(levels = [5, 4], dim = d), False, id = 'fsp'),
    pytest.param(lambda d: LFQ(dim = d, codebook_size = 16), False, id = 'lfq'),
    pytest.param(lambda d: ResidualLFQ(dim = d, num_quantizers = 2, codebook_size = 16), False, id = 'rlfq'),
    pytest.param(lambda d: GroupedResidualLFQ(dim = d, groups = 2, num_quantizers = 2, codebook_size = 16), False, id = 'grlfq'),
    pytest.param(lambda d: SimVQ(dim = d, codebook_size = 16), False, id = 'simvq'),
    pytest.param(lambda d: ResidualSimVQ(dim = d, num_quantizers = 2, codebook_size = 16, quantize_dropout = True), False, id = 'rsimvq'),
    pytest.param(lambda d: LatentQuantize(levels = [5, 4], dim = d), False, id = 'latentq'),
    pytest.param(lambda d: BinaryMapper(bits = 4, deterministic_on_eval = True), True, id = 'binary'),
]

@pytest.mark.parametrize('make_q, needs_dim', GENERIC_QUANTIZERS)
def test_2d_vector_autoencoder(make_q, needs_dim):
    torch.manual_seed(1)
    dim = 16
    enc, dec = mlp_enc_dec(in_dim = 10, dim = dim)
    ae = AutoEncoder(enc, make_q(dim), dec, dim = dim if needs_dim else None)

    x = torch.randn(4, 10)
    recon, indices, loss = ae(x)
    assert recon.shape == x.shape
    loss.backward()
    assert torch.allclose(ae.detokenize(ae.tokenize(x)), ae.reconstruct(x), atol = 1e-4)

@pytest.mark.parametrize('make_q, needs_dim', GENERIC_QUANTIZERS)
def test_3d_sequence_channel_last_autoencoder(make_q, needs_dim):
    torch.manual_seed(2)
    dim = 16
    enc, dec = mlp_enc_dec(in_dim = 10, dim = dim)
    ae = AutoEncoder(enc, make_q(dim), dec, dim = dim if needs_dim else None, channel_first = False)

    x = torch.randn(2, 12, 10)
    recon, indices, loss = ae(x)
    assert recon.shape == x.shape
    loss.backward()
    assert torch.allclose(ae.detokenize(ae.tokenize(x)), ae.reconstruct(x), atol = 1e-4)

@pytest.mark.parametrize('make_q, needs_dim', GENERIC_QUANTIZERS)
def test_3d_sequence_channel_first_conv1d_autoencoder(make_q, needs_dim):
    torch.manual_seed(3)
    dim = 16
    enc, dec = conv1d_enc_dec(in_ch = 2, dim = dim)
    ae = AutoEncoder(enc, make_q(dim), dec, dim = dim if needs_dim else None, channel_first = True)

    x = torch.randn(2, 2, 12)
    recon, indices, loss = ae(x)
    assert recon.shape == x.shape
    loss.backward()
    assert torch.allclose(ae.detokenize(ae.tokenize(x)), ae.reconstruct(x), atol = 1e-4)

def test_4d_channel_last_and_5d_video_autoencoder():
    torch.manual_seed(4)
    dim = 16

    for q in [
        VectorQuantize(dim = dim, codebook_size = 16),
        ResidualVQ(dim = dim, num_quantizers = 2, codebook_size = 16),
        FSQ(levels = [5, 4], dim = dim),
        LFQ(dim = dim, codebook_size = 16),
        HierarchicalVQ(dim = dim, codebook_size = 16, scales = (1, 2, 4), accept_image_fmap = True, channel_first = False, kmeans_init = False),
    ]:
        enc, dec = mlp_enc_dec(in_dim = 8, dim = dim)
        ae = AutoEncoder(enc, q, dec, channel_first = False)
        x = torch.randn(2, 4, 4, 8)
        recon, _, loss = ae(x)
        assert recon.shape == x.shape
        loss.backward()
        assert torch.allclose(ae.detokenize(ae.tokenize(x)), ae.reconstruct(x), atol = 1e-4)

    for q in [
        VectorQuantize(dim = dim, codebook_size = 16),
        VectorQuantize(dim = dim, codebook_size = 16, accept_3d_fmap = True),
        ResidualVQ(dim = dim, num_quantizers = 2, codebook_size = 16),
        FSQ(levels = [5, 4], dim = dim),
        LFQ(dim = dim, codebook_size = 16),
        LatentQuantize(levels = [5, 4], dim = dim),
        HierarchicalVQ(dim = dim, codebook_size = 16, scales = ((1, 1, 1), (2, 2, 2)), accept_3d_fmap = True, kmeans_init = False),
    ]:
        enc, dec = conv3d_enc_dec(in_ch = 1, dim = dim)
        ae = AutoEncoder(enc, q, dec)
        x = torch.randn(2, 1, 4, 4, 4)
        recon, _, loss = ae(x)
        assert recon.shape == x.shape
        loss.backward()
        assert torch.allclose(ae.detokenize(ae.tokenize(x)), ae.reconstruct(x), atol = 1e-4)

# 3. Masking, lens, downsampled encoders, denoising target, and text cross-entropy

def test_variable_length_mask_and_lens_for_sequences():
    torch.manual_seed(5)
    dim = 16
    x = torch.randn(2, 10, dim)
    lens = torch.tensor([10, 6])

    for q in [
        VectorQuantize(dim = dim, codebook_size = 32, decay = 1.),
        ResidualVQ(dim = dim, num_quantizers = 2, codebook_size = 32),
        LFQ(dim = dim, codebook_size = 16),
        ResidualLFQ(dim = dim, num_quantizers = 2, codebook_size = 16),
        HierarchicalVQ(dim = dim, codebook_size = 32, scales = (1, 2, 5, 10), channel_first = False, kmeans_init = False),
    ]:
        ae = AutoEncoder(nn.Linear(dim, dim), q, nn.Linear(dim, dim), channel_first = False)
        loss = ae(x, lens = lens, return_loss = True)
        assert torch.isfinite(loss)
        loss.backward()

    # masked VQ padding indices (-1) decode cleanly to zero vectors

    vq = VectorQuantize(dim = dim, codebook_size = 32).eval()
    ae_vq = AutoEncoder(nn.Identity(), vq, nn.Identity(), channel_first = False)
    tokens = ae_vq.tokenize(x, lens = lens)
    assert (tokens[1, 6:] == -1).all()
    assert (ae_vq.detokenize(tokens)[1, 6:] == 0.).all()

def test_text_cross_entropy_and_all_masked_zero_nan():
    torch.manual_seed(6)
    vocab, dim, seq_len = 64, 16, 8
    ae = AutoEncoder(
        encoder = nn.Embedding(vocab, dim),
        quantizer = HierarchicalVQ(
            dim = dim,
            codebook_size = (8, 16, 32),
            scales = (1, 4, 8),
            shared_codebook = False,
            channel_first = False,
            kmeans_init = False,
        ),
        decoder = nn.Linear(dim, vocab),
        channel_first = False,
        recon_loss = 'cross_entropy',
    )

    token_ids = torch.randint(0, vocab, (3, seq_len))
    lens = torch.tensor([8, 6, 4])

    logits, codes, loss = ae(token_ids, lens = lens)
    assert logits.shape == (3, seq_len, vocab) and torch.isfinite(loss)
    loss.backward()
    assert ae.encoder.weight.grad is not None

    # all-masked batch must remain finite (no NaN from cross_entropy)

    all_masked_loss = ae(token_ids, mask = torch.zeros(3, seq_len, dtype = torch.bool), return_loss = True)
    assert torch.isfinite(all_masked_loss) and all_masked_loss.item() == 0.

    # progressive coarse-to-fine decoding

    codes = ae.tokenize(token_ids, lens = lens)
    coarse = ae.detokenize(codes, quantizer_kwargs = dict(cutoff = 0, lens = lens))
    assert coarse.shape == (3, seq_len, vocab)

    stages = ae.detokenize(codes, quantizer_kwargs = dict(return_all = True, lens = lens))
    assert isinstance(stages, tuple) and len(stages) == 3

def test_downsampling_encoder_with_input_mask_and_denoising_target():
    torch.manual_seed(7)
    dim = 16
    enc, dec = conv2d_enc_dec(in_ch = 1, dim = dim)
    ae = AutoEncoder(enc, VectorQuantize(dim = dim, codebook_size = 32), dec, recon_loss = 'mse')

    x_clean = torch.randn(2, 1, 16, 16)
    x_noisy = x_clean + 0.2 * torch.randn_like(x_clean)
    input_mask = torch.ones(2, 16, 16, dtype = torch.bool)
    input_mask[0, 8:, :] = False
    latent_mask = torch.ones(2, 4, 4, dtype = torch.bool)
    latent_mask[0, 2:, :] = False

    _, _, loss1 = ae(x_noisy, target = x_clean, mask = input_mask)
    assert torch.isfinite(loss1)

    _, idx2, loss2 = ae(x_noisy, target = x_clean, mask = input_mask, latent_mask = latent_mask)
    assert torch.isfinite(loss2) and (idx2[0, 2:, :] == -1).all()

# 4. Progressive / coarse decoding for residual quantizers

def test_residual_coarse_prefix_decoding():
    torch.manual_seed(8)
    dim = 16
    enc, dec = conv2d_enc_dec(in_ch = 1, dim = dim)
    rvq = ResidualVQ(dim = dim, num_quantizers = 4, codebook_size = 32, quantize_dropout = True)
    ae = AutoEncoder(enc, rvq, dec)

    x = torch.randn(2, 1, 16, 16)
    tokens = ae.tokenize(x)
    assert tokens.shape == (2, 4, 4, 4)

    assert ae.detokenize(tokens[..., :2]).shape == x.shape
    assert ae.detokenize(tokens).shape == x.shape

    m = ae.codebook_metrics(tokens[..., :2])
    assert m is not None and m.num_codebooks == 2

# 5. Built-in & custom callable / Module recon losses + output activation

def test_losses_custom_module_and_output_activation():
    torch.manual_seed(9)
    dim = 16
    x = torch.randn(2, 16)

    for preset in ('mse', 'l1', 'smooth_l1', 'bce'):
        ae = AutoEncoder(nn.Linear(16, dim), FSQ(levels = [5, 4], dim = dim), nn.Linear(dim, 16), recon_loss = preset)
        target = torch.sigmoid(x) if preset == 'bce' else x
        loss = ae(x, target = target, return_loss = True)
        assert torch.isfinite(loss)
        loss.backward()

    class CompositeLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(16, 8, bias = False)

        def forward(self, pred, target, mask = None):
            return (pred - target).abs().mean() + 0.5 * (self.proj(pred) - self.proj(target)).pow(2).mean()

    ae = AutoEncoder(
        nn.Linear(16, dim),
        ResidualVQ(dim = dim, num_quantizers = 2, codebook_size = 16),
        nn.Linear(dim, 16),
        output_activation = nn.Tanh(),
        recon_loss = CompositeLoss(),
        aux_loss_reduction = 'sum',
    )

    recon, _, loss, breakdown = ae(x, return_loss_breakdown = True)
    assert (recon >= -1.).all() and (recon <= 1.).all()
    assert torch.isfinite(breakdown.recon) and torch.isfinite(breakdown.quantize)
    loss.backward()

# 6. Codebook metrics exactness & OOM-safe 64-bit unmaterialized codebooks

def test_codebook_metrics_exact_math_and_huge_unmaterialized_fsq():
    ae = AutoEncoder(nn.Identity(), VectorQuantize(dim = 8, codebook_size = 8), nn.Identity())

    uniform_idx = rearrange(torch.arange(8).repeat(10), '(b n) -> b n', b = 2)
    m = ae.codebook_metrics(uniform_idx)
    assert m is not None and m.active_codes == (8,)
    assert math.isclose(m.utilization, 1., abs_tol = 1e-6)
    assert math.isclose(m.perplexity, 8., rel_tol = 1e-5)
    assert math.isclose(m.normalized_entropy, 1., rel_tol = 1e-5)
    assert math.isclose(m.effective_bits, 3., rel_tol = 1e-5)

    collapsed_idx = torch.tensor([[3, 3, 3, -1, -1], [3, 3, -1, -1, -1]])
    m_col = ae.codebook_metrics(collapsed_idx)
    assert m_col is not None and m_col.active_codes == (1,) and m_col.num_valid_tokens == 5
    assert math.isclose(m_col.utilization, 1. / 8., abs_tol = 1e-6)
    assert math.isclose(m_col.perplexity, 1., rel_tol = 1e-5)
    assert math.isclose(m_col.effective_bits, 0., abs_tol = 1e-6)

    tracker = CodebookUsageTracker(ae)
    tracker.update(torch.tensor([[0, 1, 2, 3]]))
    tracker.update(torch.tensor([[4, 5, 6, 7]]))
    assert tracker.compute().active_codes == (8,)
    tracker.reset()
    assert tracker.compute().active_codes == (0,)

    # 64-bit unmaterialized FSQ codebook (8**11 = 8,589,934,592 > 2**32)

    huge_fsq = FSQ(levels = [8] * 11, dim = 11, materialize_codebook = False)
    ae_huge = AutoEncoder(nn.Identity(), huge_fsq, nn.Identity())
    _, huge_idx, _ = ae_huge(torch.randn(2, 16, 11))
    m_huge = ae_huge.codebook_metrics(huge_idx)
    assert m_huge is not None and m_huge.codebook_sizes == (8 ** 11,)
    huge_tracker = CodebookUsageTracker(ae_huge)
    huge_tracker.update(huge_idx)
    assert huge_tracker.compute().active_codes == m_huge.active_codes

    # FSQ(return_indices=False)

    ae_no_idx = AutoEncoder(nn.Identity(), FSQ(levels = [5, 4], dim = 2, return_indices = False), nn.Identity())
    _, idx, _ = ae_no_idx(torch.randn(2, 4, 2))
    assert idx is None
    with pytest.raises(RuntimeError, match = 'indices=None'):
        ae_no_idx.encode(torch.randn(2, 4, 2))

# 7. Bypass, k-means init, freezing, param groups, string factory, custom quantizer

def test_bypass_kmeans_freezing_param_groups_and_custom_quantizer():
    torch.manual_seed(10)
    dim = 16
    enc, dec = mlp_enc_dec(in_dim = 12, dim = dim)
    vq = VectorQuantize(dim = dim, codebook_size = 32, kmeans_init = True, kmeans_iters = 5)
    ae = AutoEncoder(enc, vq, dec)

    x = torch.randn(8, 12)
    _, idx, _, breakdown = ae(x, bypass_quantizer = True, return_loss_breakdown = True)
    assert idx is None and breakdown.quantize.item() == 0.
    assert needs_kmeans_init(ae.quantizer)

    used = ae.init_codebook([torch.randn(16, 12) for _ in range(4)], max_samples = 48)
    assert used == 48 and not needs_kmeans_init(ae.quantizer)

    ae_bm = AutoEncoder(nn.Linear(12, 16), BinaryMapper(bits = 4), nn.Linear(16, 12), dim = 16)
    with pytest.raises(AssertionError, match = 'cannot bypass'):
        ae_bm(x, bypass_quantizer = True)

    ae.freeze(encoder = True, quantizer = True)
    assert not any(p.requires_grad for p in ae.encoder.parameters())
    assert ae.quantizer.freeze_codebook is True
    assert any(p.requires_grad for p in ae.decoder.parameters())
    ae.freeze(encoder = False, quantizer = False, decoder = True)
    assert not any(p.requires_grad for p in ae.decoder.parameters())
    ae.freeze(decoder = False)

    for q_rvq in (
        ResidualVQ(dim = dim, num_quantizers = 2, codebook_size = 16, shared_codebook = True),
        GroupedResidualVQ(dim = dim, groups = 2, num_quantizers = 2, codebook_size = 16),
    ):
        ae_rvq = AutoEncoder(nn.Identity(), q_rvq, nn.Identity()).freeze(quantizer = True)
        cb = q_rvq.codebooks.clone()
        ae_rvq(torch.randn(2, 8, dim))
        assert torch.equal(q_rvq.codebooks, cb)

    ae_sim = AutoEncoder(nn.Linear(12, dim), SimVQ(dim = dim, codebook_size = 32), nn.Linear(dim, 12))
    groups = ae_sim.param_groups(lr = 1e-3, codebook_lr = 1e-4, weight_decay = 1e-2)
    assert len(groups) == 2 and groups[0]['lr'] == 1e-3 and groups[1]['lr'] == 1e-4

    with pytest.raises(AssertionError, match = 'RandomProjectionQuantizer'):
        AutoEncoder(nn.Identity(), RandomProjectionQuantizer(dim = 16, codebook_size = 32, codebook_dim = 8), nn.Identity())

    # duck-typed custom quantizer

    class SignQuantizer(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim
            self.codebook_size = 2

        def forward(self, z):
            q = torch.where(z >= 0, 1., -1.)
            return z + (q - z).detach(), (z >= 0).long()

        def indices_to_codes(self, indices):
            return indices.float() * 2. - 1.

    ae_custom = AutoEncoder(nn.Linear(12, 8), SignQuantizer(8), nn.Linear(8, 12))
    assert torch.allclose(ae_custom.detokenize(ae_custom.tokenize(x)), ae_custom.reconstruct(x), atol = 1e-5)

# 8. AutoEncoderTrainer (warmup, k-means, grad accum, EMA, schedules, eval, checkpoints)

def test_trainer_warmup_kmeans_grad_accum_ema_and_checkpoint(tmp_path):
    torch.manual_seed(42)
    dim = 16
    enc, dec = conv2d_enc_dec(in_ch = 1, dim = dim)
    vq = VectorQuantize(dim = dim, codebook_size = 32, kmeans_init = True, kmeans_iters = 5, stochastic_sample_codes = True)
    ae = AutoEncoder(enc, vq, dec, recon_loss = 'l1')

    data = torch.randn(32, 1, 16, 16)
    train_loader = DataLoader(TensorDataset(data, torch.zeros(32, dtype = torch.long)), batch_size = 8, shuffle = True)
    val_loader = DataLoader(TensorDataset(data[:16]), batch_size = 8, shuffle = False)

    logs: list[tuple[int, dict[str, float]]] = []
    evals: list[tuple[int, CodebookMetrics | None]] = []

    trainer = AutoEncoderTrainer(
        ae,
        lr = 1e-2,
        ema_decay = 0.9,
        grad_accum_steps = 2,
        max_grad_norm = 1.,
        quantizer_warmup_steps = 2,
        kmeans_init_batches = 2,
        quantize_loss_weight_fn = lambda step: min(1., max(0., (step - 1) / 4.)),
        quantizer_kwargs_fn = lambda step: dict(sample_codebook_temp = max(0.1, 1. - 0.1 * step)),
        device = 'cpu',
    )

    history = trainer.fit(
        train_loader,
        steps = 8,
        val_loader = val_loader,
        eval_every = 4,
        eval_use_ema = True,
        metrics_every = 2,
        log_every = 2,
        log_fn = lambda step, d: logs.append((step, d)),
        on_eval_end = lambda step, ev: evals.append((step, ev.metrics)),
    )

    assert len(history) == 8
    assert history[0].bypassed_quantizer and history[1].bypassed_quantizer and not history[2].bypassed_quantizer
    assert history[2].metrics is None and history[3].metrics is not None
    assert not needs_kmeans_init(ae.quantizer)
    assert trainer.ema_model is not None
    assert len(evals) == 2 and evals[-1][1] is not None and evals[-1][1].utilization > 0.
    assert len(logs) >= 4

    # checkpoint save & reload (including EMA model)

    ckpt_path = tmp_path / 'ae_ckpt.pt'
    trainer.save(ckpt_path)

    enc2, dec2 = conv2d_enc_dec(in_ch = 1, dim = dim)
    ae2 = AutoEncoder(enc2, VectorQuantize(dim = dim, codebook_size = 32, kmeans_init = True), dec2, recon_loss = 'l1')
    trainer2 = AutoEncoderTrainer(ae2, lr = 1e-2, ema_decay = 0.9, device = 'cpu')
    assert trainer2.load(ckpt_path) == 8
    assert torch.allclose(ae.reconstruct(data[:2]), ae2.reconstruct(data[:2]))
    assert torch.allclose(trainer.ema_model.reconstruct(data[:2]), trainer2.ema_model.reconstruct(data[:2]))

def test_trainer_dict_batches_and_cpu_bf16_amp():
    torch.manual_seed(43)
    dim = 16
    ae = AutoEncoder(
        nn.Linear(12, dim),
        ResidualFSQ(dim = dim, levels = [5, 4], num_quantizers = 2),
        nn.Linear(dim, 12),
        recon_loss = 'mse',
    )

    dict_batches = [
        dict(x = torch.randn(4, 6, 12), mask = torch.ones(4, 6, dtype = torch.bool))
        for _ in range(4)
    ]

    trainer = AutoEncoderTrainer(ae, lr = 3e-3, amp = True, amp_dtype = torch.bfloat16)
    history = trainer.fit(dict_batches, steps = 4)
    assert len(history) == 4 and all(math.isfinite(h.loss) for h in history)

    ev = trainer.evaluate(dict_batches)
    assert ev.num_batches == 4 and ev.metrics is not None and ev.metrics.num_codebooks == 2

def test_inplace_codebook_optimizer_beam_search_and_custom_pre_post_quant():
    torch.manual_seed(44)
    dim = 16

    enc, dec = mlp_enc_dec(in_dim = 12, dim = dim)
    vq_inplace = VectorQuantize(
        dim = dim,
        codebook_size = 16,
        learnable_codebook = True,
        ema_update = False,
        in_place_codebook_optimizer = lambda params: torch.optim.SGD(params, lr = 1e-2),
    )
    ae_inplace = AutoEncoder(enc, vq_inplace, dec)
    assert len(ae_inplace.param_groups(lr = 1e-3, exclude_inplace_codebook = True)) == 1
    assert math.isfinite(AutoEncoderTrainer(ae_inplace, lr = 1e-3).train_step(torch.randn(8, 12)).loss)

    enc2, dec2 = conv2d_enc_dec(in_ch = 1, dim = dim)
    rvq_beam = ResidualVQ(dim = dim, num_quantizers = 3, codebook_size = 16, beam_size = 2, eval_beam_size = 3)
    ae_beam = AutoEncoder(enc2, rvq_beam, dec2)
    x_img = torch.randn(2, 1, 16, 16)
    recon_beam, _, loss_beam = ae_beam(x_img)
    assert recon_beam.shape == x_img.shape
    loss_beam.backward()
    assert torch.allclose(ae_beam.detokenize(ae_beam.tokenize(x_img)), ae_beam.reconstruct(x_img), atol = 1e-4)

    enc1d, dec1d = conv1d_enc_dec(in_ch = 2, dim = dim)
    ae_custom_proj = AutoEncoder(
        encoder = enc1d,
        quantizer = LFQ(dim = 4, codebook_size = 16),
        decoder = dec1d,
        pre_quant = nn.Sequential(nn.GroupNorm(4, dim), nn.Conv1d(dim, 4, 1)),
        post_quant = nn.Conv1d(4, dim, 1),
    )
    x_1d = torch.randn(2, 2, 10)
    recon_1d, _, loss_1d = ae_custom_proj(x_1d)
    assert recon_1d.shape == x_1d.shape
    loss_1d.backward()
    assert torch.allclose(ae_custom_proj.detokenize(ae_custom_proj.tokenize(x_1d)), ae_custom_proj.reconstruct(x_1d), atol = 1e-4)

def test_conditional_kwargs_and_convergence():
    torch.manual_seed(45)
    dim = 16

    class CondEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Linear(8 + 4, dim)

        def forward(self, x, cond):
            return self.net(torch.cat((x, cond), dim = -1))

    class CondDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Linear(dim + 4, 8)

        def forward(self, z, cond):
            return self.net(torch.cat((z, cond), dim = -1))

    ae = AutoEncoder(CondEncoder(), FSQ(levels = [5, 5, 5], dim = dim), CondDecoder())
    x, cond = torch.randn(16, 8), torch.randn(16, 4)

    tokens = ae.tokenize(x, encoder_kwargs = dict(cond = cond))
    detok = ae.detokenize(tokens, decoder_kwargs = dict(cond = cond))
    recon = ae.reconstruct(x, encoder_kwargs = dict(cond = cond), decoder_kwargs = dict(cond = cond))
    assert torch.allclose(detok, recon, atol = 1e-5)

    for name, q in [
        ('vq', VectorQuantize(dim = dim, codebook_size = 32)),
        ('fsq', FSQ(levels = [5, 5, 5], dim = dim)),
        ('lfq', LFQ(dim = dim, codebook_size = 32)),
        ('sim_vq', SimVQ(dim = dim, codebook_size = 32)),
    ]:
        torch.manual_seed(0)
        enc, dec = mlp_enc_dec(in_dim = 8, dim = dim)
        model = AutoEncoder(enc, q, dec, recon_loss = 'mse')
        hist = AutoEncoderTrainer(model, lr = 1e-2).fit([torch.randn(16, 8)], steps = 40)
        assert hist[-1].recon_loss < hist[0].recon_loss * 0.5, f'{name} failed to converge'

@pytest.mark.skipif(not torch.backends.mps.is_available(), reason = 'MPS not available')
def test_mps_device_safety():
    torch.manual_seed(46)
    dim = 16

    for q in [
        VectorQuantize(dim = dim, codebook_size = 32),
        ResidualVQ(dim = dim, num_quantizers = 2, codebook_size = 32),
        FSQ(levels = [5, 4], dim = dim),
        LFQ(dim = dim, codebook_size = 16),
        LatentQuantize(levels = [5, 5, 4], dim = dim),
    ]:
        ae = AutoEncoder(nn.Linear(12, dim), q, nn.Linear(dim, 12)).to('mps')
        x = torch.randn(4, 6, 12, device = 'mps')
        _, idx, loss = ae(x)
        metrics = ae.codebook_metrics(idx)
        assert loss is not None and loss.device.type == 'mps' and metrics is not None
        loss.backward()

        ae.eval()
        loss_eval = ae(x, return_loss = True)
        assert loss_eval.device.type == 'mps'
        assert torch.allclose(ae.detokenize(ae.tokenize(x)), ae.reconstruct(x), atol = 1e-4)

    # zero-parameter EMA-only VQ still resolves MPS device via buffers for init_codebook
    ae_buf = AutoEncoder(nn.Identity(), VectorQuantize(dim = dim, codebook_size = 16, kmeans_init = True), nn.Identity()).to('mps')
    assert ae_buf.device.type == 'mps'
    assert ae_buf.init_codebook(torch.randn(32, dim)) == 32

# 9. SoundStream-style audio codec (multi-scale + complex STFT discriminators, feature matching,
#    gradient penalty, multi-spectral loss, FiLM denoising, GroupedRVQ/RFSQ/RLFQ, flattened decode)
#    and VQGAN-style adaptive GAN weighting

def test_soundstream_end_to_end_with_autoencoder_framework():
    torch.manual_seed(47)

    class FiLM(nn.Module):
        def __init__(self, dim, dim_cond = 2):
            super().__init__()
            self.to_cond = nn.Linear(dim_cond, dim * 2)

        def forward(self, x, cond):
            gamma, beta = self.to_cond(cond).chunk(2, dim = -1)
            return x * gamma + beta

    class MiniSoundStreamEncoder(nn.Module):
        def __init__(self, dim = 16):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, dim, kernel_size = 5, stride = 2, padding = 2),
                nn.ELU(),
                nn.Conv1d(dim, dim, kernel_size = 5, stride = 2, padding = 2),
            )
            self.film = FiLM(dim)

        def forward(self, x, is_denoising = None):
            h = rearrange(self.conv(x), 'b c n -> b n c')
            if is_denoising is not None:
                cond = torch.tensor([float(is_denoising), float(not is_denoising)], dtype = h.dtype, device = h.device)
                h = self.film(h, cond)
            return h

    class MiniSoundStreamDecoder(nn.Module):
        def __init__(self, dim = 16):
            super().__init__()
            self.film = FiLM(dim)
            self.deconv = nn.Sequential(
                nn.ConvTranspose1d(dim, dim, kernel_size = 4, stride = 2, padding = 1),
                nn.ELU(),
                nn.ConvTranspose1d(dim, 1, kernel_size = 4, stride = 2, padding = 1),
            )

        def forward(self, h, is_denoising = None):
            if is_denoising is not None:
                cond = torch.tensor([float(is_denoising), float(not is_denoising)], dtype = h.dtype, device = h.device)
                h = self.film(h, cond)
            return self.deconv(rearrange(h, 'b n c -> b c n'))

    class MiniMultiScaleDiscr(nn.Module):
        def __init__(self, downsample = 1):
            super().__init__()
            self.pool = nn.AvgPool1d(2 * downsample, stride = downsample, padding = downsample) if downsample > 1 else nn.Identity()
            self.l1 = nn.Conv1d(1, 8, kernel_size = 5, stride = 2, padding = 2)
            self.l2 = nn.Conv1d(8, 16, kernel_size = 5, stride = 2, padding = 2)
            self.head = nn.Conv1d(16, 1, kernel_size = 3, padding = 1)

        def forward(self, x, return_intermediates = False):
            h1 = nn.functional.leaky_relu(self.l1(self.pool(x)), 0.1)
            h2 = nn.functional.leaky_relu(self.l2(h1), 0.1)
            logits = self.head(h2)
            return (logits, [h1, h2]) if return_intermediates else logits

    class MiniComplexSTFTDiscr(nn.Module):
        def __init__(self):
            super().__init__()
            c = nn.Conv2d(1, 4, 3, padding = 1, dtype = torch.complex64)
            self.w = nn.Parameter(torch.view_as_real(c.weight))
            self.b = nn.Parameter(torch.view_as_real(c.bias))

        def forward(self, x, return_intermediates = False):
            spec = torch.stft(rearrange(x, 'b 1 n -> b n'), n_fft = 16, hop_length = 4, win_length = 16, window = torch.hann_window(16, device = x.device), return_complex = True)
            h = nn.functional.conv2d(rearrange(spec, 'b f t -> b 1 f t'), torch.view_as_complex(self.w), torch.view_as_complex(self.b), padding = 1)
            logits = h.abs()
            return (logits, [h]) if return_intermediates else logits

    def multi_spectral_loss(recon, orig):
        win = torch.hann_window(16, device = recon.device)
        r_spec = torch.stft(rearrange(recon, 'b 1 n -> b n'), n_fft = 16, hop_length = 4, window = win, return_complex = True).abs()
        o_spec = torch.stft(rearrange(orig, 'b 1 n -> b n'), n_fft = 16, hop_length = 4, window = win, return_complex = True).abs()
        return (o_spec - r_spec).abs().mean() + (torch.log(o_spec.clamp(min = 1e-5)) - torch.log(r_spec.clamp(min = 1e-5))).pow(2).mean()

    wave = torch.randn(2, 1, 64)
    noisy = wave + 0.1 * torch.randn_like(wave)

    # swap GroupedResidualVQ, GroupedResidualFSQ, GroupedResidualLFQ seamlessly on the exact same SoundStream setup

    for q in [
        GroupedResidualVQ(dim = 16, groups = 2, num_quantizers = 4, codebook_size = 32, quantize_dropout = True),
        GroupedResidualFSQ(dim = 16, groups = 2, levels = [5, 4], num_quantizers = 4, quantize_dropout = True),
        GroupedResidualLFQ(dim = 16, groups = 2, num_quantizers = 4, codebook_size = 16, quantize_dropout = True),
    ]:
        ae = AutoEncoder(
            encoder = MiniSoundStreamEncoder(dim = 16),
            quantizer = q,
            decoder = MiniSoundStreamDecoder(dim = 16),
            channel_first = False,
            recon_loss = 'mse',
            aux_loss_reduction = 'sum',
            extra_losses = dict(multi_spectral = multi_spectral_loss),
            extra_loss_weights = dict(multi_spectral = 0.1),
            discriminators = dict(
                stft = MiniComplexSTFTDiscr(),
                scale_1 = MiniMultiScaleDiscr(1),
                scale_05 = MiniMultiScaleDiscr(2),
            ),
            discr_loss = 'hinge',
            adversarial_loss_weight = 1.,
            feature_loss_weight = 10.,
            grad_penalty_weight = 10.,
        )

        # verify non-discriminator vs discriminator parameter separation
        gen_ids = {id(p) for g in ae.param_groups(lr = 2e-4) for p in g['params']}
        discr_ids = {id(p) for g in ae.discr_param_groups(lr = 2e-4) for p in g['params']}
        assert gen_ids and discr_ids and gen_ids.isdisjoint(discr_ids)

        # denoising forward + breakdown
        recon, indices, loss, breakdown = ae(
            noisy,
            target = wave,
            encoder_kwargs = dict(is_denoising = True),
            decoder_kwargs = dict(is_denoising = True),
            return_loss_breakdown = True,
        )
        assert recon.shape == wave.shape and torch.isfinite(loss)
        assert {'multi_spectral', 'adversarial', 'feature'} <= set(breakdown.extra)

        # discriminator loss + gradient penalty
        d_loss, d_bd = ae.discriminator_loss(wave, recon = recon, apply_grad_penalty = True, return_breakdown = True)
        assert torch.isfinite(d_loss) and 'stft' in d_bd and 'stft_gp' in d_bd and 'scale_1_gp' in d_bd

        # exact tokenize -> detokenize round-trip (both unflattened (g, b, n, q) and AudioLM-flattened (b, n, g*q))
        tokens = ae.tokenize(wave)
        assert tokens.shape == (2, 2, 16, 4)
        recon_eval = ae.reconstruct(wave)
        assert torch.allclose(ae.detokenize(tokens), recon_eval, atol = 1e-4)
        flat_tokens = rearrange(tokens, 'g b n q -> b n (g q)')
        assert torch.allclose(ae.detokenize(flat_tokens), recon_eval, atol = 1e-4)

        # full alternating generator + discriminator training via AutoEncoderTrainer (with grad accum, GP, EMA, discr_start_step)
        trainer = AutoEncoderTrainer(
            ae,
            lr = 1e-3,
            discr_lr = 1e-3,
            grad_accum_steps = 2,
            discr_start_step = 1,
            apply_grad_penalty_every = 1,
            ema_decay = 0.99,
            device = 'cpu',
        )
        hist = trainer.fit([wave, wave], steps = 3, val_loader = [wave], eval_every = 3)
        assert hist[0].discr_loss is None
        assert hist[1].discr_loss is not None and math.isfinite(hist[1].discr_loss)
        assert hist[2].extra_losses is not None and 'adversarial' in hist[2].extra_losses and 'feature' in hist[2].extra_losses

def test_vqgan_adaptive_adversarial_weight_and_checkpoints(tmp_path):
    torch.manual_seed(48)
    enc, dec = conv2d_enc_dec(in_ch = 1, dim = 16)
    patch_discr = nn.Sequential(nn.Conv2d(1, 8, 3, stride = 2, padding = 1), nn.LeakyReLU(0.2), nn.Conv2d(8, 1, 3, padding = 1))

    ae = AutoEncoder(
        encoder = enc,
        quantizer = LFQ(dim = 16, codebook_size = 32),
        decoder = dec,
        recon_loss = 'l1',
        discriminators = patch_discr,
        discr_loss = 'bce',
        adversarial_loss_weight = 0.5,
        adaptive_adv_weight = True,
    )

    x = torch.randn(2, 1, 16, 16)
    trainer = AutoEncoderTrainer(ae, lr = 1e-3, discr_lr = 1e-3, discr_start_step = 1, ema_decay = 0.9, device = 'cpu')
    hist = trainer.fit([x], steps = 3)
    assert hist[0].discr_loss is None and hist[1].discr_loss is not None

    ev = trainer.evaluate([x])
    assert math.isfinite(ev.loss)

    ckpt = tmp_path / 'vqgan.pt'
    trainer.save(ckpt)
    assert trainer.load(ckpt) == 3

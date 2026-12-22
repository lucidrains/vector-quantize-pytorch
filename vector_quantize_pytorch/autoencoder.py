from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from typing import Any, NamedTuple

import einx
import torch
import torch.nn.functional as F
from einops import rearrange, reduce, repeat
from torch import Tensor, is_tensor, nn
from torch.nn import Linear, Module, ModuleDict
from torch_einops_utils import (
    Identity,
    lens_to_mask,
    pack_with_inverse,
    pad_right_ndim_to,
    temp_eval,
)
from torch_einops_utils import masked_mean as einops_masked_mean
from torch_einops_utils.device import module_device
from torch_einops_utils.shape import assert_shape, is_shape, shape, size

from vector_quantize_pytorch.binary_mapper import BinaryMapper
from vector_quantize_pytorch.finite_scalar_perturbation import FSP
from vector_quantize_pytorch.finite_scalar_quantization import FSQ
from vector_quantize_pytorch.hierarchical_vq import HierarchicalVQ
from vector_quantize_pytorch.latent_quantization import LatentQuantize
from vector_quantize_pytorch.lookup_free_quantization import LFQ
from vector_quantize_pytorch.random_projection_quantizer import (
    RandomProjectionQuantizer,
)
from vector_quantize_pytorch.residual_fsq import GroupedResidualFSQ, ResidualFSQ
from vector_quantize_pytorch.residual_lfq import GroupedResidualLFQ, ResidualLFQ
from vector_quantize_pytorch.residual_sim_vq import ResidualSimVQ
from vector_quantize_pytorch.residual_vq import GroupedResidualVQ, ResidualVQ
from vector_quantize_pytorch.sim_vq import SimVQ
from vector_quantize_pytorch.vector_quantize_pytorch import VectorQuantize

# constants

RESIDUAL_KLASSES = (
    ResidualVQ, GroupedResidualVQ,
    ResidualFSQ, GroupedResidualFSQ,
    ResidualLFQ, GroupedResidualLFQ,
    ResidualSimVQ,
)

GROUPED_KLASSES = (GroupedResidualVQ, GroupedResidualFSQ, GroupedResidualLFQ)
CHANNEL_ALIGNED_KLASSES = (FSQ, LFQ, FSP, SimVQ, LatentQuantize)

# return types

class AutoEncoderReturn(NamedTuple):
    reconstructed: Tensor
    indices: Tensor | tuple[Tensor, ...] | None
    loss: Tensor | None

class LossBreakdown(NamedTuple):
    recon: Tensor
    quantize: Tensor
    quantizer: dict[str, Tensor]
    extra: dict[str, Tensor]

class CodebookMetrics(NamedTuple):
    utilization: float
    perplexity: float
    normalized_entropy: float
    effective_bits: float
    active_codes: tuple[int, ...]
    codebook_sizes: tuple[int, ...]
    num_valid_tokens: int

    @property
    def num_codebooks(self) -> int:
        return len(self.codebook_sizes)

    def to_dict(self, prefix: str = 'codebook') -> dict[str, float]:
        p = f'{prefix}/' if prefix else ''
        return {
            f'{p}utilization': self.utilization,
            f'{p}perplexity': self.perplexity,
            f'{p}normalized_entropy': self.normalized_entropy,
            f'{p}effective_bits': self.effective_bits,
        }

# helpers

def exists(v):
    return v is not None

def first(it):
    return it[0]

def default(v, d):
    return v if exists(v) else d

def maybe_sequential(fn):
    if not exists(fn):
        return Identity()
    if isinstance(fn, (list, tuple)):
        return nn.Sequential(*fn)
    return fn

def as_module_dict(mods) -> ModuleDict:
    if not exists(mods):
        return ModuleDict()
    if isinstance(mods, Module):
        return ModuleDict(dict(default = mods))
    if isinstance(mods, (list, tuple)):
        return ModuleDict({f'discr_{i}': m for i, m in enumerate(mods)})
    return ModuleDict(mods)

@contextmanager
def temp_requires_grad(module: Module, requires_grad: bool):
    prev = [p.requires_grad for p in module.parameters()]
    module.requires_grad_(requires_grad)
    try:
        yield
    finally:
        for p, req in zip(module.parameters(), prev):
            p.requires_grad = req

def parse_batch(batch: Any) -> dict[str, Any]:
    if is_tensor(batch):
        return dict(x = batch)
    if isinstance(batch, (tuple, list)):
        return dict(x = batch[0])
    assert isinstance(batch, dict) and 'x' in batch, f'unsupported batch {type(batch).__name__}'
    return dict(batch)

def to_channel_last(x: Tensor, is_channel_first: bool) -> Tensor:
    if x.ndim <= 2 or not is_channel_first:
        return x
    return rearrange(x, 'b c ... -> b ... c')

def from_channel_last(x: Tensor, to_channel_first: bool) -> Tensor:
    if x.ndim <= 2 or not to_channel_first:
        return x
    return rearrange(x, 'b ... c -> b c ...')

def align_layout(x: Tensor, src_cf: bool, dst_cf: bool) -> Tensor:
    if x.ndim <= 2 or src_cf == dst_cf:
        return x
    return rearrange(x, 'b c ... -> b ... c') if src_cf else rearrange(x, 'b ... c -> b c ...')

def flatten_mask(mask: Tensor | None, seq_len: int) -> Tensor | None:
    if not exists(mask):
        return None
    if mask.ndim == 1:
        return repeat(mask, 'b -> b n', n = seq_len)
    return rearrange(mask, 'b ... -> b (...)')

def reduce_loss(loss: Tensor | None, reduction: str, ref: Tensor) -> Tensor:
    if not exists(loss):
        return ref.new_zeros(())
    if loss.device != ref.device:
        loss = loss.to(device = ref.device)
    if loss.ndim == 0:
        return loss
    return loss.mean() if reduction == 'mean' else loss.sum()

def to_tensor_dict(obj: Any) -> dict[str, Tensor]:
    if hasattr(obj, '_asdict'):
        return dict(obj._asdict())
    if isinstance(obj, dict):
        return {k: v for k, v in obj.items() if is_tensor(v)}
    return {}

def accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

def unpack_quantizer_out(out: Any, keep_extra: bool = False):
    assert isinstance(out, tuple) and len(out) >= 2, 'quantizer must return (quantized, indices, ...)'
    if len(out) == 2 and isinstance(out[0], tuple) and len(out[0]) >= 3:
        out, extra = out[0], out[1]
    else:
        extra = out[3] if len(out) > 3 else None

    raw_loss = out[2] if len(out) > 2 else None
    return out[0], out[1], raw_loss, (to_tensor_dict(extra) if keep_extra else {})

class ChannelLinear(Module):
    def __init__(self, dim_in: int, dim_out: int, bias: bool = True):
        super().__init__()
        self.linear = Linear(dim_in, dim_out, bias = bias)

    def forward(self, x: Tensor, channel_first: bool = False) -> Tensor:
        x = to_channel_last(x, channel_first)
        x = self.linear(x)
        return from_channel_last(x, channel_first)

# losses & gan primitives

def broadcast_mask(mask: Tensor, target: Tensor, channel_first: bool) -> Tensor:
    mask = mask.to(device = target.device, dtype = torch.bool)
    if shape(target, '...') == mask:
        return mask
    if is_shape(mask, 'b', b = size(target, '[b] ...')):
        return pad_right_ndim_to(mask, target.ndim)

    if target.ndim >= 3:
        is_cf = shape(target, 'b c ... -> b ...') == mask
        is_cl = shape(target, 'b ... c -> b ...') == mask
        if (channel_first and is_cf) or (not is_cl and is_cf):
            return rearrange(mask, 'b ... -> b 1 ...')
        if is_cl:
            return rearrange(mask, 'b ... -> b ... 1')

    raise ValueError(f'cannot broadcast mask {tuple(mask.shape)} to {tuple(target.shape)}')

def masked_mean(elem: Tensor, mask: Tensor | None, channel_first: bool = False) -> Tensor:
    if not exists(mask):
        return elem.mean()
    mask = broadcast_mask(mask, elem, channel_first)
    return einops_masked_mean(elem, mask = mask.to(elem.dtype), eps = 1.)

def cross_entropy_recon_loss(reconstructed: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
    if reconstructed.ndim == target.ndim + 1:
        is_cl = shape(reconstructed, '... c -> ...') == target
        is_cf = shape(reconstructed, 'b c ... -> b ...') == target
        assert is_cl or is_cf, f'incompatible cross_entropy shapes: {tuple(reconstructed.shape)} vs {tuple(target.shape)}'
        logits = rearrange(reconstructed, '... c -> (...) c') if is_cl else rearrange(reconstructed, 'b c ... -> (b ...) c')
        targets = rearrange(target, '... -> (...)').long()
    else:
        logits, targets = reconstructed, target.long()

    if not exists(mask):
        return F.cross_entropy(logits, targets, ignore_index = -100)

    flat_mask = rearrange(mask.to(device = targets.device, dtype = torch.bool), '... -> (...)')
    elem = F.cross_entropy(logits, targets.masked_fill(~flat_mask, 0), reduction = 'none')
    return masked_mean(elem, flat_mask)

BUILTIN_RECON_LOSSES: dict[str, Callable[..., Tensor]] = dict(
    mse = F.mse_loss,
    l2 = F.mse_loss,
    l1 = F.l1_loss,
    mae = F.l1_loss,
    smooth_l1 = F.smooth_l1_loss,
    huber = F.smooth_l1_loss,
    bce = F.binary_cross_entropy_with_logits,
    bce_with_logits = F.binary_cross_entropy_with_logits,
    ce = cross_entropy_recon_loss,
    cross_entropy = cross_entropy_recon_loss,
)

GAN_LOSSES: dict[str, tuple[Callable[[Tensor, Tensor], Tensor], Callable[[Tensor], Tensor]]] = dict(
    hinge = (
        lambda fake, real: (F.relu(1. + fake) + F.relu(1. - real)).mean(),
        lambda fake: -fake.mean(),
    ),
    bce = (
        lambda fake, real: (F.softplus(fake) + F.softplus(-real)).mean(),
        lambda fake: F.softplus(-fake).mean(),
    ),
    lsgan = (
        lambda fake, real: (fake.pow(2) + (real - 1.).pow(2)).mean(),
        lambda fake: (fake - 1.).pow(2).mean(),
    ),
)

def gradient_penalty(x: Tensor, loss: Tensor, weight: float = 10., center: float = 0.) -> Tensor:
    grads = torch.autograd.grad(
        outputs = loss,
        inputs = x,
        grad_outputs = torch.ones_like(loss),
        create_graph = True,
        retain_graph = True,
        only_inputs = True,
        allow_unused = True,
    )[0]

    if not exists(grads):
        return loss.new_zeros(())

    grads = rearrange(grads, 'b ... -> b (...)')
    return weight * ((torch.linalg.vector_norm(grads, dim = 1) - center) ** 2).mean()

def adaptive_weight(recon_loss: Tensor, aux_loss: Tensor, last_layer: nn.Parameter, max_weight: float = 1e4, eps: float = 1e-6) -> Tensor:
    recon_g = torch.autograd.grad(recon_loss, last_layer, retain_graph = True, allow_unused = True)[0]
    aux_g = torch.autograd.grad(aux_loss, last_layer, retain_graph = True, allow_unused = True)[0]
    if not exists(recon_g) or not exists(aux_g):
        return recon_loss.new_ones(())
    return (torch.norm(recon_g) / (torch.norm(aux_g) + eps)).clamp(0., max_weight).detach()

# quantizer introspection & dispatch

def _inner_layers(q: Module) -> list[Module]:
    if isinstance(q, VectorQuantize):
        return [q]
    if isinstance(q, HierarchicalVQ):
        return [q.vq] if exists(q.vq) else list(q.vqs)
    if isinstance(q, GROUPED_KLASSES):
        return [layer for rvq in q.rvqs for layer in rvq.layers]
    if isinstance(q, RESIDUAL_KLASSES):
        return list(q.layers)
    return []

def quantizer_dims(q: Module) -> tuple[int | None, int | None]:
    if isinstance(q, BinaryMapper):
        return q.bits, q.num_codes

    if isinstance(q, (SimVQ, ResidualSimVQ)):
        sim = first(q.layers) if isinstance(q, ResidualSimVQ) else q
        with torch.no_grad():
            d = size(sim.code_transform(sim.frozen_codebook[:1]), '... [d]')
        return d, d

    if isinstance(q, (ResidualVQ, ResidualFSQ, ResidualLFQ)):
        if q.has_projections:
            d = q.project_in.in_features
        elif isinstance(q, ResidualFSQ):
            d = len(q.levels)
        else:
            d = first(q.layers).dim
        return d, d

    dim = getattr(q, 'dim', None)
    d = dim if isinstance(dim, int) else None
    return d, d

def quantizer_codebook_info(q: Module) -> tuple[tuple[int, ...], bool]:
    if isinstance(q, VectorQuantize):
        return (int(q.codebook_size),) * q.heads, (q.heads > 1 and not q.separate_codebook_per_head)

    if isinstance(q, RESIDUAL_KLASSES):
        sizes = tuple(int(layer.codebook_size) for layer in _inner_layers(q))
        is_shared = not isinstance(q, GROUPED_KLASSES) and bool(getattr(q, 'shared_codebook', False))
        return sizes, is_shared

    if isinstance(q, HierarchicalVQ):
        return tuple(int(s) for s in q.codebook_sizes), exists(q.vq)

    if isinstance(q, BinaryMapper):
        return (int(q.num_codes),), False

    if isinstance(q, CHANNEL_ALIGNED_KLASSES):
        return (int(q.codebook_size),) * int(getattr(q, 'num_codebooks', 1)), False

    size = getattr(q, 'codebook_size', None)
    if isinstance(size, int):
        return (size,), False
    if isinstance(size, (tuple, list)):
        return tuple(int(s) for s in size), False
    return (), False

def quantizer_cf(q: Module, ndim: int) -> bool:
    if isinstance(q, VectorQuantize):
        return True if (q.accept_image_fmap or q.accept_3d_fmap) else not q.channel_last
    if isinstance(q, LatentQuantize):
        return True
    if isinstance(q, ResidualFSQ):
        return q.is_channel_first
    if isinstance(q, FSQ):
        return ndim >= 4 or q.channel_first
    if isinstance(q, LFQ):
        return default(q.channel_first, ndim >= 4)
    if isinstance(q, (HierarchicalVQ, FSP, SimVQ, ResidualSimVQ)):
        return q.channel_first
    return False

def quantizer_supports_mask(q: Module) -> bool:
    if isinstance(q, VectorQuantize):
        return not (q.accept_image_fmap or q.accept_3d_fmap)
    if isinstance(q, (ResidualVQ, GroupedResidualVQ, ResidualLFQ, GroupedResidualLFQ)):
        return not getattr(q, 'accept_image_fmap', False)
    return isinstance(q, (LFQ, HierarchicalVQ))

def _unflatten_grouped(q: Module, indices: Tensor) -> Tensor:
    g = len(q.rvqs)
    total_q = sum(r.num_quantizers for r in q.rvqs)
    if (g > 1 and size(indices, '... [q]') == total_q) or (g == 1 and size(indices, '[g] ...') != 1):
        return rearrange(indices, 'b ... (g q) -> g b ... q', g = g)
    return indices

def infer_spatial_ndim(q: Module, indices: Tensor | tuple[Tensor, ...]) -> int:
    if isinstance(q, HierarchicalVQ):
        return q.spatial_dims
    if isinstance(indices, (tuple, list)):
        return indices[0].ndim - 1
    if isinstance(q, GROUPED_KLASSES):
        indices = _unflatten_grouped(q, indices)

    lead = int(isinstance(q, GROUPED_KLASSES))
    if isinstance(q, RESIDUAL_KLASSES):
        trail = 1
    elif isinstance(q, VectorQuantize):
        trail = int(q.heads > 1)
    else:
        trail = int(bool(getattr(q, 'keep_num_codebooks_dim', False)))

    return max(0, indices.ndim - 1 - lead - trail)

def _effective_vq_codebook(vq: VectorQuantize) -> Tensor:
    cb = vq._codebook
    embed = cb.vq_bridge(cb.embed) if exists(cb.vq_bridge) else cb.embed

    if cb.affine_param and exists(cb.batch_mean):
        cb_std = cb.codebook_variance.clamp(min = 1e-5).sqrt()
        batch_std = cb.batch_variance.clamp(min = 1e-5).sqrt()
        embed = (embed - cb.codebook_mean) * (batch_std / cb_std) + cb.batch_mean

    return embed if vq.separate_codebook_per_head else rearrange(embed, '1 ... -> ...')

def quantize_forward(
    q: Module,
    z: Tensor,
    *,
    channel_first: bool,
    mask: Tensor | None = None,
    lens: Tensor | None = None,
    aux_loss_reduction: str = 'mean',
    return_loss_breakdown: bool = False,
    **kwargs
):
    call_kwargs = dict(kwargs)

    # 1. VectorQuantize

    if isinstance(q, VectorQuantize):
        if return_loss_breakdown:
            call_kwargs['return_loss_breakdown'] = True

        if q.accept_image_fmap or q.accept_3d_fmap:
            assert_shape(z, 'b c h w' if q.accept_image_fmap else 'b c t h w')
            assert not (exists(mask) or exists(lens)), 'mask/lens require accept_image_fmap=False'

            z_in = align_layout(z, channel_first, True)
            out = q(z_in, **call_kwargs)
            quantized, indices, raw_loss, lb = unpack_quantizer_out(out, return_loss_breakdown)
            quantized = align_layout(quantized, True, channel_first)
        else:
            q_cf = not q.channel_last
            z_seq, inverse = pack_with_inverse(to_channel_last(z, channel_first), 'b * d')
            out = q(
                from_channel_last(z_seq, q_cf),
                mask = flatten_mask(mask, size(z_seq, 'b [n] d')),
                lens = lens,
                **call_kwargs
            )
            quantized, indices, raw_loss, lb = unpack_quantizer_out(out, return_loss_breakdown)
            quantized = to_channel_last(quantized, q_cf)
            quantized = from_channel_last(inverse(quantized), channel_first)
            indices = inverse(indices, 'b * h' if q.heads > 1 else 'b *')

        return quantized, indices, reduce_loss(raw_loss, aux_loss_reduction, z), lb

    # 2. Residual & GroupedResidual quantizers

    if isinstance(q, RESIDUAL_KLASSES):
        assert not getattr(q, 'accept_image_fmap', False), (
            f'leave accept_image_fmap=False on {type(q).__name__}; AutoEncoder handles 2D/3D/4D/5D layouts'
        )
        is_grouped = isinstance(q, GROUPED_KLASSES)
        native_cf = (isinstance(q, ResidualFSQ) and q.is_channel_first) or (isinstance(q, ResidualSimVQ) and q.channel_first)

        z_seq, inverse = pack_with_inverse(to_channel_last(z, channel_first), 'b * d')
        seq_len = size(z_seq, 'b [n] d')

        if exists(lens) and not exists(mask):
            mask = lens_to_mask(lens, seq_len)
        if quantizer_supports_mask(q) and exists(mask):
            call_kwargs['mask'] = flatten_mask(mask, seq_len)

        z_in = rearrange(z_seq, 'b n d -> b d n') if native_cf else z_seq
        out_seq, idx_seq, raw_loss, _ = unpack_quantizer_out(q(z_in, **call_kwargs))

        if native_cf:
            out_seq = rearrange(out_seq, 'b d n -> b n d')
        if isinstance(q, ResidualFSQ) and q.is_channel_first:
            idx_seq = rearrange(idx_seq, 'b q n -> b n q')

        quantized = from_channel_last(inverse(out_seq), channel_first)
        indices = inverse(idx_seq, 'g b * q' if is_grouped else 'b * q')
        lb = {'per_group_quantizer' if is_grouped else 'per_quantizer': raw_loss} if (return_loss_breakdown and exists(raw_loss)) else {}
        return quantized, indices, reduce_loss(raw_loss, aux_loss_reduction, z), lb

    # 3. Single-stage channel-aligned quantizers (FSQ, LFQ, FSP, SimVQ, LatentQuantize)

    if isinstance(q, CHANNEL_ALIGNED_KLASSES):
        promote_2d = z.ndim == 2 and isinstance(q, (FSQ, LFQ, LatentQuantize))
        expected_cf = quantizer_cf(q, 3 if promote_2d else z.ndim)

        if promote_2d:
            z_in = rearrange(z, 'b d -> b d 1' if expected_cf else 'b d -> b 1 d')
        else:
            z_in = align_layout(z, channel_first, expected_cf)

        if isinstance(q, LFQ):
            if return_loss_breakdown:
                call_kwargs['return_loss_breakdown'] = True
            seq_len = 1 if promote_2d else shape(z, 'b c ... -> ...' if channel_first else 'b ... c -> ...').total
            if exists(lens) and not exists(mask):
                mask = lens_to_mask(lens, seq_len)
            if exists(mask):
                call_kwargs['mask'] = flatten_mask(mask, seq_len)

        quantized, indices, raw_loss, lb = unpack_quantizer_out(
            q(z_in, **call_kwargs),
            keep_extra = return_loss_breakdown and isinstance(q, LFQ),
        )

        if promote_2d:
            quantized = rearrange(quantized, 'b d 1 -> b d' if expected_cf else 'b 1 d -> b d')
            indices = rearrange(indices, 'b 1 ... -> b ...') if exists(indices) else None
        else:
            quantized = align_layout(quantized, expected_cf, channel_first)

        aux = reduce_loss(raw_loss, aux_loss_reduction, z)
        if return_loss_breakdown and not lb and exists(raw_loss):
            lb = {'vector_norm' if isinstance(q, FSP) else 'commitment': aux}
        return quantized, indices, aux, lb

    # 4. HierarchicalVQ

    if isinstance(q, HierarchicalVQ):
        assert len(shape(z, 'b c ... -> ...')) == q.spatial_dims, (
            f'HierarchicalVQ expects {q.spatial_dims + 2}D latents, got {tuple(z.shape)}'
        )
        z_in = align_layout(z, channel_first, q.channel_first)
        quantized, indices, raw_loss, _ = unpack_quantizer_out(q(z_in, mask = mask, lens = lens, **call_kwargs))
        quantized = align_layout(quantized, q.channel_first, channel_first)
        aux = reduce_loss(raw_loss, aux_loss_reduction, z)
        return quantized, indices, aux, (dict(commitment = aux) if return_loss_breakdown else {})

    # 5. BinaryMapper

    if isinstance(q, BinaryMapper):
        one_hot, indices, raw_loss = q(to_channel_last(z, channel_first), return_indices = True, **call_kwargs)
        quantized = from_channel_last(one_hot, channel_first).to(z.dtype)
        aux = reduce_loss(raw_loss, aux_loss_reduction, z)
        return quantized, indices, aux, (dict(kl = raw_loss) if return_loss_breakdown else {})

    # 6. Custom duck-typed quantizer

    quantized, indices, raw_loss, lb = unpack_quantizer_out(q(z, **call_kwargs), return_loss_breakdown)
    return quantized, indices, reduce_loss(raw_loss, aux_loss_reduction, z), lb

def quantize_decode(
    q: Module,
    indices: Tensor | tuple[Tensor, ...],
    *,
    channel_first: bool,
    dtype: torch.dtype | None = None,
    **kwargs
):
    def cast(t: Tensor) -> Tensor:
        return t.to(dtype) if (exists(dtype) and t.dtype != dtype) else t

    if isinstance(q, VectorQuantize):
        assert is_tensor(indices)
        invalid = indices == -1
        safe = indices.masked_fill(invalid, 0).long()
        codebook = _effective_vq_codebook(q)

        if q.heads > 1 and q.separate_codebook_per_head:
            packed, inverse = pack_with_inverse(safe, 'b * h')
            codes = einx.get_at('h [c] d, b n h -> b n (h d)', codebook, packed)
            codes = inverse(codes, 'b * d')
        else:
            codes = einx.get_at('[c] d, ... -> ... d', codebook, safe)
            if q.heads > 1:
                codes = rearrange(codes, '... h d -> ... (h d)')

        if isinstance(q.project_out, Linear) and codes.dtype != q.project_out.weight.dtype:
            codes = codes.to(q.project_out.weight.dtype)

        codes = q.project_out(codes)
        token_invalid = reduce(invalid, '... h -> ... 1', 'all') if q.heads > 1 else rearrange(invalid, '... -> ... 1')
        codes = einx.where('... 1, , ... d -> ... d', token_invalid, 0., codes)
        return cast(from_channel_last(codes, channel_first))

    if isinstance(q, RESIDUAL_KLASSES):
        assert is_tensor(indices)
        if isinstance(q, GROUPED_KLASSES):
            indices = _unflatten_grouped(q, indices)

        pattern = 'g b * q' if isinstance(q, GROUPED_KLASSES) else 'b * q'
        packed, inverse = pack_with_inverse(indices, pattern)
        out_seq = q.get_output_from_indices(packed)

        if isinstance(q, ResidualSimVQ) and q.channel_first:
            out_seq = rearrange(out_seq, 'b d n -> b n d')

        return cast(from_channel_last(inverse(out_seq, 'b * d'), channel_first))

    if isinstance(q, CHANNEL_ALIGNED_KLASSES):
        assert is_tensor(indices)
        spatial_ndim = infer_spatial_ndim(q, indices)

        if spatial_ndim == 0 and isinstance(q, (FSQ, LFQ, LatentQuantize)):
            codes = q.indices_to_codes(rearrange(indices, 'b ... -> b 1 ...'), **kwargs)
            return cast(rearrange(codes, 'b d 1 -> b d' if quantizer_cf(q, 3) else 'b 1 d -> b d'))

        codes = q.indices_to_codes(indices, **kwargs)
        return cast(align_layout(codes, quantizer_cf(q, spatial_ndim + 2), channel_first))

    if isinstance(q, HierarchicalVQ):
        out = q.get_output_from_indices(indices, **kwargs)
        if isinstance(out, tuple):
            return tuple(cast(align_layout(s, q.channel_first, channel_first)) for s in out)
        return cast(align_layout(out, q.channel_first, channel_first))

    if isinstance(q, BinaryMapper):
        assert is_tensor(indices)
        one_hot = F.one_hot(indices.long(), q.num_codes).to(dtype = default(dtype, torch.float32))
        return from_channel_last(one_hot, channel_first)

    for method in ('get_output_from_indices', 'indices_to_codes', 'decode_indices'):
        fn = getattr(q, method, None)
        if callable(fn):
            out = fn(indices, **kwargs)
            return cast(out) if is_tensor(out) else out

    raise NotImplementedError(f'{type(q).__name__} has no index decoding method')

def split_indices(q: Module, indices: Tensor | tuple[Tensor, ...] | None) -> list[tuple[Tensor, int]]:
    sizes, _ = quantizer_codebook_info(q)
    if not exists(indices) or not sizes:
        return []
    if isinstance(indices, (tuple, list)):
        return [(rearrange(lvl, '... -> (...)'), s) for lvl, s in zip(indices, sizes)]
    if isinstance(q, GROUPED_KLASSES):
        indices = rearrange(_unflatten_grouped(q, indices), 'g ... q -> ... (g q)')
    if len(sizes) == 1:
        return [(rearrange(indices, '... -> (...)'), sizes[0])]
    num_streams = min(size(indices, '... [q]'), len(sizes))
    return [(rearrange(indices[..., i], '... -> (...)'), sizes[i]) for i in range(num_streams)]

def codebook_params(q: Module) -> list[nn.Parameter]:
    if isinstance(q, SimVQ):
        return list(q.code_transform.parameters())
    if isinstance(q, LatentQuantize) and isinstance(q.values_per_latent, nn.ParameterList):
        return list(q.values_per_latent.parameters())

    seen: dict[int, nn.Parameter] = {}
    for layer in _inner_layers(q):
        sub = getattr(layer, '_codebook', None) or getattr(layer, 'code_transform', None)
        if exists(sub):
            for p in sub.parameters():
                seen.setdefault(id(p), p)
    return list(seen.values())

def has_inplace_codebook_opt(q: Module) -> bool:
    return any(exists(getattr(m, 'in_place_codebook_optimizer', None)) for m in q.modules())

def needs_kmeans_init(q: Module) -> bool:
    return any(hasattr(layer, '_codebook') and not bool(layer._codebook.initted.item()) for layer in _inner_layers(q))

# codebook usage tracker & metrics

class CodebookUsageTracker:
    def __init__(self, quantizer_or_ae: Module):
        self.quantizer = quantizer_or_ae.quantizer if isinstance(quantizer_or_ae, AutoEncoder) else quantizer_or_ae
        self.reset()

    def reset(self):
        self._sizes, self._is_shared = quantizer_codebook_info(self.quantizer)
        self._counts: list[dict[int, int]] = [{} for _ in self._sizes]
        self._active_streams: int | None = None
        self._num_valid = 0

    @torch.no_grad()
    def update(self, indices: Tensor | tuple[Tensor, ...] | None):
        streams = split_indices(self.quantizer, indices)
        if not streams:
            return

        self._active_streams = len(streams)
        for bucket, (flat, _) in zip(self._counts, streams):
            valid = flat[flat >= 0]
            if valid.numel() == 0:
                continue

            self._num_valid += valid.numel()
            uniq, counts = torch.unique(valid.detach().cpu(), return_counts = True)
            for k, c in zip(uniq.tolist(), counts.tolist()):
                bucket[k] = bucket.get(k, 0) + c

    @torch.no_grad()
    def compute(self) -> CodebookMetrics | None:
        n = default(self._active_streams, len(self._sizes))
        if n == 0:
            return None

        sizes = self._sizes[:n]
        buckets = self._counts[:n]
        actives, perps, norm_ents = [], [], []
        total_bits = 0.

        for bucket, cb_size in zip(buckets, sizes):
            total = sum(bucket.values())
            actives.append(len(bucket))

            if total == 0:
                perps.append(0.)
                norm_ents.append(0.)
                continue

            ent = -sum((v / total) * math.log(v / total) for v in bucket.values())
            perps.append(math.exp(ent))
            norm_ents.append((ent / math.log(cb_size)) if cb_size > 1 else 1.)
            total_bits += ent / math.log(2.)

        util = (len(set().union(*buckets)) / sizes[0]) if self._is_shared else (sum(actives) / sum(sizes))

        return CodebookMetrics(
            utilization = util,
            perplexity = sum(perps) / n,
            normalized_entropy = sum(norm_ents) / n,
            effective_bits = total_bits,
            active_codes = tuple(actives),
            codebook_sizes = tuple(sizes),
            num_valid_tokens = self._num_valid,
        )

@torch.no_grad()
def compute_codebook_metrics(quantizer: Module, indices: Tensor | tuple[Tensor, ...] | None) -> CodebookMetrics | None:
    if not exists(indices):
        return None
    tracker = CodebookUsageTracker(quantizer)
    tracker.update(indices)
    return tracker.compute()

# main class

class AutoEncoder(Module):
    def __init__(
        self,
        encoder: Module | list[Module] | tuple[Module, ...] | None = None,
        quantizer: Module | None = None,
        decoder: Module | list[Module] | tuple[Module, ...] | None = None,
        *,
        dim: int | None = None,
        pre_quant: Module | None = None,
        post_quant: Module | None = None,
        channel_first: bool | None = None,
        output_activation: Module | Callable[[Tensor], Tensor] | None = None,
        recon_loss: str | Callable[..., Tensor] = 'mse',
        recon_loss_weight: float = 1.,
        quantize_loss_weight: float = 1.,
        aux_loss_reduction: str = 'mean',
        extra_losses: dict[str, Callable[..., Tensor]] | None = None,
        extra_loss_weights: dict[str, float] | None = None,
        discriminators: Module | list[Module] | tuple[Module, ...] | dict[str, Module] | None = None,
        discr_loss: str | tuple[Callable[[Tensor, Tensor], Tensor], Callable[[Tensor], Tensor]] = 'hinge',
        adversarial_loss_weight: float = 1.,
        feature_loss_weight: float = 0.,
        adaptive_adv_weight: bool = False,
        grad_penalty_weight: float = 10.,
    ):
        super().__init__()
        assert exists(quantizer), 'quantizer must be passed into AutoEncoder'
        assert not isinstance(quantizer, RandomProjectionQuantizer), 'RandomProjectionQuantizer is index-only and cannot be used as an AutoEncoder bottleneck'
        assert aux_loss_reduction in ('mean', 'sum')

        self.encoder = maybe_sequential(encoder)
        self.quantizer = quantizer
        self.decoder = maybe_sequential(decoder)
        self.output_activation = output_activation

        # layout & optional bottleneck projections

        self.channel_first = channel_first
        self._inferred_cf = channel_first
        self._enc_dim = dim

        q_in, q_out = quantizer_dims(quantizer)
        needs_pre = exists(dim) and exists(q_in) and dim != q_in
        needs_post = exists(dim) and exists(q_out) and dim != q_out
        self.pre_quant = default(pre_quant, ChannelLinear(dim, q_in) if needs_pre else Identity())
        self.post_quant = default(post_quant, ChannelLinear(q_out, dim) if needs_post else Identity())

        # reconstruction & extra losses

        if isinstance(recon_loss, str):
            key = recon_loss.lower().strip()
            assert key in BUILTIN_RECON_LOSSES, f'unknown recon_loss {recon_loss!r}'
            self._builtin_recon_fn = BUILTIN_RECON_LOSSES[key]
            self.recon_loss_fn = None
            self._recon_accepts_mask = True
        else:
            assert callable(recon_loss), 'recon_loss must be a preset string or callable'
            self._builtin_recon_fn = None
            self.recon_loss_fn = recon_loss
            self._recon_accepts_mask = accepts_kwarg(recon_loss, 'mask')

        self.recon_loss_weight = recon_loss_weight
        self.quantize_loss_weight = quantize_loss_weight
        self.aux_loss_reduction = aux_loss_reduction

        self._extra_losses = dict(default(extra_losses, {}))
        self.extra_loss_modules = ModuleDict({k: v for k, v in self._extra_losses.items() if isinstance(v, Module)})
        weights = default(extra_loss_weights, {})
        self._extra_weights = {k: weights.get(k, 1.) for k in self._extra_losses}

        # optional adversarial discriminators (SoundStream / VQGAN)

        self.discriminators = as_module_dict(discriminators)
        self._discr_has_inter = {k: accepts_kwarg(d.forward, 'return_intermediates') for k, d in self.discriminators.items()}

        if isinstance(discr_loss, str):
            assert discr_loss in GAN_LOSSES, f'unknown discr_loss {discr_loss!r}; choose from {sorted(GAN_LOSSES)}'
            self._discr_loss_fn, self._gen_loss_fn = GAN_LOSSES[discr_loss]
        else:
            self._discr_loss_fn, self._gen_loss_fn = discr_loss

        self.adversarial_loss_weight = adversarial_loss_weight
        self.feature_loss_weight = feature_loss_weight
        self.adaptive_adv_weight = adaptive_adv_weight
        self.grad_penalty_weight = grad_penalty_weight

    @property
    def device(self) -> torch.device:
        return default(module_device(self), torch.device('cpu'))

    @property
    def codebook_sizes(self) -> tuple[int, ...]:
        return quantizer_codebook_info(self.quantizer)[0]

    @property
    def has_discriminators(self) -> bool:
        return len(self.discriminators) > 0

    # layout & mask resolution

    def _default_cf(self, ndim: int) -> bool:
        if ndim <= 2:
            return False
        if ndim >= 4:
            is_cl_spatial = getattr(self.quantizer, 'channel_first', None) is False and ndim == getattr(self.quantizer, 'spatial_dims', -1) + 2
            return not is_cl_spatial
        return quantizer_cf(self.quantizer, 3)

    def _resolve_cf(self, z: Tensor, expected_dim: int | None = None) -> bool:
        if exists(self.channel_first):
            return self.channel_first
        if z.ndim <= 2:
            return False

        dim_first = size(z, 'b [c] ...')
        dim_last = size(z, 'b ... [c]')

        if exists(expected_dim) and (dim_first == expected_dim) != (dim_last == expected_dim):
            resolved = dim_first == expected_dim
        else:
            resolved = self._default_cf(z.ndim)

        self._inferred_cf = default(self._inferred_cf, resolved)
        return resolved

    def _resolve_decode_cf(self, indices, override: bool | None = None) -> bool:
        if exists(override):
            return override
        if exists(self.channel_first):
            return self.channel_first

        spatial_ndim = infer_spatial_ndim(self.quantizer, indices)
        if spatial_ndim == 0:
            return False

        return default(self._inferred_cf, self._default_cf(spatial_ndim + 2))

    def _to_bottleneck(self, latents: Tensor) -> tuple[Tensor, bool]:
        if isinstance(self.pre_quant, ChannelLinear):
            cf = self._resolve_cf(latents, self._enc_dim)
            return self.pre_quant(latents, channel_first = cf), cf

        z = self.pre_quant(latents)
        return z, self._resolve_cf(z, quantizer_dims(self.quantizer)[0])

    def _prepare_masks(self, x, z, cf, mask, lens, latent_mask):
        assert not (exists(mask) and exists(lens)), 'pass at most one of mask or lens'
        in_seq_len = size(x, 'b c [n]') if (x.ndim == 3 and cf) else size(x, 'b [n] ...')
        recon_mask = lens_to_mask(lens, in_seq_len) if exists(lens) else mask

        if exists(latent_mask):
            return recon_mask, latent_mask, None
        if not quantizer_supports_mask(self.quantizer):
            return recon_mask, None, None

        z_spatial = () if z.ndim <= 2 else tuple(shape(z, 'b c ... -> ...' if cf else 'b ... c -> ...'))

        if exists(lens):
            same_len = len(z_spatial) == 1 and z_spatial[0] == in_seq_len
            return (recon_mask, None, lens) if same_len else (recon_mask, None, None)

        if exists(mask):
            batch = size(z, '[b] ...')
            matches_batch = is_shape(mask, 'b', b = batch)
            matches_spatial = (shape(z, 'b c ... -> b ...' if cf else 'b ... c -> b ...') == mask) if z.ndim >= 3 else False
            if matches_batch or matches_spatial:
                return recon_mask, mask, None

        return recon_mask, None, None

    # encode / decode / forward

    def encode(
        self,
        x: Tensor,
        *,
        mask: Tensor | None = None,
        lens: Tensor | None = None,
        latent_mask: Tensor | None = None,
        return_quantized: bool = False,
        return_latents: bool = False,
        encoder_kwargs: dict[str, Any] | None = None,
        quantizer_kwargs: dict[str, Any] | None = None,
    ):
        z, cf = self._to_bottleneck(self.encoder(x, **default(encoder_kwargs, {})))
        _, q_mask, q_lens = self._prepare_masks(x, z, cf, mask, lens, latent_mask)

        quantized, indices, _, _ = quantize_forward(
            self.quantizer,
            z,
            channel_first = cf,
            mask = q_mask,
            lens = q_lens,
            aux_loss_reduction = self.aux_loss_reduction,
            **default(quantizer_kwargs, {})
        )

        if not exists(indices):
            raise RuntimeError(f'{type(self.quantizer).__name__} returned indices=None')

        out = ()
        if return_latents:
            out = (*out, z)
        if return_quantized:
            out = (*out, quantized)
        return (*out, indices) if out else indices

    def decode_from_latents(
        self,
        quantized: Tensor,
        *,
        channel_first: bool | None = None,
        decoder_kwargs: dict[str, Any] | None = None,
    ) -> Tensor:
        cf = channel_first if exists(channel_first) else self._resolve_cf(quantized, quantizer_dims(self.quantizer)[1])
        dec_in = self.post_quant(quantized, channel_first = cf) if isinstance(self.post_quant, ChannelLinear) else self.post_quant(quantized)
        out = self.decoder(dec_in, **default(decoder_kwargs, {}))
        return self.output_activation(out) if exists(self.output_activation) else out

    def decode(
        self,
        indices: Tensor | tuple[Tensor, ...],
        *,
        channel_first: bool | None = None,
        dtype: torch.dtype | None = None,
        decoder_kwargs: dict[str, Any] | None = None,
        quantizer_kwargs: dict[str, Any] | None = None,
    ) -> Tensor | tuple[Tensor, ...]:
        cf = self._resolve_decode_cf(indices, override = channel_first)
        quantized = quantize_decode(self.quantizer, indices, channel_first = cf, dtype = dtype, **default(quantizer_kwargs, {}))

        if isinstance(quantized, tuple):
            return tuple(self.decode_from_latents(s, channel_first = cf, decoder_kwargs = decoder_kwargs) for s in quantized)

        return self.decode_from_latents(quantized, channel_first = cf, decoder_kwargs = decoder_kwargs)

    def _compute_recon_loss(self, reconstructed: Tensor, target: Tensor, mask: Tensor | None, cf: bool) -> Tensor:
        if exists(self._builtin_recon_fn):
            if self._builtin_recon_fn is cross_entropy_recon_loss:
                return cross_entropy_recon_loss(reconstructed, target, mask = mask)
            return masked_mean(self._builtin_recon_fn(reconstructed, target, reduction = 'none'), mask, channel_first = cf)

        if exists(mask) and self._recon_accepts_mask:
            return self.recon_loss_fn(reconstructed, target, mask = mask)

        return self.recon_loss_fn(reconstructed, target)

    def _adversarial_losses(self, reconstructed: Tensor, target: Tensor, recon_loss: Tensor, adv_w: float, feat_w: float) -> tuple[Tensor, dict[str, Tensor]]:
        adv_losses = []
        feat_losses = []

        with temp_requires_grad(self.discriminators, False):
            for name, discr in self.discriminators.items():
                want_inter = feat_w > 0. and self._discr_has_inter[name]
                fake_out = discr(reconstructed, return_intermediates = True) if want_inter else discr(reconstructed)
                fake_logits, fake_feats = fake_out if isinstance(fake_out, tuple) else (fake_out, ())
                adv_losses.append(self._gen_loss_fn(fake_logits))

                if want_inter and fake_feats:
                    with torch.no_grad():
                        real_out = discr(target, return_intermediates = True)
                        real_feats = real_out[1] if isinstance(real_out, tuple) else ()
                    feat_losses.extend(F.l1_loss(rf, ff) for rf, ff in zip(real_feats, fake_feats))

        adv_loss = torch.stack(adv_losses).mean()
        extras = dict(adversarial = adv_loss)

        if self.adaptive_adv_weight and torch.is_grad_enabled() and recon_loss.requires_grad and adv_loss.requires_grad:
            dec_params = [p for p in (*self.post_quant.parameters(), *self.decoder.parameters()) if p.requires_grad]
            if dec_params:
                adv_w = adv_w * adaptive_weight(recon_loss, adv_loss, dec_params[-1])

        total = adv_w * adv_loss
        if feat_losses:
            feat_loss = torch.stack(feat_losses).mean()
            extras['feature'] = feat_loss
            total = total + feat_w * feat_loss

        return total, extras

    def forward(
        self,
        x: Tensor,
        *,
        target: Tensor | None = None,
        mask: Tensor | None = None,
        lens: Tensor | None = None,
        latent_mask: Tensor | None = None,
        quantize_loss_weight: float | None = None,
        adversarial_weight: float | None = None,
        feature_loss_weight: float | None = None,
        bypass_quantizer: bool = False,
        compute_loss: bool = True,
        return_loss: bool = False,
        return_loss_breakdown: bool = False,
        encoder_kwargs: dict[str, Any] | None = None,
        quantizer_kwargs: dict[str, Any] | None = None,
        decoder_kwargs: dict[str, Any] | None = None,
    ):
        z, cf = self._to_bottleneck(self.encoder(x, **default(encoder_kwargs, {})))
        recon_mask, q_mask, q_lens = self._prepare_masks(x, z, cf, mask, lens, latent_mask)

        if bypass_quantizer:
            q_in, q_out = quantizer_dims(self.quantizer)
            assert not (exists(q_in) and exists(q_out) and q_in != q_out), f'cannot bypass {type(self.quantizer).__name__} (changes dim {q_in} -> {q_out})'
            quantized, indices, q_loss, q_terms = z, None, z.new_zeros(()), {}
        else:
            quantized, indices, q_loss, q_terms = quantize_forward(
                self.quantizer,
                z,
                channel_first = cf,
                mask = q_mask,
                lens = q_lens,
                aux_loss_reduction = self.aux_loss_reduction,
                return_loss_breakdown = return_loss_breakdown,
                **default(quantizer_kwargs, {})
            )

        reconstructed = self.decode_from_latents(quantized, channel_first = cf, decoder_kwargs = decoder_kwargs)

        total_loss = None
        breakdown = None

        if compute_loss or return_loss:
            loss_target = default(target, x)
            recon_loss = self._compute_recon_loss(reconstructed, loss_target, recon_mask, cf)
            q_w = default(quantize_loss_weight, self.quantize_loss_weight)
            total_loss = self.recon_loss_weight * recon_loss + q_w * q_loss
            extra_losses: dict[str, Tensor] = {}

            for name, fn in self._extra_losses.items():
                val = fn(reconstructed, loss_target).to(device = reconstructed.device)
                extra_losses[name] = val
                total_loss = total_loss + self._extra_weights[name] * val

            adv_w = default(adversarial_weight, self.adversarial_loss_weight)
            feat_w = default(feature_loss_weight, self.feature_loss_weight)

            if self.has_discriminators and (adv_w > 0. or feat_w > 0.):
                gan_loss, gan_extras = self._adversarial_losses(reconstructed, loss_target, recon_loss, adv_w, feat_w)
                extra_losses.update(gan_extras)
                total_loss = total_loss + gan_loss

            breakdown = LossBreakdown(recon = recon_loss, quantize = q_loss, quantizer = q_terms, extra = extra_losses)

        if return_loss:
            return (total_loss, breakdown) if return_loss_breakdown else total_loss

        if return_loss_breakdown:
            return reconstructed, indices, total_loss, breakdown

        return AutoEncoderReturn(reconstructed = reconstructed, indices = indices, loss = total_loss)

    def discriminator_loss(
        self,
        x: Tensor,
        *,
        recon: Tensor | None = None,
        target: Tensor | None = None,
        apply_grad_penalty: bool = False,
        return_breakdown: bool = False,
        encoder_kwargs: dict[str, Any] | None = None,
        quantizer_kwargs: dict[str, Any] | None = None,
        decoder_kwargs: dict[str, Any] | None = None,
    ):
        assert self.has_discriminators, 'no discriminators registered on AutoEncoder'

        if not exists(recon):
            with torch.no_grad():
                recon = self.forward(
                    x,
                    compute_loss = False,
                    encoder_kwargs = encoder_kwargs,
                    quantizer_kwargs = quantizer_kwargs,
                    decoder_kwargs = decoder_kwargs,
                ).reconstructed

        real_in = default(target, x).detach()
        fake_in = recon.detach()
        discr_losses, gp_losses = [], []
        breakdown: dict[str, Tensor] = {}

        for name, discr in self.discriminators.items():
            real = real_in.requires_grad_(apply_grad_penalty)
            fake = fake_in.requires_grad_(apply_grad_penalty)
            r_out = discr(real)
            f_out = discr(fake)
            real_logits = r_out[0] if isinstance(r_out, tuple) else r_out
            fake_logits = f_out[0] if isinstance(f_out, tuple) else f_out

            d_loss = self._discr_loss_fn(fake_logits, real_logits)
            discr_losses.append(d_loss)
            breakdown[name] = d_loss

            if apply_grad_penalty and self.grad_penalty_weight > 0.:
                gp = gradient_penalty(real, d_loss, self.grad_penalty_weight) + gradient_penalty(fake, d_loss, self.grad_penalty_weight)
                gp_losses.append(gp)
                breakdown[f'{name}_gp'] = gp

        total = torch.stack(discr_losses).mean()
        if gp_losses:
            total = total + torch.stack(gp_losses).sum()

        return (total, breakdown) if return_breakdown else total

    # inference & lifecycle helpers

    @torch.no_grad()
    @temp_eval
    def tokenize(self, x: Tensor, **kwargs):
        return self.encode(x, **kwargs)

    @torch.no_grad()
    @temp_eval
    def detokenize(self, indices: Tensor | tuple[Tensor, ...], **kwargs):
        return self.decode(indices, **kwargs)

    @torch.no_grad()
    @temp_eval
    def reconstruct(self, x: Tensor, **kwargs) -> Tensor:
        return self.forward(x, compute_loss = False, **kwargs).reconstructed

    def codebook_metrics(self, indices: Tensor | tuple[Tensor, ...] | None) -> CodebookMetrics | None:
        return compute_codebook_metrics(self.quantizer, indices)

    @torch.no_grad()
    def init_codebook(self, data: Tensor | Iterable[Any], *, max_samples: int | None = None, force: bool = False) -> int:
        if not force and not needs_kmeans_init(self.quantizer):
            return 0

        device = self.device
        latents = []
        collected = 0
        cf = None

        with temp_eval(self.encoder), temp_eval(self.pre_quant):
            for batch in ([data] if is_tensor(data) else data):
                x = parse_batch(batch)['x']
                z, cf = self._to_bottleneck(self.encoder(x.to(device)))
                batch_size = size(z, '[b] ...')
                if exists(max_samples) and collected + batch_size > max_samples:
                    z = z[: max_samples - collected]
                    batch_size = size(z, '[b] ...')
                latents.append(z)
                collected += batch_size
                if exists(max_samples) and collected >= max_samples:
                    break

        if not latents or not exists(cf):
            return 0

        was_training = self.quantizer.training
        saved_inplace = [
            (m, m.in_place_codebook_optimizer)
            for m in self.quantizer.modules()
            if exists(getattr(m, 'in_place_codebook_optimizer', None))
        ]
        for m, _ in saved_inplace:
            m.in_place_codebook_optimizer = None

        try:
            self.quantizer.train(True)
            quantize_forward(self.quantizer, torch.cat(latents, dim = 0), channel_first = cf, aux_loss_reduction = self.aux_loss_reduction)
        finally:
            self.quantizer.train(was_training)
            for m, opt in saved_inplace:
                m.in_place_codebook_optimizer = opt

        return collected

    def freeze(
        self,
        *,
        encoder: bool | None = None,
        quantizer: bool | None = None,
        decoder: bool | None = None,
    ) -> AutoEncoder:
        for flag, mods in (
            (encoder, (self.encoder, self.pre_quant)),
            (decoder, (self.post_quant, self.decoder)),
            (quantizer, (self.quantizer,)),
        ):
            if exists(flag):
                for mod in mods:
                    mod.requires_grad_(not flag)

        if exists(quantizer):
            for layer in _inner_layers(self.quantizer):
                if hasattr(layer, 'freeze_codebook'):
                    layer.freeze_codebook = quantizer

        return self

    def param_groups(
        self,
        lr: float,
        *,
        codebook_lr: float | None = None,
        weight_decay: float = 0.,
        exclude_inplace_codebook: bool = True,
    ) -> list[dict[str, Any]]:
        discr_ids = {id(p) for p in self.discriminators.parameters()}
        cb_all = codebook_params(self.quantizer)
        cb_ids = {id(p) for p in cb_all}

        cb = [p for p in cb_all if p.requires_grad]
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in cb_ids and id(p) not in discr_ids]

        groups = []
        if rest:
            groups.append(dict(params = rest, lr = lr, weight_decay = weight_decay))
        if cb and not (exclude_inplace_codebook and has_inplace_codebook_opt(self.quantizer)):
            groups.append(dict(params = cb, lr = default(codebook_lr, lr), weight_decay = 0.))
        return groups

    def discr_param_groups(self, lr: float, *, weight_decay: float = 0.) -> list[dict[str, Any]]:
        params = [p for p in self.discriminators.parameters() if p.requires_grad]
        return [dict(params = params, lr = lr, weight_decay = weight_decay)] if params else []

    def load_state_dict(self, state_dict: dict[str, Any], strict: bool = True, assign: bool = False):
        # materialize lazy None buffers (e.g. VectorQuantize affine_param) before strict load

        for prefix, module in self.named_modules():
            for name, buf in list(module._buffers.items()):
                key = f'{prefix}.{name}' if prefix else name
                if not exists(buf) and key in state_dict and is_tensor(state_dict[key]):
                    module.register_buffer(name, torch.empty_like(state_dict[key]))

        return super().load_state_dict(state_dict, strict = strict, assign = assign)

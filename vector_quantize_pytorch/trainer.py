from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import torch
from torch.optim import AdamW, Optimizer
from torch_einops_utils import temp_eval, tree_map_tensor_to_device

from vector_quantize_pytorch.autoencoder import (
    AutoEncoder,
    CodebookMetrics,
    CodebookUsageTracker,
    default,
    exists,
    needs_kmeans_init,
    parse_batch,
)
from vector_quantize_pytorch.vector_quantize_pytorch import VectorQuantize

# helpers

def divisible_by(num: int, den: int) -> bool:
    return (num % den) == 0

def cycle(loader: Iterable[Any]) -> Iterator[Any]:
    while True:
        yielded = False
        for batch in loader:
            yielded = True
            yield batch
        assert yielded, 'dataloader yielded zero batches'

def _log_dict(out: TrainStepOutput | EvalOutput, prefix: str) -> dict[str, float]:
    p = f'{prefix}/' if prefix else ''
    d = {
        f'{p}loss': out.loss,
        f'{p}recon_loss': out.recon_loss,
        f'{p}quantize_loss': out.quantize_loss,
    }
    if isinstance(out, TrainStepOutput):
        if exists(out.discr_loss):
            d[f'{p}discr_loss'] = out.discr_loss
        if exists(out.grad_norm):
            d[f'{p}grad_norm'] = out.grad_norm
    for k, v in default(out.extra_losses, {}).items():
        d[f'{p}{k}'] = v
    if exists(out.metrics):
        d.update(out.metrics.to_dict(prefix = f'{p}codebook' if p else 'codebook'))
    return d

# return types

class TrainStepOutput(NamedTuple):
    step: int
    loss: float
    recon_loss: float
    quantize_loss: float
    discr_loss: float | None = None
    bypassed_quantizer: bool = False
    grad_norm: float | None = None
    extra_losses: dict[str, float] | None = None
    metrics: CodebookMetrics | None = None

class EvalOutput(NamedTuple):
    loss: float
    recon_loss: float
    quantize_loss: float
    num_batches: int
    extra_losses: dict[str, float] | None = None
    metrics: CodebookMetrics | None = None

# trainer

class AutoEncoderTrainer:
    def __init__(
        self,
        model: AutoEncoder,
        *,
        optimizer: Optimizer | None = None,
        scheduler: Any | None = None,
        discr_optimizer: Optimizer | None = None,
        lr: float = 3e-4,
        codebook_lr: float | None = None,
        discr_lr: float | None = None,
        weight_decay: float = 0.,
        grad_accum_steps: int = 1,
        max_grad_norm: float | None = 1.,
        quantizer_warmup_steps: int = 0,
        discr_start_step: int = 0,
        apply_grad_penalty_every: int = 0,
        kmeans_init_batches: int = 4,
        quantize_loss_weight_fn: Callable[[int], float] | None = None,
        quantizer_kwargs_fn: Callable[[int], dict[str, Any]] | None = None,
        ema_decay: float | None = None,
        ema_update_every: int = 1,
        amp: bool = False,
        amp_dtype: torch.dtype | None = None,
        batch_fn: Callable[[Any], dict[str, Any]] | None = None,
        device: str | torch.device | None = None,
    ):
        assert grad_accum_steps >= 1
        assert ema_update_every >= 1
        assert quantizer_warmup_steps >= 0
        assert discr_start_step >= 0
        assert kmeans_init_batches >= 0
        assert not exists(ema_decay) or (0. <= ema_decay < 1.)

        self.model = model

        if exists(device):
            self.device = torch.device(device)
            self.model.to(self.device)
        else:
            self.device = model.device

        if exists(optimizer):
            self.optimizer: Optimizer | None = optimizer
        else:
            groups = model.param_groups(lr = lr, codebook_lr = codebook_lr, weight_decay = weight_decay)
            self.optimizer = AdamW(groups) if groups else None

        if exists(discr_optimizer):
            self.discr_optimizer: Optimizer | None = discr_optimizer
        elif model.has_discriminators:
            d_groups = model.discr_param_groups(lr = default(discr_lr, lr), weight_decay = weight_decay)
            self.discr_optimizer = AdamW(d_groups) if d_groups else None
        else:
            self.discr_optimizer = None

        self.scheduler = scheduler
        self.grad_accum_steps = grad_accum_steps
        self.max_grad_norm = max_grad_norm
        self.quantizer_warmup_steps = quantizer_warmup_steps
        self.discr_start_step = discr_start_step
        self.apply_grad_penalty_every = apply_grad_penalty_every
        self.kmeans_init_batches = kmeans_init_batches
        self.quantize_loss_weight_fn = quantize_loss_weight_fn
        self.quantizer_kwargs_fn = quantizer_kwargs_fn
        self.batch_fn = default(batch_fn, parse_batch)

        # optional EMA shadow model

        self.ema_decay = ema_decay
        self.ema_update_every = ema_update_every
        self.ema_model: AutoEncoder | None = None

        if exists(ema_decay):
            self.ema_model = copy.deepcopy(self.model).to(self.device).requires_grad_(False).eval()

        # mixed precision

        self.amp = amp
        if not exists(amp_dtype):
            use_fp16 = self.device.type == 'cuda' and not torch.cuda.is_bf16_supported()
            amp_dtype = torch.float16 if use_fp16 else torch.bfloat16

        self.amp_dtype = amp_dtype
        use_scaler = self.amp and self.device.type == 'cuda' and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler('cuda', enabled = use_scaler)

        self.step = 0
        self._train_usage_tracker = CodebookUsageTracker(self.model)

    def _autocast(self):
        dev = self.device.type if self.device.type in ('cuda', 'cpu', 'mps') else 'cpu'
        return torch.amp.autocast(device_type = dev, dtype = self.amp_dtype, enabled = self.amp)

    def _parse_and_move(self, batch: Any) -> dict[str, Any]:
        return tree_map_tensor_to_device(self.batch_fn(batch), self.device)

    def _step_opt(self, optimizer: Optimizer | None) -> float | None:
        if not exists(optimizer):
            return None

        self.scaler.unscale_(optimizer)

        grad_norm = None
        if exists(self.max_grad_norm):
            params = [p for g in optimizer.param_groups for p in g['params'] if exists(p.grad)]
            if params:
                grad_norm = torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm).item()

        self.scaler.step(optimizer)
        return grad_norm

    @torch.no_grad()
    def update_ema(self):
        if not exists(self.ema_model) or not exists(self.ema_decay):
            return

        for ema_p, p in zip(self.ema_model.parameters(), self.model.parameters()):
            ema_p.data.lerp_(p.data, 1. - self.ema_decay)

        for (_, ema_m), (_, m) in zip(self.ema_model.named_modules(), self.model.named_modules()):
            for k, buf in m._buffers.items():
                if not exists(buf):
                    continue
                if exists(ema_m._buffers.get(k)):
                    ema_m._buffers[k].data.copy_(buf.data)
                else:
                    ema_m.register_buffer(k, buf.detach().clone())

    def _maybe_init_kmeans(self, batch_iter: Iterator[Any]) -> int:
        if self.kmeans_init_batches <= 0 or not needs_kmeans_init(self.model.quantizer):
            return 0

        init_xs = [self.batch_fn(next(batch_iter))['x'] for _ in range(self.kmeans_init_batches)]
        used = self.model.init_codebook(init_xs)

        if used > 0 and exists(self.ema_model):
            self.ema_model.load_state_dict(self.model.state_dict())

        return used

    def train_step(
        self,
        batches: Any,
        *,
        return_metrics: bool = False,
        usage_tracker: CodebookUsageTracker | None = None,
    ) -> TrainStepOutput:
        self.model.train()

        microbatches = [batches] if self.grad_accum_steps == 1 else list(batches)
        assert len(microbatches) == self.grad_accum_steps, f'expected {self.grad_accum_steps} microbatches, got {len(microbatches)}'

        bypass = self.step < self.quantizer_warmup_steps
        use_discr = self.model.has_discriminators and not bypass and self.step >= self.discr_start_step
        q_weight = self.quantize_loss_weight_fn(self.step) if exists(self.quantize_loss_weight_fn) else None
        sched_q_kwargs = dict(self.quantizer_kwargs_fn(self.step)) if exists(self.quantizer_kwargs_fn) else {}

        if exists(self.optimizer):
            self.optimizer.zero_grad(set_to_none = True)

        total_loss = 0.
        total_recon = 0.
        total_quant = 0.
        extra_sums: dict[str, float] = {}
        last_metrics: CodebookMetrics | None = None
        discr_pairs: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] = []
        scale = 1. / self.grad_accum_steps

        # 1. generator / autoencoder step

        for i, raw_batch in enumerate(microbatches):
            is_last = i == (self.grad_accum_steps - 1)
            batch_kwargs = self._parse_and_move(raw_batch)
            x = batch_kwargs.pop('x')

            user_q_kwargs = batch_kwargs.pop('quantizer_kwargs', None)
            q_kwargs = {**sched_q_kwargs, **default(user_q_kwargs, {})}

            sync_vq_ema = (
                self.grad_accum_steps > 1
                and not bypass
                and isinstance(self.model.quantizer, VectorQuantize)
                and 'accum_ema_update' not in q_kwargs
            )
            if sync_vq_ema:
                q_kwargs['accum_ema_update'] = not is_last

            with self._autocast():
                recon, indices, loss, breakdown = self.model(
                    x,
                    quantize_loss_weight = q_weight,
                    adversarial_weight = None if use_discr else 0.,
                    feature_loss_weight = None if use_discr else 0.,
                    bypass_quantizer = bypass,
                    return_loss_breakdown = True,
                    quantizer_kwargs = q_kwargs or None,
                    **batch_kwargs
                )
                scaled_loss = loss * scale

            if exists(self.optimizer) and scaled_loss.requires_grad:
                self.scaler.scale(scaled_loss).backward()

            if use_discr and exists(self.discr_optimizer):
                discr_pairs.append((x, batch_kwargs.get('target'), recon.detach()))

            total_loss += loss.item() * scale
            total_recon += breakdown.recon.item() * scale
            total_quant += breakdown.quantize.item() * scale

            for k, v in breakdown.extra.items():
                extra_sums[k] = extra_sums.get(k, 0.) + v.item() * scale

            if exists(usage_tracker) and exists(indices):
                usage_tracker.update(indices)

            if return_metrics and is_last:
                last_metrics = self.model.codebook_metrics(indices)

        grad_norm = self._step_opt(self.optimizer)
        if exists(self.scheduler):
            self.scheduler.step()

        # 2. optional discriminator step

        discr_loss_val: float | None = None

        if discr_pairs and exists(self.discr_optimizer):
            self.discr_optimizer.zero_grad(set_to_none = True)
            apply_gp = self.apply_grad_penalty_every > 0 and divisible_by(self.step, self.apply_grad_penalty_every)
            discr_loss_val = 0.

            for x_d, target_d, fake_d in discr_pairs:
                with self._autocast():
                    d_loss = self.model.discriminator_loss(
                        x_d,
                        recon = fake_d,
                        target = target_d,
                        apply_grad_penalty = apply_gp,
                    )

                self.scaler.scale(d_loss * scale).backward()
                discr_loss_val += d_loss.item() * scale

            self._step_opt(self.discr_optimizer)

        if exists(self.optimizer) or exists(self.discr_optimizer):
            self.scaler.update()

        self.step += 1

        if exists(self.ema_model) and divisible_by(self.step, self.ema_update_every):
            self.update_ema()

        return TrainStepOutput(
            step = self.step,
            loss = total_loss,
            recon_loss = total_recon,
            quantize_loss = total_quant,
            discr_loss = discr_loss_val,
            bypassed_quantizer = bypass,
            grad_norm = grad_norm,
            extra_losses = extra_sums or None,
            metrics = last_metrics,
        )

    @torch.no_grad()
    def evaluate(
        self,
        val_loader: Iterable[Any],
        *,
        max_batches: int | None = None,
        use_ema: bool = False,
    ) -> EvalOutput:
        eval_model = self.ema_model if (use_ema and exists(self.ema_model)) else self.model
        tracker = CodebookUsageTracker(eval_model)

        total_loss = 0.
        total_recon = 0.
        total_quant = 0.
        extra_sums: dict[str, float] = {}
        num_batches = 0

        with temp_eval(eval_model):
            for idx, raw_batch in enumerate(val_loader):
                if exists(max_batches) and idx >= max_batches:
                    break

                batch_kwargs = self._parse_and_move(raw_batch)
                x = batch_kwargs.pop('x')

                with self._autocast():
                    _, indices, loss, breakdown = eval_model(x, return_loss_breakdown = True, **batch_kwargs)

                total_loss += loss.item()
                total_recon += breakdown.recon.item()
                total_quant += breakdown.quantize.item()

                for k, v in breakdown.extra.items():
                    extra_sums[k] = extra_sums.get(k, 0.) + v.item()

                if exists(indices):
                    tracker.update(indices)

                num_batches += 1

        denom = max(1, num_batches)
        return EvalOutput(
            loss = total_loss / denom,
            recon_loss = total_recon / denom,
            quantize_loss = total_quant / denom,
            num_batches = num_batches,
            extra_losses = {k: v / denom for k, v in extra_sums.items()} or None,
            metrics = tracker.compute(),
        )

    def fit(
        self,
        train_loader: Iterable[Any],
        *,
        steps: int,
        val_loader: Iterable[Any] | None = None,
        eval_every: int | None = None,
        eval_max_batches: int | None = None,
        eval_use_ema: bool = False,
        metrics_every: int | None = None,
        log_every: int = 50,
        log_fn: Callable[[int, dict[str, float]], None] | None = None,
        on_step_end: Callable[[TrainStepOutput], None] | None = None,
        on_eval_end: Callable[[int, EvalOutput], None] | None = None,
    ) -> list[TrainStepOutput]:
        batch_iter = cycle(train_loader)
        tracker = self._train_usage_tracker if exists(log_fn) else None
        history = []

        for _ in range(steps):
            if self.step >= self.quantizer_warmup_steps:
                self._maybe_init_kmeans(batch_iter)

            if self.grad_accum_steps == 1:
                batches = next(batch_iter)
            else:
                batches = [next(batch_iter) for _ in range(self.grad_accum_steps)]

            want_metrics = exists(metrics_every) and metrics_every > 0 and divisible_by(self.step + 1, metrics_every)
            step_out = self.train_step(batches, return_metrics = want_metrics, usage_tracker = tracker)
            history.append(step_out)

            if exists(on_step_end):
                on_step_end(step_out)

            if exists(log_fn) and log_every > 0 and divisible_by(self.step, log_every):
                payload = _log_dict(step_out, prefix = 'train')
                rolling = self._train_usage_tracker.compute()
                if exists(rolling) and rolling.num_valid_tokens > 0:
                    payload.update(rolling.to_dict(prefix = 'train/codebook'))
                    self._train_usage_tracker.reset()
                log_fn(self.step, payload)

            if exists(val_loader) and exists(eval_every) and eval_every > 0 and divisible_by(self.step, eval_every):
                eval_out = self.evaluate(val_loader, max_batches = eval_max_batches, use_ema = eval_use_ema)
                if exists(log_fn):
                    log_fn(self.step, _log_dict(eval_out, prefix = 'val'))
                if exists(on_eval_end):
                    on_eval_end(self.step, eval_out)

        return history

    def save(self, path: str | Path):
        torch.save(dict(
            step = self.step,
            model = self.model.state_dict(),
            ema_model = self.ema_model.state_dict() if exists(self.ema_model) else None,
            optimizer = self.optimizer.state_dict() if exists(self.optimizer) else None,
            scheduler = self.scheduler.state_dict() if exists(self.scheduler) else None,
            discr_optimizer = self.discr_optimizer.state_dict() if exists(self.discr_optimizer) else None,
            scaler = self.scaler.state_dict() if self.scaler.is_enabled() else None,
        ), str(path))

    def load(
        self,
        path: str | Path,
        *,
        map_location: str | torch.device | None = None,
        strict: bool = True,
    ) -> int:
        ckpt = torch.load(str(path), map_location = default(map_location, self.device), weights_only = False)
        self.model.load_state_dict(ckpt['model'], strict = strict)
        self.step = int(ckpt.get('step', 0))

        if exists(self.ema_model) and exists(ckpt.get('ema_model')):
            self.ema_model.load_state_dict(ckpt['ema_model'], strict = strict)

        for attr in ('optimizer', 'scheduler', 'discr_optimizer'):
            obj = getattr(self, attr)
            if exists(obj) and exists(ckpt.get(attr)):
                obj.load_state_dict(ckpt[attr])

        if self.scaler.is_enabled() and exists(ckpt.get('scaler')):
            self.scaler.load_state_dict(ckpt['scaler'])

        return self.step

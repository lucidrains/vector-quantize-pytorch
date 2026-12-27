from copy import deepcopy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing import spawn

from vector_quantize_pytorch import HierarchicalVQ, ResidualVQ, VectorQuantize


def _check_masked_codebook(rank, init_method):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method = init_method, rank = rank, world_size = 2, timeout = timedelta(seconds = 30))

    try:
        data = torch.tensor([[[1., 3.], [5., 7.]]])
        x = data + (100 if rank == 0 else 0)
        mask = torch.full((1, 2), rank == 1)
        empty = torch.zeros_like(mask)

        vq = VectorQuantize(
            dim = 2,
            codebook_size = 2,
            kmeans_init = True,
            kmeans_iters = 2,
            sync_codebook = True,
            affine_param = True,
            sync_affine_param = True,
            dead_code_threshold_ratio = 0.1,
            commitment_weight = 0.
        )

        book = vq._codebook
        vq(x, mask = empty, freeze_codebook = True)
        assert not book.initted and book.batch_mean is None

        # Only rank 1 has samples, but both ranks must get the same centers and moments.
        vq(x, mask = mask, freeze_codebook = True)
        assert book.initted
        order = book.embed[0, :, 0].argsort()
        torch.testing.assert_close(book.embed[0, order], data[0])
        torch.testing.assert_close(book.batch_mean, torch.tensor([[[3., 5.]]]))
        torch.testing.assert_close(book.batch_variance, torch.tensor([[[4., 4.]]]))
        torch.testing.assert_close(book.codebook_mean, book.batch_mean)
        torch.testing.assert_close(book.codebook_variance, book.batch_variance)

        book.cluster_size.copy_(torch.tensor([[0., 4.]]))
        book.embed.fill_(-1.)
        book.expire_codes_(x, seq_mask = mask)
        assert (book.embed[0, 0] == data[0]).all(dim = -1).any()
        torch.testing.assert_close(book.embed[0, 1], torch.full((2,), -1.))

        # Even local affine statistics are buffers that DDP broadcasts. The
        # empty worker must expose the same buffers without biasing its first update.
        local_vq = VectorQuantize(
            dim = 2, codebook_size = 2, sync_codebook = True,
            affine_param = True, sync_affine_param = False, commitment_weight = 0.
        )
        local_book = local_vq._codebook
        local_book.embed.copy_(data)
        local_vq(x, mask = empty, freeze_codebook = True)
        assert local_book.codebook_mean_needs_init
        local_vq.eval()
        local_vq(x, mask = mask, freeze_codebook = True)
        assert local_book.batch_mean is not None and local_book.batch_variance is not None
        batch_stats = {'batch_mean', 'batch_variance'}
        restored = deepcopy(local_vq)
        if rank == 0:
            assert batch_stats.isdisjoint(local_book.state_dict())
        out, _, _ = local_vq(data, freeze_codebook = True)
        torch.testing.assert_close(out, data)
        assert batch_stats.issubset(local_book.state_dict())
        torch.testing.assert_close(local_book.batch_mean, book.batch_mean)
        torch.testing.assert_close(local_book.batch_variance, book.batch_variance)
        restored.load_state_dict(local_vq.state_dict())
        for model in (local_vq, restored):
            model(data + 10., freeze_codebook = True)
            torch.testing.assert_close(model._codebook.batch_mean, book.batch_mean + 0.1)

        # Only the first microbatch contributes samples. The last one still
        # has to apply the accumulated update exactly once.
        accumulated = VectorQuantize(
            dim = 2, codebook_size = 1, sync_codebook = True, commitment_weight = 0., decay = 0.5,
            dead_code_threshold_ratio = 0.1, dead_code_distance_ratio = 1.
        )
        accumulated._codebook.embed.zero_()
        padded = x.masked_fill(~mask.unsqueeze(-1), 1e20)
        accumulated(padded, mask = mask, accum_ema_update = True)
        accumulated(x, mask = empty)
        stats = accumulated._codebook
        torch.testing.assert_close(stats.cluster_size, torch.ones(1, 1))
        torch.testing.assert_close(stats.embed_avg, torch.tensor([[[3., 5.]]]))
        # The two valid vectors contribute (1 + 9 + 25 + 49) * (1 - decay).
        torch.testing.assert_close(stats.codebook_distortion, torch.tensor([[42.]]))
        assert stats.cluster_size.grad is None and stats.embed_avg.grad is None

        # The shared codebook samples from all residual stages at the end.
        # Only the second sequence on rank 1 contains valid tokens.
        shared = ResidualVQ(
            dim = 2, codebook_size = 2, num_quantizers = 2, shared_codebook = True,
            sync_codebook = True, commitment_weight = 0.,
            dead_code_threshold_ratio = 0.1, reset_cluster_size_ratio = 0.01
        )
        shared_book = shared.layers[0]._codebook
        shared_book.embed.zero_()
        shared_book.cluster_size[0, 1] = 100.
        shared_mask = torch.cat((empty, mask))
        samples = torch.ones(2, 2, 2).masked_fill(~shared_mask.unsqueeze(-1), 99.)
        shared(samples, mask = shared_mask)
        torch.testing.assert_close(shared_book.embed[0, 0], torch.ones(2))

        shared(torch.full_like(samples, 99.), mask = torch.zeros_like(shared_mask))
        torch.testing.assert_close(shared_book.embed[0, 0], torch.ones(2))

        # A locally empty level still needs to take part in the forward and backward passes.
        hq = HierarchicalVQ(
            dim = 2, codebook_size = 2, scales = (2,), channel_first = False,
            sync_codebook = True, kmeans_iters = 2, quant_resi = 0., orthogonal_reg_weight = 0.1
        )
        x.requires_grad_()
        out, indices, loss = hq(x, mask = mask)
        torch.testing.assert_close(out, data if rank == 1 else torch.zeros_like(data))
        assert torch.equal(indices[0] != -1, mask)
        (out.sum() + loss).backward()
        assert torch.isfinite(x.grad).all()
        embed_grad = hq.vq._codebook.embed.grad
        assert embed_grad is not None and torch.isfinite(embed_grad).all()
        if rank == 0:
            assert loss.item() == 0. and not x.grad.any() and not embed_grad.any()

        # A globally empty batch must not decay the existing moving averages.
        counts = hq.vq._codebook.cluster_size.clone()
        assert counts.sum() > 0
        hq(x, mask = empty)
        torch.testing.assert_close(hq.vq._codebook.cluster_size, counts)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason = 'requires Gloo')
def test_distributed_codebook_with_masked_rank(tmp_path):
    spawn(_check_masked_codebook, args = ((tmp_path / 'init').as_uri(),), nprocs = 2)

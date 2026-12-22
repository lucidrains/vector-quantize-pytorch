import torch
import pytest
from einops import rearrange
from torch_einops_utils.shape import size

def exists(v):
    return v is not None

@pytest.mark.parametrize('use_cosine_sim', (True, False))
@pytest.mark.parametrize('rotation_trick', (True, False))
@pytest.mark.parametrize('input_requires_grad', (True, False))
def test_vq(
    use_cosine_sim,
    rotation_trick,
    input_requires_grad
):
    from vector_quantize_pytorch import VectorQuantize

    vq = VectorQuantize(
        dim = 256,
        codebook_size = 512,                # codebook size
        decay = 0.8,                        # the exponential moving average decay, lower means the dictionary will change faster
        commitment_weight = 1.,             # the weight on the commitment loss
        use_cosine_sim = use_cosine_sim,
        rotation_trick = rotation_trick
    )

    x = torch.randn(1, 1024, 256)

    if input_requires_grad:
        x.requires_grad_()

    quantized, indices, commit_loss = vq(x)

def test_vq_eval():
    from vector_quantize_pytorch import VectorQuantize

    vq = VectorQuantize(
        dim = 256,
        codebook_size = 512,     # codebook size
        decay = 0.8,             # the exponential moving average decay, lower means the dictionary will change faster
        commitment_weight = 1.   # the weight on the commitment loss
    )

    x = torch.randn(1, 1024, 256)

    vq.eval()
    quantized, indices, commit_loss = vq(x)
    assert torch.allclose(quantized, vq.get_output_from_indices(indices))

def test_vq_mask():
    from vector_quantize_pytorch import VectorQuantize

    vq = VectorQuantize(
        dim = 256,
        codebook_size = 512,     # codebook size
        decay = 1.,             # the exponential moving average decay, lower means the dictionary will change faster
        commitment_weight = 1.   # the weight on the commitment loss
    )

    x = torch.randn(1, 1024, 256)
    lens = torch.full((1,), 512)

    vq.train()

    quantized, indices, commit_loss = vq(x[:, :512])
    mask_quantized, mask_indices, mask_commit_loss = vq(x, lens = lens)

    assert torch.allclose(commit_loss, mask_commit_loss)
    assert torch.allclose(quantized, mask_quantized[:, :512])
    assert torch.allclose(indices, mask_indices[:, :512])

    assert (mask_quantized[:, 512:] == 0.).all()
    assert (mask_indices[:, 512:] == -1).all()

@pytest.mark.parametrize('implicit_neural_codebook, use_cosine_sim', ((True, False), (False, True), (False, False)))
@pytest.mark.parametrize('train', (True, False))
@pytest.mark.parametrize('shared_codebook', (True, False))
@pytest.mark.parametrize('quant_grad_frac', (0., 0.1))
@pytest.mark.parametrize('accept_image_fmap', (False, True))
def test_residual_vq(
    implicit_neural_codebook,
    use_cosine_sim,
    train,
    shared_codebook,
    quant_grad_frac,
    accept_image_fmap
):
    from vector_quantize_pytorch import ResidualVQ

    freeze = train and not implicit_neural_codebook

    residual_vq = ResidualVQ(
        dim = 32,
        codebook_dim = 16 if accept_image_fmap else None,
        num_quantizers = 4 if accept_image_fmap else 8,
        codebook_size = 128,
        implicit_neural_codebook = implicit_neural_codebook,
        use_cosine_sim = use_cosine_sim,
        shared_codebook = shared_codebook,
        quant_grad_frac = quant_grad_frac,
        accept_image_fmap = accept_image_fmap,
        dead_code_threshold_ratio = 0.1 if freeze else 0.,
        freeze_codebook = freeze
    )

    x = torch.randn(2, 32, 3, 5) if accept_image_fmap else torch.randn(1, 256, 32)

    residual_vq.train(train)

    codebooks = residual_vq.codebooks.clone()
    quantized, indices, commit_loss = residual_vq(x)
    quantized_out = residual_vq.get_output_from_indices(indices)

    assert quantized.shape == x.shape
    assert torch.allclose(quantized, quantized_out, atol = 1e-5)

    if freeze:
        assert torch.equal(residual_vq.codebooks, codebooks)

        # verify forward override and per-layer freeze
        residual_vq(x, freeze_codebook = False)
        assert not torch.equal(residual_vq.codebooks, codebooks)

        cb_after = residual_vq.codebooks.clone()
        residual_vq(x, freeze_codebook = True)
        assert torch.equal(residual_vq.codebooks, cb_after)

        if not shared_codebook:
            residual_vq.layers[1].freeze_codebook = False
            residual_vq(x)
            assert torch.equal(residual_vq.codebooks[0], cb_after[0])
            assert not torch.equal(residual_vq.codebooks[1], cb_after[1])

def test_residual_vq2():
    from vector_quantize_pytorch import ResidualVQ

    residual_vq = ResidualVQ(
        dim = 256,
        num_quantizers = 8,
        codebook_size = 1024,
        stochastic_sample_codes = True,
        sample_codebook_temp = 0.1,         # temperature for stochastically sampling codes, 0 would be equivalent to non-stochastic
        shared_codebook = True              # whether to share the codebooks for all quantizers or not
    )

    x = torch.randn(1, 1024, 256)
    quantized, indices, commit_loss = residual_vq(x)

@pytest.mark.parametrize('accept_image_fmap', (False, True))
@pytest.mark.parametrize('freeze_codebook', (False, True))
def test_grouped_residual_vq(accept_image_fmap, freeze_codebook):
    from vector_quantize_pytorch import GroupedResidualVQ

    residual_vq = GroupedResidualVQ(
        dim = 32 if accept_image_fmap else 256,
        codebook_dim = 8 if accept_image_fmap else None,
        num_quantizers = 4 if accept_image_fmap else 8,      # specify number of quantizers
        groups = 2,
        codebook_size = 64 if accept_image_fmap else 1024,    # codebook size
        accept_image_fmap = accept_image_fmap,
        freeze_codebook = freeze_codebook,
    )

    x = torch.randn(2, 32, 3, 5) if accept_image_fmap else torch.randn(1, 1024, 256)

    codebooks = residual_vq.codebooks.clone()
    quantized, indices, commit_loss = residual_vq(x)

    assert quantized.shape == x.shape

    if freeze_codebook:
        assert torch.equal(residual_vq.codebooks, codebooks)
        assert torch.allclose(quantized, residual_vq.get_output_from_indices(indices), atol = 1e-5)

def test_residual_vq3():
    from vector_quantize_pytorch import ResidualVQ

    residual_vq = ResidualVQ(
        dim = 256,
        codebook_size = 256,
        num_quantizers = 4,
        kmeans_init = True,   # set to True
        kmeans_iters = 10     # number of kmeans iterations to calculate the centroids for the codebook on init
    )

    x = torch.randn(1, 1024, 256)
    quantized, indices, commit_loss = residual_vq(x)

def test_vq_lower_codebook():
    from vector_quantize_pytorch import VectorQuantize

    vq = VectorQuantize(
        dim = 256,
        codebook_size = 256,
        codebook_dim = 16      # paper proposes setting this to 32 or as low as 8 to increase codebook usage
    )

    x = torch.randn(1, 1024, 256)
    quantized, indices, commit_loss = vq(x)

def test_vq_cosine_sim():
    from vector_quantize_pytorch import VectorQuantize

    vq = VectorQuantize(
        dim = 256,
        codebook_size = 256,
        use_cosine_sim = True   # set this to True
    )

    x = torch.randn(1, 1024, 256)
    quantized, indices, commit_loss = vq(x)

def test_vq_expire_code():
    from vector_quantize_pytorch import VectorQuantize

    vq = VectorQuantize(
        dim = 256,
        codebook_size = 512,
        dead_code_threshold_ratio = 0.1  # should actively replace any codes that have an exponential moving average cluster size less than 10% of the mean cluster size
    )

    x = torch.randn(1, 1024, 256)
    quantized, indices, commit_loss = vq(x)

def test_vq_multiheaded():
    from vector_quantize_pytorch import VectorQuantize

    vq = VectorQuantize(
        dim = 256,
        codebook_dim = 16,                  # a number of papers have shown smaller codebook dimension to be acceptable
        heads = 8,                          # number of heads to vector quantize, codebook shared across all heads
        separate_codebook_per_head = True,  # whether to have a separate codebook per head. False would mean 1 shared codebook
        codebook_size = 8196,
        accept_image_fmap = True
    )

    img_fmap = torch.randn(1, 256, 32, 32)
    quantized, indices, loss = vq.eval()(img_fmap)
    assert torch.allclose(quantized, vq.get_output_from_indices(indices))

def test_rq():
    from vector_quantize_pytorch import RandomProjectionQuantizer

    quantizer = RandomProjectionQuantizer(
        dim = 512,               # input dimensions
        num_codebooks = 16,      # in USM, they used up to 16 for 5% gain
        codebook_dim = 256,      # codebook dimension
        codebook_size = 1024     # codebook size
    )

    x = torch.randn(1, 1024, 512)
    indices = quantizer(x)

def test_tiger():
    from vector_quantize_pytorch import ResidualVQ

    residual_vq = ResidualVQ(
        dim = 2,
        codebook_size = (5, 128, 256),
    )

    x = torch.randn(2, 2, 2)

    residual_vq.train()

    quantized, indices, commit_loss = residual_vq(x, freeze_codebook = True)

    quantized_out = residual_vq.get_output_from_indices(indices)  # pass your indices into here, but the indices must come during .eval(), as during training some of the indices are dropped out (-1)

    assert torch.allclose(quantized, quantized_out, atol = 1e-5)

def test_directional_reparam():
    from vector_quantize_pytorch import VectorQuantize, ResidualVQ

    vq = VectorQuantize(
        dim = 256,
        codebook_size = 512,                # codebook size
        directional_reparam = True,
        dead_code_threshold_ratio = 0.1
    )

    x = torch.randn(1, 1024, 256).requires_grad_()

    quantized, indices, _ = vq(x)

    rq = ResidualVQ(
        dim = 256,
        num_quantizers = 8,
        codebook_size = 128,
        directional_reparam = True,
        dead_code_threshold_ratio = 0.1
    )

    quantized, indices, _ = rq(x)

@pytest.mark.parametrize('materialize_codebook', (True, False))
@pytest.mark.parametrize('preserve_symmetry', (True, False))
@pytest.mark.parametrize('bound_hard_clamp', (True, False))
def test_fsq(
    materialize_codebook,
    preserve_symmetry,
    bound_hard_clamp
):
    from vector_quantize_pytorch import FSQ

    levels = [8,5,5,5] # see 4.1 and A.4.1 in the paper
    quantizer = FSQ(levels, preserve_symmetry = preserve_symmetry, bound_hard_clamp = bound_hard_clamp, materialize_codebook = materialize_codebook)

    x = torch.randn(1, 1024, 4) # 4 since there are 4 levels
    xhat, indices = quantizer(x)

    assert torch.all(xhat == quantizer.indices_to_codes(indices))

def test_fsq_without_indices():
    from vector_quantize_pytorch import FSQ

    levels = [8,5,5,5] # see 4.1 and A.4.1 in the paper
    quantizer = FSQ(levels, return_indices = False)

    x = torch.randn(1, 1024, 4) # 4 since there are 4 levels
    xhat, indices = quantizer(x)

    assert not exists(indices)

def test_rfsq():
    from vector_quantize_pytorch import ResidualFSQ

    residual_fsq = ResidualFSQ(
        dim = 256,
        levels = [8, 5, 5, 3],
        num_quantizers = 8
    )

    x = torch.randn(1, 1024, 256)

    residual_fsq.eval()

    quantized, indices = residual_fsq(x)

    quantized_out = residual_fsq.get_output_from_indices(indices)

    assert torch.all(quantized == quantized_out)

@pytest.mark.parametrize('spherical', (True, False))
@pytest.mark.parametrize('codebook_scale', (1., 0.5))
def test_lfq(
    spherical,
    codebook_scale
):
    from vector_quantize_pytorch import LFQ

    # you can specify either dim or codebook_size
    # if both specified, will be validated against each other

    quantizer = LFQ(
        codebook_size = 65536,      # codebook size, must be a power of 2
        dim = 16,                   # this is the input feature dimension, defaults to log2(codebook_size) if not defined
        entropy_loss_weight = 0.1,  # how much weight to place on entropy loss
        diversity_gamma = 1.,       # within entropy loss, how much weight to give to diversity of codes, taken from https://arxiv.org/abs/1911.05894
        spherical = spherical,
        codebook_scale = codebook_scale
    )

    image_feats = torch.randn(1, 16, 32, 32)

    quantized, indices, entropy_aux_loss = quantizer(image_feats, inv_temperature=100.)  # you may want to experiment with temperature

    assert (quantized == quantizer.indices_to_codes(indices)).all()


def test_lfq_video():
    from vector_quantize_pytorch import LFQ

    quantizer = LFQ(
        codebook_size = 65536,
        dim = 16,
        entropy_loss_weight = 0.1,
        diversity_gamma = 1.
    )

    seq = torch.randn(1, 32, 16)
    quantized, *_ = quantizer(seq)

    assert seq.shape == quantized.shape

    video_feats = torch.randn(1, 16, 10, 32, 32)
    quantized, *_ = quantizer(video_feats)

    assert video_feats.shape == quantized.shape


def test_lfq2():
    from vector_quantize_pytorch import LFQ

    quantizer = LFQ(
        codebook_size = 4096,
        dim = 16,
        num_codebooks = 4  # 4 codebooks, total codebook dimension is log2(4096) * 4
    )

    image_feats = torch.randn(1, 16, 32, 32)

    quantized, indices, entropy_aux_loss = quantizer(image_feats)

    assert image_feats.shape == quantized.shape
    assert (quantized == quantizer.indices_to_codes(indices)).all()

def test_rflq():
    from vector_quantize_pytorch import ResidualLFQ

    residual_lfq = ResidualLFQ(
        dim = 256,
        codebook_size = 256,
        num_quantizers = 8
    )

    x = torch.randn(1, 1024, 256)

    residual_lfq.eval()

    quantized, indices, commit_loss = residual_lfq(x)

    quantized_out = residual_lfq.get_output_from_indices(indices)

    assert torch.all(quantized == quantized_out)

def test_latent_q():
    from vector_quantize_pytorch import LatentQuantize

    # you can specify either dim or codebook_size
    # if both specified, will be validated against each other

    quantizer = LatentQuantize(
        levels = [5, 5, 8],      # number of levels per codebook dimension
        dim = 16,                   # input dim
        commitment_loss_weight=0.1,
        quantization_loss_weight=0.1,
    )

    image_feats = torch.randn(1, 16, 32, 32)

    quantized, indices, loss = quantizer(image_feats)

    assert image_feats.shape == quantized.shape
    assert (quantized == quantizer.indices_to_codes(indices)).all()

def test_sim_vq():
    from vector_quantize_pytorch import SimVQ

    sim_vq = SimVQ(
        dim = 512,
        codebook_size = 1024,
    )

    x = torch.randn(1, 1024, 512)
    quantized, indices, commit_loss = sim_vq(x)

    assert x.shape == quantized.shape
    assert torch.allclose(quantized, sim_vq.indices_to_codes(indices), atol = 1e-6)

def test_residual_sim_vq():

    from vector_quantize_pytorch import ResidualSimVQ

    residual_sim_vq = ResidualSimVQ(
        dim = 512,
        num_quantizers = 4,
        codebook_size = 1024,
        channel_first = True
    )

    x = torch.randn(1, 512, 32, 32)
    quantized, indices, commit_loss = residual_sim_vq(x)

    assert x.shape == quantized.shape
    assert torch.allclose(quantized, residual_sim_vq.get_output_from_indices(indices), atol = 1e-5)

@pytest.mark.parametrize('use_cosine_sim', (False, True))
@pytest.mark.parametrize('use_callable', (False, True))
def test_vq_custom_ema_update_weighting(
    use_cosine_sim,
    use_callable
):
    from vector_quantize_pytorch import VectorQuantize

    vq = VectorQuantize(
        dim = 256,
        use_cosine_sim = use_cosine_sim,
        codebook_dim = 128,
        codebook_size = 8,
        decay = 0.8,
    )

    x = torch.randn(16, 1024, 256)

    codebook_before = vq.codebook.clone()

    weights = torch.randint(0, 2, (8,)).float()
    update_weights_callable = lambda embed_sum, cluster_size: weights

    quantized, indices, loss = vq(x, ema_update_weight = update_weights_callable if use_callable else weights)

    codebook_after = vq.codebook

    did_update = weights.bool()
    did_not_update = ~did_update

    assert torch.allclose(codebook_before[did_not_update], codebook_after[did_not_update], atol = 1e-6)
    assert (codebook_before[did_update] != codebook_after[did_update]).all()

def test_accum_ema_update():
    from vector_quantize_pytorch import VectorQuantize

    vq = VectorQuantize(
        dim = 256,
        use_cosine_sim = True,
        codebook_dim = 128,
        codebook_size = 8,        # codebook size
        decay = 0.8,              # the exponential moving average decay, lower means the dictionary will change faster
        commitment_weight = 1.,   # the weight on the commitment loss
    )

    x = torch.randn(16, 1024, 256)

    codebook_before = vq.codebook.clone()

    vq.train()

    _ = vq(x, accum_ema_update = True)
    _ = vq(x, accum_ema_update = True)

    assert torch.allclose(codebook_before, vq.codebook, atol = 1e-6)

    _ = vq(x)

    assert not torch.allclose(codebook_before, vq.codebook, atol = 1e-6)

def test_vq_3d():
    from vector_quantize_pytorch import VectorQuantize

    quantizer = VectorQuantize(
        dim = 64,
        codebook_dim = 16,
        codebook_size = 512,                # codebook size
        accept_3d_fmap=True,
    )

    x = torch.randn(1, 64, 16, 16, 16)  # (B, C, D, H, W)
    quantizer.eval()

    quantized, indices, commit_loss = quantizer(x)

    assert x.shape == quantized.shape
    assert indices.shape == (1, 16, 16, 16)
    assert torch.allclose(quantized, quantizer.get_output_from_indices(indices))

def test_fvq():
    from vector_quantize_pytorch import VectorQuantize
    from x_transformers import ContinuousTransformerWrapper, Encoder

    vq_bridge = ContinuousTransformerWrapper(
        num_memory_tokens = 2,
        attn_layers = Encoder(
            dim = 256,
            depth = 1,
            heads = 4,
            pre_norm_has_final_norm = False
        )
    )

    vq = VectorQuantize(
        dim = 256,
        codebook_size = 512,
        vq_bridge = vq_bridge,
        learnable_codebook = True,
        ema_update = False,
        in_place_codebook_optimizer = lambda params: torch.optim.SGD(params, lr = 1e-3)
    )

    x = torch.randn(1, 1024, 256)
    quantized, indices, commit_loss = vq(x)

    assert quantized.shape == x.shape
    assert indices.shape == (1, 1024)

def test_hq():
    from vector_quantize_pytorch import HierarchicalVQ

    hq = HierarchicalVQ(
        dim = 32,
        codebook_size = 128,
        accept_image_fmap = True,
        scales = (1, 2, 4, 7),
        quant_resi = 0.5,
        share_quant_resi = 1
    )

    x = torch.randn(1, 32, 7, 7)
    quantized, indices, commit_loss = hq(x)
    reconstructed = hq.get_output_from_indices(indices)

    assert quantized.shape == x.shape
    assert reconstructed.shape == x.shape
    assert len(indices) == 4
    assert torch.isfinite(commit_loss).all()

@pytest.mark.parametrize('accept_image_fmap', (False, True))
def test_diveq(accept_image_fmap):
    from vector_quantize_pytorch import ResidualVQ

    dim = 32 if accept_image_fmap else 256

    residual_vq = ResidualVQ(
        dim = dim,
        num_quantizers = 4,
        codebook_size = 256,
        diveq = True,
        accept_image_fmap = accept_image_fmap
    )

    x = torch.randn(2, dim, 3, 5) if accept_image_fmap else torch.randn(1, 1024, dim)

    residual_vq.train()
    quantized, indices, commit_loss = residual_vq(x)
    assert quantized.shape == x.shape

    residual_vq.eval()
    quantized_eval, indices_eval, commit_loss_eval = residual_vq(x)
    assert quantized_eval.shape == x.shape

    if accept_image_fmap:
        raw_codes = residual_vq.get_output_from_indices(indices_eval)
        assert torch.allclose((quantized_eval - x).norm(dim = 1), (raw_codes - x).norm(dim = 1), atol = 1e-4)

def test_expire_codes_no_duplicates_when_batch_smaller_than_codebook():
    from vector_quantize_pytorch import VectorQuantize

    vq = VectorQuantize(
        dim = 32,
        codebook_size = 1024,
        dead_code_threshold_ratio = 0.1
    )

    for _ in range(20):
        vq(torch.randn(1, 800, 32))   # 800 vectors per step for 1024 codes

    codebook = rearrange(vq._codebook.embed, '... d -> (...) d')
    assert size(codebook.unique(dim = 0), '[c] d') == size(codebook, '[c] d')

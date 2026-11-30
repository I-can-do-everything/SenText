import pytest

torch = pytest.importorskip("torch")

from training.encoder import (  # noqa: E402
    Embeddings,
    Encoder,
    EncoderConfig,
    Linear,
    MaskedTokenHead,
    count_parameters,
    matmul_linear,
    mean_pool,
)

TINY = EncoderConfig(
    vocab_size=50,
    max_length=16,
    embedding_size=8,
    hidden_size=16,
    layers=2,
    heads=2,
    feed_forward_size=32,
    dropout=0.0,
)


def batch(config: EncoderConfig = TINY):
    torch.manual_seed(0)
    ids = torch.randint(5, config.vocab_size, (3, 10))
    mask = torch.ones(3, 10, dtype=torch.long)
    mask[1, 6:] = 0
    mask[2, 3:] = 0
    return ids, mask


def test_output_shape() -> None:
    ids, mask = batch()
    assert Encoder(TINY)(ids, mask).shape == (3, 10, TINY.hidden_size)


def test_default_model_size() -> None:
    # 2,048,000 token vectors + 16,384 positions + 256 embedding norm
    # + 33,024 projection + 4 blocks of 789,760 + 512 final norm.
    assert count_parameters(Encoder(EncoderConfig())) == 5_257_216


def test_padding_does_not_change_real_tokens() -> None:
    """The vectors of a text must be the same whatever it is batched with."""
    ids, mask = batch()
    model = Encoder(TINY).eval()
    together = model(ids, mask)
    alone = model(ids[2:3, :3], mask[2:3, :3])
    assert torch.allclose(together[2, :3], alone[0], atol=1e-5)


def test_padding_content_is_ignored() -> None:
    ids, mask = batch()
    model = Encoder(TINY).eval()
    changed = ids.clone()
    changed[1, 6:] = 7
    assert torch.allclose(model(ids, mask)[1, :6], model(changed, mask)[1, :6], atol=1e-6)


def test_hand_written_attention_matches_the_fused_one() -> None:
    ids, mask = batch()
    model = Encoder(TINY).eval()
    fused = model(ids, mask)
    model.set_fused_attention(False)
    by_hand = model(ids, mask)
    assert torch.allclose(fused, by_hand, atol=1e-5)


def test_all_padding_row_gives_finite_numbers() -> None:
    ids, mask = batch()
    mask[0] = 0
    model = Encoder(TINY).eval()
    model.set_fused_attention(False)
    hidden = model(ids, mask)
    assert torch.isfinite(hidden).all()
    assert torch.equal(mean_pool(hidden, mask)[0], torch.zeros(TINY.hidden_size))


def test_both_attention_paths_agree_around_an_all_padding_row() -> None:
    """The two paths fill an all padding row differently, and that must never matter.

    What has to hold: both stay finite, the pooled vector of the empty row is
    zero either way, and the real rows next to it are unaffected.
    """
    ids, mask = batch()
    mask[0] = 0
    model = Encoder(TINY).eval()
    fused = model(ids, mask)
    model.set_fused_attention(False)
    by_hand = model(ids, mask)
    assert torch.isfinite(fused).all() and torch.isfinite(by_hand).all()
    assert torch.equal(mean_pool(fused, mask)[0], mean_pool(by_hand, mask)[0])
    assert torch.allclose(fused[1:], by_hand[1:], atol=1e-5)


def test_mean_pool_ignores_padding() -> None:
    hidden = torch.tensor([[[1.0, 1.0], [3.0, 5.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert torch.equal(mean_pool(hidden, mask), torch.tensor([[2.0, 3.0]]))


def test_order_of_tokens_matters() -> None:
    """Without position vectors attention cannot tell "dog bites man" from "man bites dog"."""
    ids, mask = batch()
    model = Encoder(TINY).eval()
    reversed_ids = ids[:1].flip(1)
    forward = mean_pool(model(ids[:1], mask[:1]), mask[:1])
    backward = mean_pool(model(reversed_ids, mask[:1]), mask[:1])
    assert not torch.allclose(forward, backward, atol=1e-4)


def test_masked_token_head_shares_the_embedding_table() -> None:
    embeddings = Embeddings(TINY)
    encoder = Encoder(TINY, embeddings)
    head = MaskedTokenHead(TINY, embeddings)
    ids, mask = batch()
    logits = head(encoder(ids, mask)[mask.bool()])
    assert logits.shape == (int(mask.sum()), TINY.vocab_size)
    names = [name for name, _ in head.named_parameters()]
    shared = count_parameters(embeddings)
    # Counted once inside the encoder; the head adds only its small transform and a bias.
    assert count_parameters(head) - shared == 16 * 8 + 8 + 2 * 8 + TINY.vocab_size
    assert "embeddings.token.weight" in names


def test_gradients_reach_every_parameter() -> None:
    embeddings = Embeddings(TINY)
    encoder = Encoder(TINY, embeddings)
    head = MaskedTokenHead(TINY, embeddings)
    ids, mask = batch()
    head(encoder(ids, mask)[mask.bool()]).sum().backward()
    missing = [n for n, p in encoder.named_parameters() if p.grad is None or not p.grad.any()]
    assert missing == []


def test_the_apple_gpu_form_of_a_linear_layer_computes_the_same_thing() -> None:
    """On an Apple GPU the layer is computed as a matrix product plus the bias.

    That branch cannot run here, so the arithmetic it uses is checked
    against the ordinary layer on the CPU.
    """
    torch.manual_seed(0)
    layer = Linear(8, 4)
    for shape in [(8,), (5, 8), (2, 5, 8), (2, 3, 5, 8)]:
        x = torch.randn(*shape)
        assert torch.allclose(matmul_linear(x, layer.weight, layer.bias), layer(x), atol=1e-6)
    no_bias = Linear(8, 4, bias=False)
    x = torch.randn(3, 8)
    assert torch.allclose(matmul_linear(x, no_bias.weight, None), no_bias(x), atol=1e-6)


def test_the_replacement_layer_keeps_the_usual_parameter_names() -> None:
    assert [name for name, _ in Linear(8, 4).named_parameters()] == ["weight", "bias"]
    assert isinstance(Encoder(TINY).project, Linear)
    assert not any(type(module) is torch.nn.Linear for module in Encoder(TINY).modules()), (
        "a plain nn.Linear would crash on the Apple GPU"
    )

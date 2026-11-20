import pytest
import torch

from eval.kivi_attention import fake_quant_kv
from kivi import KIVICache


@pytest.mark.parametrize("bits,residual,L", [(2, 128, 1000), (4, 128, 129), (2, 0, 70), (4, 128, 50)])
def test_fake_quant_matches_cache(bits, residual, L):
    # Quantizing the fp16 history at every step gives the same values as a persistent KIVI cache,
    # because group boundaries depend only on the length.
    g = torch.Generator().manual_seed(0)
    k = torch.randn(2, 3, L, 64, generator=g).half()
    v = torch.randn(2, 3, L, 64, generator=g).half()
    cache = KIVICache(2, 3, 64, L, bits, residual=residual, device="cpu")
    cache.append(k[:, :, :7], v[:, :, :7])  # history-independence: prefill some, then one at a time
    for t in range(7, L):
        cache.append(k[:, :, t : t + 1], v[:, :, t : t + 1])
    k_ref, v_ref = cache.dequantized()
    k_hat, v_hat = fake_quant_kv(k, v, bits, residual)
    assert torch.equal(k_hat, k_ref) and torch.equal(v_hat, v_ref)


def test_bits16_is_identity():
    k = torch.randn(1, 2, 100, 64).half()
    v = torch.randn(1, 2, 100, 64).half()
    k_hat, v_hat = fake_quant_kv(k, v, 16, 128)
    assert k_hat is k and v_hat is v


def test_tiny_model_bits16_matches_sdpa():
    transformers = pytest.importorskip("transformers")
    from eval.kivi_attention import register

    cfg = transformers.Qwen2Config(vocab_size=128, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    ids = torch.randint(0, 128, (1, 40))
    ref = model(ids).logits
    model.config._attn_implementation = register(bits=16, residual=128)
    out = model(ids).logits
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_tiny_model_kivi_changes_decode_only():
    transformers = pytest.importorskip("transformers")
    from eval.kivi_attention import register

    cfg = transformers.Qwen2Config(vocab_size=128, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    ids = torch.randint(0, 128, (1, 40))
    fp = model(ids).logits
    model.config._attn_implementation = register(bits=2, residual=0)
    # prefill (many query tokens) stays full precision, as in the paper
    torch.testing.assert_close(model(ids).logits, fp, atol=1e-5, rtol=1e-5)
    # a decode step over a 2-bit history differs from fp16
    out = model(ids[:, :39], use_cache=True)
    step = model(ids[:, 39:], past_key_values=out.past_key_values, use_cache=True).logits[:, -1]
    assert not torch.allclose(step, fp[:, -1], atol=1e-4)

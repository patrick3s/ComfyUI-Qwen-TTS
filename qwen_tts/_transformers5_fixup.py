"""Runtime transformers-5 fixups applied on package import.

On transformers >= 5 the vendored Qwen3TTSTalkerRotaryEmbedding initializes
on the meta device, producing an all-zero inv_freq whose original_inv_freq
stays a meta reference; every forward then re-applies it and cos/sin go to
zero -> generation diverges (no EOS, runaway loop). Recompute both buffers on
the real device after from_pretrained. No-op on transformers < 5.
"""
from __future__ import annotations


def install() -> None:
    import sys
    import transformers

    if transformers.__version__.startswith("4."):
        return  # v4 path is correct already

    from .core.models import modeling_qwen3_tts as modeling_module
    from .inference.qwen3_tts_model import Qwen3TTSModel

    orig = Qwen3TTSModel.from_pretrained.__func__

    def from_pretrained_fixed(cls, pretrained_model_name_or_path, *args, **kwargs):
        model = orig(cls, pretrained_model_name_or_path, *args, **kwargs)
        try:
            fn = modeling_module.ROPE_INIT_FUNCTIONS["default"]
            device = next(model.model.talker.model.parameters()).device
            # Talker rotary (Qwen3TTSTalkerRotaryEmbedding).
            rot = model.model.talker.model.rotary_emb
            inv_freq, attention_scaling = fn(rot.config, device)
            rot.inv_freq = inv_freq
            rot.original_inv_freq = inv_freq.clone()
            rot.attention_scaling = attention_scaling
        except Exception:
            pass
        try:
            # Code-predictor (subtalker) rotary (Qwen3TTSRotaryEmbedding) is a
            # separate instance with the SAME meta-device problem; unfixed it
            # made the subtalker logits wrong under transformers 5.
            fn = modeling_module.ROPE_INIT_FUNCTIONS["default"]
            rot2 = model.model.talker.code_predictor.model.rotary_emb
            inv_freq2, scaling2 = fn(rot2.config, device)
            rot2.inv_freq = inv_freq2
            rot2.original_inv_freq = inv_freq2.clone()
            rot2.attention_scaling = scaling2
        except Exception:
            pass
        return model

    Qwen3TTSModel.from_pretrained = classmethod(from_pretrained_fixed)

    _install_cache_rename(modeling_module)


def _install_cache_rename(modeling_module) -> None:
    """transformers >= 5.24: generate() passes the KV cache as `cache=` and reads
    it back from outputs["cache"]; the vendored models still use
    `past_key_values`, so the cache was silently dropped and every step ran
    without context (noise instead of speech). Translate both directions."""
    import functools
    import inspect
    from transformers.generation.utils import GenerationMixin

    params = inspect.signature(GenerationMixin.prepare_inputs_for_generation).parameters
    if "cache" not in params:
        return  # older naming (<= 5.23): nothing to do

    for name in ("Qwen3TTSTalkerForConditionalGeneration",
                 "Qwen3TTSTalkerCodePredictorModelForConditionalGeneration"):
        cls = getattr(modeling_module, name, None)
        if cls is None or getattr(cls.forward, "_cache_rename", False):
            continue

        def make(orig_forward):
            @functools.wraps(orig_forward)
            def forward(self, *args, **kwargs):
                if "cache" in kwargs:
                    cache = kwargs.pop("cache")
                    if kwargs.get("past_key_values") is None:
                        kwargs["past_key_values"] = cache
                out = orig_forward(self, *args, **kwargs)
                pkv = getattr(out, "past_key_values", None)
                if pkv is not None:
                    out["cache"] = pkv
                return out
            forward._cache_rename = True
            return forward

        cls.forward = make(cls.forward)

"""Tiny random models built from configs, with an offline word-level tokenizer. For tests and dry runs only.

`qwen35-hybrid` copies the layout of Qwen3.5 / Holo-3.1 (Gated DeltaNet layers interleaved with gated full attention
every 4th layer, plus a vision tower) at toy width, so hybrid-specific code paths run on CPU in milliseconds.
"""
from __future__ import annotations

import torch

WORDS = ("the a an and or not is are was be to of in on at for with by from this that it its task done "
         "continue click type scroll open close save file cell sheet row column value total sum page button "
         "window menu text box ok cancel yes no step screen check verify finish failed success error wait "
         "red green blue one two three four five six seven eight nine ten zero first last next previous "
         "user assistant system answer question true false paris london rome berlin madrid city country "
         "capital france england italy germany spain cat dog bird fish tree house car road sky sea").split()

PRESETS = ("gpt2", "llama", "qwen35-hybrid")
CHAT_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} <|end|> {% endfor %}"
                 "{% if add_generation_prompt %}<|assistant|> {% endif %}")


# The last four ids are the Qwen vision tokens, matching image_token_id = V - 4 ... vision_end_token_id = V - 1 below.
VISION_TOKENS = ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>")
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


def make_tokenizer(vocab_size: int = 512):
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    specials = ["<pad>", "<unk>", "<bos>", "<eos>", "<|user|>", "<|assistant|>", "<|system|>", "<|end|>"]
    words = list(dict.fromkeys(WORDS))
    filler = [f"w{i}" for i in range(vocab_size - len(specials) - len(words) - len(VISION_TOKENS))]
    vocab = {t: i for i, t in enumerate(specials + words + filler + list(VISION_TOKENS))}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.add_special_tokens([AddedToken(v, special=True, normalized=False) for v in VISION_TOKENS])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", bos_token="<bos>",
                                  eos_token="<eos>")
    tok.chat_template = CHAT_TEMPLATE
    return tok


def build(preset: str, seed: int = 0):
    if preset not in PRESETS:
        from .envelope import ToolError
        raise ToolError("invalid_params", f"unknown tiny preset {preset!r}", hint=f"presets: {list(PRESETS)}")
    tok = make_tokenizer(512)
    V = len(tok)
    g = torch.random.fork_rng()
    with g:
        torch.manual_seed(seed)
        if preset == "gpt2":
            from transformers import GPT2Config, GPT2LMHeadModel
            cfg = GPT2Config(vocab_size=V, n_positions=128, n_embd=64, n_layer=4, n_head=4,
                             bos_token_id=2, eos_token_id=3, pad_token_id=0, tie_word_embeddings=False,
                             resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
            model = GPT2LMHeadModel(cfg)
        elif preset == "llama":
            from transformers import LlamaConfig, LlamaForCausalLM
            cfg = LlamaConfig(vocab_size=V, hidden_size=64, intermediate_size=192, num_hidden_layers=4,
                              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                              bos_token_id=2, eos_token_id=3, pad_token_id=0, tie_word_embeddings=False)
            model = LlamaForCausalLM(cfg)
        else:
            from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
            text = dict(model_type="qwen3_5_text", vocab_size=V, hidden_size=64, intermediate_size=128,
                        num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                        linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
                        linear_num_value_heads=4, linear_conv_kernel_dim=4, full_attention_interval=4,
                        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2, attn_output_gate=True,
                        partial_rotary_factor=0.25, max_position_embeddings=256, rms_norm_eps=1e-6,
                        tie_word_embeddings=False, eos_token_id=3, bos_token_id=2, pad_token_id=0)
            vision = dict(model_type="qwen3_5_vision", depth=2, hidden_size=32, intermediate_size=64, num_heads=2,
                          out_hidden_size=64, patch_size=16, spatial_merge_size=2, temporal_patch_size=2,
                          in_channels=3, num_position_embeddings=256)
            cfg = Qwen3_5Config(text_config=text, vision_config=vision, image_token_id=V - 4,
                                video_token_id=V - 3, vision_start_token_id=V - 2, vision_end_token_id=V - 1,
                                tie_word_embeddings=False)
            model = Qwen3_5ForConditionalGeneration(cfg)
    model.eval()
    return model, tok


def build_processor(tok):
    """A small Qwen3-VL processor for the qwen35-hybrid preset (images of a few patches). Needs pillow + torchvision."""
    from transformers import Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor
    ip = Qwen2VLImageProcessor(patch_size=16, temporal_patch_size=2, merge_size=2, min_pixels=32 * 32,
                               max_pixels=64 * 64 * 4)
    return Qwen3VLProcessor(image_processor=ip, tokenizer=tok, video_processor=Qwen3VLVideoProcessor())

'''
 Wan2.2 T5EncoderModel wrapper for SeeSR referring-expression conditioning.

 Loading follows wan/image2video.py WanI2V.__init__ (around line 88):
    self.text_encoder = T5EncoderModel(
        text_len=config.text_len,
        dtype=config.t5_dtype,
        device=torch.device('cpu'),
        checkpoint_path=os.path.join(checkpoint_dir, config.t5_checkpoint),
        tokenizer_path=os.path.join(checkpoint_dir, config.t5_tokenizer),
        shard_fn=shard_fn if t5_fsdp else None,
    )
 and encoding follows the call site in WanI2V.generate:
    context = self.text_encoder([input_prompt], self.device)
'''

import importlib.util
import os
import sys
import types

import torch
import torch.nn as nn

# Wan's UMT5-XXL text encoder hidden size.
T5_HIDDEN_SIZE = 4096


def get_t5_dtype(name):
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


def _load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _get_wan_t5_encoder_model_cls(wan_repo_path):
    """Import wan.modules.t5.T5EncoderModel without running wan/__init__.py.

    wan/__init__.py eagerly imports every generation mode (image2video,
    speech2video, animate, ...), which pulls in decord/peft/einops/etc. -
    none of which text encoding needs. t5.py itself only needs
    wan/modules/tokenizers.py, so those two files are loaded directly and
    registered under their normal dotted names (wan.modules.t5 /
    wan.modules.tokenizers) so t5.py's `from .tokenizers import ...` resolves.
    """
    if "wan.modules.t5" in sys.modules:
        return sys.modules["wan.modules.t5"].T5EncoderModel

    wan_dir = os.path.join(wan_repo_path, "wan")
    modules_dir = os.path.join(wan_dir, "modules")

    if "wan" not in sys.modules:
        wan_pkg = types.ModuleType("wan")
        wan_pkg.__path__ = [wan_dir]
        sys.modules["wan"] = wan_pkg
    if "wan.modules" not in sys.modules:
        wan_modules_pkg = types.ModuleType("wan.modules")
        wan_modules_pkg.__path__ = [modules_dir]
        sys.modules["wan.modules"] = wan_modules_pkg

    _load_module_from_path("wan.modules.tokenizers", os.path.join(modules_dir, "tokenizers.py"))
    t5_module = _load_module_from_path("wan.modules.t5", os.path.join(modules_dir, "t5.py"))
    return t5_module.T5EncoderModel


def load_wan_t5_encoder(args, device):
    """Load Wan2.2's T5EncoderModel exactly as in wan/image2video.py."""
    T5EncoderModel = _get_wan_t5_encoder_model_cls(args.wan_repo_path)

    t5_device = torch.device("cpu") if args.t5_cpu else device
    text_encoder = T5EncoderModel(
        text_len=args.t5_text_len,
        dtype=get_t5_dtype(args.t5_dtype),
        device=t5_device,
        checkpoint_path=os.path.join(args.wan_checkpoint_dir, args.t5_checkpoint),
        tokenizer_path=os.path.join(args.wan_checkpoint_dir, args.t5_tokenizer),
        shard_fn=None,
    )
    return text_encoder


@torch.no_grad()
def encode_answers(text_encoder, texts, device, t5_cpu):
    """RefCOCO answer strings -> padded (B, max_len, T5_HIDDEN_SIZE) tensor."""
    if t5_cpu:
        context_list = text_encoder(texts, torch.device("cpu"))
        context_list = [u.to(device) for u in context_list]
    else:
        context_list = text_encoder(texts, device)

    max_len = max(u.size(0) for u in context_list)
    dim = context_list[0].size(1)
    out = torch.zeros((len(context_list), max_len, dim), device=device, dtype=context_list[0].dtype)
    for i, u in enumerate(context_list):
        out[i, : u.size(0)] = u
    return out


class T5TextProjection(nn.Module):
    """Trainable adapter mapping Wan T5 hidden states to the SD cross-attention dim.

    The T5 encoder is frozen and trained on video captions, not RefCOCO-style
    referring expressions, so this projection is the part that gets finetuned
    to bridge the two distributions.
    """

    def __init__(self, cross_attention_dim, t5_hidden_size=T5_HIDDEN_SIZE):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(t5_hidden_size, cross_attention_dim),
            nn.LayerNorm(cross_attention_dim),
        )

    def forward(self, t5_embeds):
        return self.proj(t5_embeds.to(dtype=self.proj[0].weight.dtype))

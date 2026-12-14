"""Model loading shared by training and evaluation."""

import importlib.metadata
import platform
from pathlib import Path

from .core import PROJECT


def environment():
    import torch

    return {"python": platform.python_version(), "platform": platform.platform(),
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            **{name: importlib.metadata.version(name) for name in
               ("torch", "transformers", "peft", "accelerate", "datasets")}}


def choose_device(requested):
    import torch

    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Install a CUDA PyTorch build or use --device cpu")
    device = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if device == "auto":
        device = "cpu"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
             ) if device == "cuda" else torch.float32
    return device, dtype


def resolve_revision(model_name, revision):
    if Path(model_name).is_dir():
        return None
    from huggingface_hub import HfApi

    return HfApi().model_info(model_name, revision=revision).sha


def load_base(model_name, revision, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"revision": revision, "cache_dir": str(PROJECT / "models" / "cache"),
              "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **kwargs)
    model.to(device)
    return model, tokenizer


class TensorCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch
        from .core import pad_features

        return {key: torch.tensor(value, dtype=torch.long) for key, value in
                pad_features(features, self.pad_token_id).items()}

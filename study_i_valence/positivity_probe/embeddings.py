"""Pinned, frozen multilingual encoders with a pooled-only offline cache."""

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from study_i_common.io import digest

LAYERS = (4, 8, 12)


@dataclass(frozen=True)
class Checkpoint:
    model: str
    revision: str
    license: str
    weight_sha256: str
    vocabulary: str

    @property
    def files(self) -> tuple[str, ...]:
        return ("config.json", "tokenizer.json", "tokenizer_config.json", self.vocabulary,
                "model.safetensors", "README.md")


MODELS = {
    "VAL-7D": Checkpoint("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089", "MIT",
                         "6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb", "sentencepiece.bpe.model"),
    "VAL-7E": Checkpoint("google-bert/bert-base-multilingual-cased", "3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
                         "Apache-2.0", "876f584f15ebf14887dec17539c114bb99a032e96b9e72507a51c41e205337fc",
                         "vocab.txt"),
}


@dataclass
class Representations:
    vectors: NDArray
    input_tokens: NDArray
    content_tokens: NDArray
    status: NDArray
    provenance: dict


def json_hash(value: Any) -> str:
    """Hash a serializable input without ambiguity at record boundaries."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def snapshot(root: Path, checkpoint: Checkpoint, offline: bool) -> tuple[Path, dict]:
    """Acquire missing pinned artifacts or validate an already cached snapshot."""
    directory = root / checkpoint.model.split("/")[-1]
    if not all((directory / name).is_file() for name in checkpoint.files):
        if offline:
            raise FileNotFoundError(f"Offline checkpoint missing files in {directory}")
        from huggingface_hub import snapshot_download

        snapshot_download(checkpoint.model, revision=checkpoint.revision, local_dir=directory,
                          allow_patterns=list(checkpoint.files))
    hashes = {name: digest(directory / name) for name in checkpoint.files}
    if hashes["model.safetensors"] != checkpoint.weight_sha256:
        raise ValueError(f"{checkpoint.model}: pinned weight hash mismatch")
    return directory, hashes


def cache_key(texts: list[str], configuration: dict) -> str:
    """Include exact ordered text bits and all inference settings."""
    return json_hash({"texts": texts, "configuration": configuration})


def layer_indices(depth: int) -> tuple[int, ...]:
    """Hidden state index zero is the embedding output."""
    if depth < max(LAYERS):
        raise ValueError(f"Requested transformer layers {LAYERS} exceed depth {depth}")
    return LAYERS


def masked_mean(hidden: Any, attention_mask: Any, special_tokens_mask: Any) -> Any:
    """Mean over tokens that are both active and non-special."""
    mask = (attention_mask.bool() & ~special_tokens_mask.bool()).unsqueeze(-1)
    return hidden.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def parameter_hash(model: Any) -> str:
    """Check all base model parameter values, names and dtypes bit-for-bit."""
    signature = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            raise ValueError("Encoder parameters must be frozen")
        array = parameter.detach().cpu().contiguous().numpy()
        signature.update(repr((name, array.shape, array.dtype)).encode())
        signature.update(memoryview(array).cast("B"))
    return signature.hexdigest()


def extract(texts: list[str], checkpoint: Checkpoint, root: Path, *, device: str = "cpu",
            batch: int = 16, offline: bool = False, force: bool = False,
            models_dir: Path | None = None) -> Representations:
    """Return one row per original input, with explicit withholding for length or emptiness."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    if batch < 1:
        raise ValueError("Batch size must be positive")
    model_dir, hashes = snapshot(models_dir or root / "models", checkpoint, offline)
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    if not tokenizer.is_fast or tokenizer.padding_side != "right":
        raise ValueError("Expected a fast, right-padding tokenizer")
    layers = layer_indices(config.num_hidden_layers)
    # RoBERTa starts real positions after the padding index. BERT starts at zero.
    max_positions = config.max_position_embeddings
    if config.model_type == "xlm-roberta":
        max_positions -= config.pad_token_id + 1
    limit = min(int(tokenizer.model_max_length), max_positions)
    versions = {name: version(name) for name in ("torch", "transformers", "tokenizers", "safetensors")}
    settings = asdict(checkpoint) | {
        "artifact_sha256": hashes, "layers": list(layers), "transformer_depth": config.num_hidden_layers,
        "dimensions": config.hidden_size, "input_limit": limit, "dtype": "float32", "device": device,
        "device_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu",
        "batch_size": batch, "runtime": versions, "implementation_sha256": digest(Path(__file__)),
        "tokenizer": {"class": type(tokenizer).__name__, "fast": True, "padding": "right",
                      "special_tokens": tokenizer.all_special_tokens, "truncation": False},
        "pooling": "masked mean of non-padding, non-special tokens", "attention_implementation": "eager",
    }
    key = cache_key(texts, settings)
    target = root / "embeddings" / f"{key}.npz"
    if target.exists() and not force:
        with np.load(target, allow_pickle=False) as archive:
            from_cache = Representations(archive["vectors"], archive["input_tokens"], archive["content_tokens"],
                                         archive["status"], json.loads(archive["provenance"].item()))
        if (from_cache.provenance["cache_key"] != key or
                from_cache.vectors.shape != (len(texts), len(layers), config.hidden_size) or
                not from_cache.provenance["parameters_unchanged"]):
            raise ValueError(f"Invalid cached embeddings: {target}")
        return from_cache

    model, loading = AutoModel.from_pretrained(
        model_dir, use_safetensors=True, local_files_only=True, add_pooling_layer=False,
        attn_implementation="eager", output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise ValueError(f"Incomplete pretrained base encoder: {loading}")
    model.requires_grad_(False).eval().to(device)
    before = parameter_hash(model)
    tokens = tokenizer(texts, add_special_tokens=True, truncation=False,
                       return_attention_mask=True, return_special_tokens_mask=True)
    input_tokens = np.array([len(ids) for ids in tokens["input_ids"]])
    content_tokens = np.array([len(row) - sum(row) for row in tokens["special_tokens_mask"]])
    status = np.full(len(texts), "ok", dtype="<U20")
    status[content_tokens == 0] = "no_content_tokens"
    status[input_tokens > limit] = "overlength"
    vectors = np.full((len(texts), len(layers), config.hidden_size), np.nan, dtype=np.float32)
    valid = np.flatnonzero(status == "ok")
    # Length sorting reduces padding without changing original row order in the cache.
    valid = valid[np.argsort(input_tokens[valid], kind="stable")]
    with torch.inference_mode():
        for offset in range(0, len(valid), batch):
            ids = valid[offset:offset + batch]
            encoded = tokenizer.pad([{key: column[i] for key, column in tokens.items()} for i in ids],
                                    padding=True, return_tensors="pt").to(device)
            special = encoded.pop("special_tokens_mask")
            hidden = model(**encoded, output_hidden_states=True, return_dict=True).hidden_states
            if len(hidden) != config.num_hidden_layers + 1:
                raise ValueError("Unexpected encoder hidden-state indexing")
            pooled = torch.stack([masked_mean(hidden[layer], encoded["attention_mask"], special)
                                  for layer in layers], dim=1).cpu().numpy()
            finite = np.isfinite(pooled).all(axis=(1, 2))
            vectors[ids[finite]] = pooled[finite]
            status[ids[~finite]] = "nonfinite"
    after = parameter_hash(model)
    if model.training or before != after:
        raise RuntimeError("Frozen encoder assurance failed")
    provenance = settings | {
        "parameter_sha256_before": before, "parameter_sha256_after": after, "parameters_unchanged": True,
        "cache_key": key, "ordered_text_sha256": json_hash(texts), "unused_checkpoint_keys": sorted(loading["unexpected_keys"]),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.stem}.{os.getpid()}.npz")
    np.savez(temporary, vectors=vectors, input_tokens=input_tokens, content_tokens=content_tokens,
             status=status, provenance=json.dumps(provenance, sort_keys=True))
    temporary.replace(target)
    return Representations(vectors, input_tokens, content_tokens, status, provenance)

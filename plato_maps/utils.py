"""Utility helpers for validation, metrics, metadata, and Hugging Face Hub access."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

METADATA_JSON_KEY = "_plato_metadata_json"
DEFAULT_MAP_FILENAME = "map.safetensors"


def as_2d_tensor(
    x: Tensor | np.ndarray,
    name: str,
    *,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Convert a 2D Tensor or numpy array to a detached finite tensor."""
    if isinstance(x, np.ndarray):
        t = torch.from_numpy(x)
    elif isinstance(x, Tensor):
        t = x
    else:
        raise TypeError(f"{name} must be a torch.Tensor or numpy.ndarray, got {type(x).__name__}")

    if t.ndim != 2:
        raise ValueError(f"{name} must be a 2D tensor of shape (N, D), got shape {tuple(t.shape)}")
    if t.shape[0] < 1 or t.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(t.shape)}")

    t = t.detach().to(dtype=dtype)
    if not torch.isfinite(t).all():
        raise ValueError(f"{name} contains NaN or Inf values")
    return t


@torch.no_grad()
def compute_fit_metrics(
    keys_b: Tensor,
    pred_b: Tensor,
    mu_b: Tensor,
) -> dict[str, float]:
    """Compute alignment quality diagnostics in float64."""
    kb = keys_b.detach().to(dtype=torch.float64)
    pb = pred_b.detach().to(dtype=torch.float64)
    mb = mu_b.detach().to(dtype=torch.float64)

    residual = kb - pb
    centered_b = kb - mb
    centered_pred = pb - mb

    res_norm = float(torch.linalg.norm(residual, ord="fro").item())
    b_norm = float(torch.linalg.norm(centered_b, ord="fro").item())

    if b_norm > 0.0:
        rel_err = res_norm / b_norm
        r2 = 1.0 - (res_norm * res_norm) / (b_norm * b_norm)
    else:
        rel_err = 0.0 if res_norm == 0.0 else float("inf")
        r2 = 1.0 if res_norm == 0.0 else 0.0

    cos_full = _mean_cosine_similarity(pb, kb)
    cos_centered = _mean_cosine_similarity(centered_pred, centered_b)

    return {
        "relative_frobenius_error": rel_err,
        "r2": r2,
        "cosine_similarity": cos_full,
        "centered_cosine_similarity": cos_centered,
    }


def _mean_cosine_similarity(a: Tensor, b: Tensor, eps: float = 1e-12) -> float:
    """Mean row-wise cosine similarity, safely handling zero rows."""
    a_norm = torch.linalg.norm(a, dim=-1).clamp_min(eps)
    b_norm = torch.linalg.norm(b, dim=-1).clamp_min(eps)
    dots = (a * b).sum(dim=-1)
    return float((dots / (a_norm * b_norm)).mean().item())


def encode_metadata(
    header_fields: dict[str, str],
    user_metadata: dict[str, Any],
) -> dict[str, str]:
    """Encode structured metadata into safetensors string-only metadata dict."""
    encoded: dict[str, str] = {}

    for key, value in user_metadata.items():
        key_str = str(key)
        if isinstance(value, str):
            encoded[key_str] = value
        elif isinstance(value, bool):
            encoded[key_str] = "true" if value else "false"
        elif isinstance(value, (int, float)):
            encoded[key_str] = repr(value)
        elif value is not None:
            encoded[key_str] = json.dumps(value, sort_keys=True)

    # Core header fields always take precedence at top level for viewers.
    encoded.update(header_fields)

    if user_metadata:
        encoded[METADATA_JSON_KEY] = json.dumps(user_metadata, sort_keys=True, default=str)

    return encoded


def decode_metadata(raw: dict[str, str] | None, reserved_keys: set[str]) -> dict[str, Any]:
    """Decode safetensors string metadata back into a typed Python dictionary."""
    if not raw:
        return {}

    if METADATA_JSON_KEY in raw:
        try:
            parsed = json.loads(raw[METADATA_JSON_KEY])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return {k: v for k, v in raw.items() if k not in reserved_keys and k != METADATA_JSON_KEY}


def resolve_hub_file(
    repo_id: str,
    filename: str | None = None,
    *,
    revision: str = "main",
    repo_type: str | None = None,
    token: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Download a `.safetensors` map file from Hugging Face Hub.

    Uses ``huggingface_hub`` when installed, and falls back to a lightweight
    stdlib HTTP downloader with local caching otherwise.
    """
    if not repo_id or "/" not in repo_id:
        raise ValueError(
            f"repo_id must be in 'namespace/repo_name' format, got {repo_id!r}"
        )

    effective_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    try:
        from huggingface_hub import HfApi, hf_hub_download  # type: ignore[import-not-found]
    except ImportError:
        return _download_hub_stdlib(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            repo_type=repo_type,
            token=effective_token,
            cache_dir=cache_dir,
        )

    resolved_filename = filename
    if resolved_filename is None:
        api = HfApi(token=effective_token)
        files = api.list_repo_files(
            repo_id=repo_id,
            revision=revision,
            repo_type=repo_type,
        )
        resolved_filename = _pick_safetensors_file(repo_id, files)

    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=resolved_filename,
        revision=revision,
        repo_type=repo_type,
        token=effective_token,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    return Path(local_path)


def _pick_safetensors_file(repo_id: str, files: list[str]) -> str:
    """Select the default map safetensors file from a repository file list."""
    st_files = [f for f in files if f.endswith(".safetensors")]
    if DEFAULT_MAP_FILENAME in st_files:
        return DEFAULT_MAP_FILENAME
    if len(st_files) == 1:
        return st_files[0]
    if not st_files:
        raise FileNotFoundError(
            f"No .safetensors files found in Hugging Face repo {repo_id!r}."
        )
    available = ", ".join(sorted(st_files))
    raise ValueError(
        f"Multiple .safetensors files found in {repo_id!r}; "
        f"please specify `filename=...`. Available: {available}"
    )


def _download_hub_stdlib(
    repo_id: str,
    filename: str | None,
    *,
    revision: str,
    repo_type: str | None,
    token: str | None,
    cache_dir: str | Path | None,
) -> Path:
    """Minimal stdlib fallback to download a file from Hugging Face Hub."""
    headers = {"User-Agent": "plato-maps/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    resolved_filename = filename
    if resolved_filename is None:
        resolved_filename = _discover_filename_stdlib(
            repo_id=repo_id,
            revision=revision,
            repo_type=repo_type,
            headers=headers,
        )

    base_cache = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(os.environ.get("PLATO_MAPS_CACHE", Path.home() / ".cache" / "plato_maps"))
    )
    safe_repo = repo_id.replace("/", "--")
    dest = base_cache / "hub" / (repo_type or "model") / safe_repo / revision / resolved_filename
    if dest.exists():
        return dest

    prefix = f"{repo_type}s/" if repo_type in {"dataset", "space"} else ""
    url = f"https://huggingface.co/{prefix}{repo_id}/resolve/{revision}/{resolved_filename}"
    req = urllib.request.Request(url, headers=headers)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            with tmp_dest.open("wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
        tmp_dest.replace(dest)
    except urllib.error.HTTPError as exc:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise FileNotFoundError(
            f"Failed to download {resolved_filename!r} from Hugging Face repo "
            f"{repo_id!r} (HTTP {exc.code}): {exc.reason}"
        ) from exc
    except Exception:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise

    return dest


def _discover_filename_stdlib(
    repo_id: str,
    revision: str,
    repo_type: str | None,
    headers: dict[str, str],
) -> str:
    """Query the Hugging Face REST API to locate a `.safetensors` file."""
    api_kind = f"{repo_type}s" if repo_type in {"dataset", "space"} else "models"
    url = f"https://huggingface.co/api/{api_kind}/{repo_id}/revision/{revision}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return DEFAULT_MAP_FILENAME

    siblings = payload.get("siblings", [])
    files = [s["rfilename"] for s in siblings if isinstance(s, dict) and "rfilename" in s]
    if not files:
        return DEFAULT_MAP_FILENAME
    return _pick_safetensors_file(repo_id, files)

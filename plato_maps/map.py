"""Core Plato's Key Map implementation.

Implements the closed-form orthogonal Procrustes + global scale map:

    z_hat_B = mu_B + s * R @ (z_A - mu_A)

where:
    - mu_A, mu_B are the means of paired keys Z_A, Z_B
    - R = U @ Vh from the thin SVD of (Z_tilde_B.T @ Z_tilde_A)
    - s = ||Z_tilde_B||_F / ||R @ Z_tilde_A||_F
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, overload

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from plato_maps.utils import (
    as_2d_tensor,
    compute_fit_metrics,
    decode_metadata,
    encode_metadata,
    resolve_hub_file,
)

FORMAT_NAME = "plato-maps"
FORMAT_VERSION = "0.1"

_RESERVED_HEADER_KEYS = {
    "format",
    "format_version",
    "in_dim",
    "out_dim",
    "scale",
    "compressed",
    "rank",
    "dtype",
}


class Map:
    """A closed-form Plato's Key map translating representations from space A to space B.

    Applies the rigid affine transformation:

        z_hat_B = mu_B + scale * R @ (z_A - mu_A)

    Supports equal or unequal dimensions (orthogonal or semi-orthogonal ``R``),
    exact composition (chaining ``A -> B -> C``), low-rank/PCA compression
    (factorized ``R = U @ Vh``), and ``safetensors`` serialization with rich metadata.
    """

    def __init__(
        self,
        mu_a: Tensor,
        mu_b: Tensor,
        scale: float,
        *,
        R: Tensor | None = None,
        U: Tensor | None = None,
        Vh: Tensor | None = None,
        metadata: dict[str, Any] | None = None,
        _svd_u: Tensor | None = None,
        _svd_vh: Tensor | None = None,
        _svd_s: Tensor | None = None,
        _proj_energy_a: Tensor | None = None,
        _norm_b: float | None = None,
    ) -> None:
        if (R is None) == (U is None or Vh is None):
            raise ValueError(
                "Specify either dense `R` or both low-rank factors `U` and `Vh`, not both."
            )

        mu_a = mu_a.detach()
        mu_b = mu_b.detach()
        if mu_a.ndim != 1:
            raise ValueError(f"mu_a must be 1D, got shape {tuple(mu_a.shape)}")
        if mu_b.ndim != 1:
            raise ValueError(f"mu_b must be 1D, got shape {tuple(mu_b.shape)}")

        d_a = int(mu_a.shape[0])
        d_b = int(mu_b.shape[0])

        if R is not None:
            R = R.detach()
            if R.ndim != 2 or R.shape != (d_b, d_a):
                raise ValueError(
                    f"R must have shape ({d_b}, {d_a}), got {tuple(R.shape)}"
                )
            ref_dtype = R.dtype
            ref_device = R.device
            self._R: Tensor | None = R
            self._U: Tensor | None = None
            self._Vh: Tensor | None = None
        else:
            assert U is not None and Vh is not None
            U = U.detach()
            Vh = Vh.detach()
            if U.ndim != 2 or Vh.ndim != 2:
                raise ValueError(
                    f"U and Vh must be 2D, got shapes {tuple(U.shape)} and {tuple(Vh.shape)}"
                )
            if U.shape[0] != d_b or Vh.shape[1] != d_a or U.shape[1] != Vh.shape[0]:
                raise ValueError(
                    f"Incompatible factor shapes U={tuple(U.shape)}, Vh={tuple(Vh.shape)} "
                    f"for in_dim={d_a}, out_dim={d_b}"
                )
            if U.shape[1] < 1:
                raise ValueError("Compressed rank must be at least 1")
            ref_dtype = U.dtype
            ref_device = U.device
            self._R = None
            self._U = U
            self._Vh = Vh.to(device=ref_device, dtype=ref_dtype)

        self.mu_a: Tensor = mu_a.to(device=ref_device, dtype=ref_dtype)
        self.mu_b: Tensor = mu_b.to(device=ref_device, dtype=ref_dtype)
        self.scale: float = float(scale)
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}

        # Optional in-memory SVD caches from fit() so compress(k) preserves
        # exact cross-covariance ordering and Frobenius norm scaling.
        self._svd_u: Tensor | None = _svd_u.detach() if _svd_u is not None else None
        self._svd_vh: Tensor | None = _svd_vh.detach() if _svd_vh is not None else None
        self._svd_s: Tensor | None = _svd_s.detach() if _svd_s is not None else None
        self._proj_energy_a: Tensor | None = (
            _proj_energy_a.detach() if _proj_energy_a is not None else None
        )
        self._norm_b: float | None = _norm_b

    @property
    def in_dim(self) -> int:
        """Dimensionality of source (donor) keys."""
        return int(self.mu_a.shape[0])

    @property
    def out_dim(self) -> int:
        """Dimensionality of target (recipient) keys."""
        return int(self.mu_b.shape[0])

    @property
    def is_compressed(self) -> bool:
        """Whether this map is stored in low-rank factorized form (U, Vh)."""
        return self._R is None

    @property
    def rank(self) -> int | None:
        """Rank k if compressed, otherwise None (full-rank dense R)."""
        return int(self._U.shape[1]) if self._U is not None else None

    @property
    def U(self) -> Tensor | None:
        """Left factor of shape (out_dim, rank) if compressed, else None."""
        return self._U

    @property
    def Vh(self) -> Tensor | None:
        """Right factor of shape (rank, in_dim) if compressed, else None."""
        return self._Vh

    @property
    @torch.no_grad()
    def R(self) -> Tensor:
        """Dense (out_dim, in_dim) linear map matrix (materialized on demand if compressed)."""
        if self._R is not None:
            return self._R
        assert self._U is not None and self._Vh is not None
        return self._U @ self._Vh

    @property
    def dtype(self) -> torch.dtype:
        """Floating-point dtype of stored map tensors."""
        return self.mu_a.dtype

    @property
    def device(self) -> torch.device:
        """Device where map tensors reside."""
        return self.mu_a.device

    @property
    def num_parameters(self) -> int:
        """Total number of stored scalar parameters (excluding scale)."""
        base = self.mu_a.numel() + self.mu_b.numel()
        if self._R is not None:
            return base + self._R.numel()
        assert self._U is not None and self._Vh is not None
        return base + self._U.numel() + self._Vh.numel()

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        keys_a: Tensor | np.ndarray,
        keys_b: Tensor | np.ndarray,
        *,
        pca_dim: int | None = None,
        dtype: torch.dtype = torch.float32,
        source_model: str | None = None,
        target_model: str | None = None,
        source_layer: int | str | None = None,
        target_layer: int | str | None = None,
        extraction: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Map:
        """Fit a Plato's Key map in closed form from paired key matrices.

        Args:
            keys_a: Source (donor) keys of shape ``(N, d_a)``.
            keys_b: Target (recipient) keys of shape ``(N, d_b)``.
            pca_dim: Optional PCA compression dimension ``k``. If provided,
                each representation space is projected onto its top-``k``
                principal components before fitting the Procrustes rotation,
                returning a compact rank-``k`` map.
            dtype: Storage dtype for the fitted map tensors (default: ``torch.float32``).
                SVD and norm calculations always run in ``torch.float64`` for stability.
            source_model: Optional source (donor) model identifier (e.g. ``"Qwen/Qwen2.5-7B"``).
            target_model: Optional target (recipient) model identifier.
            source_layer: Optional source layer index or name.
            target_layer: Optional target layer index or name.
            extraction: Optional description of how keys were extracted
                (e.g. ``"hidden_states[layer], position=last"``).
            metadata: Optional extra provenance metadata merged into ``map.metadata``.

        Returns:
            A fitted :class:`Map` instance.
        """
        from plato_maps import __version__

        provenance: dict[str, Any] = {}
        if source_model is not None:
            provenance["source_model"] = source_model
        if target_model is not None:
            provenance["target_model"] = target_model
        if source_layer is not None:
            provenance["source_layer"] = source_layer
        if target_layer is not None:
            provenance["target_layer"] = target_layer
        if extraction is not None:
            provenance["extraction"] = extraction

        za_raw = as_2d_tensor(keys_a, "keys_a", dtype=torch.float64)
        zb_raw = as_2d_tensor(keys_b, "keys_b", dtype=torch.float64)

        if za_raw.shape[0] != zb_raw.shape[0]:
            raise ValueError(
                f"keys_a and keys_b must have the same number of samples, "
                f"got {za_raw.shape[0]} and {zb_raw.shape[0]}"
            )

        n_samples, d_a = za_raw.shape
        _, d_b = zb_raw.shape

        # Compute on the same device as keys_a (CPU if numpy or mismatched).
        work_device = za_raw.device if za_raw.device == zb_raw.device else torch.device("cpu")
        za_raw = za_raw.to(device=work_device)
        zb_raw = zb_raw.to(device=work_device)

        mu_a = za_raw.mean(dim=0)
        mu_b = zb_raw.mean(dim=0)
        z_a = za_raw - mu_a
        z_b = zb_raw - mu_b

        norm_b_t = torch.linalg.norm(z_b, ord="fro")
        norm_b = float(norm_b_t.item())

        if pca_dim is not None:
            max_pca = min(n_samples, d_a, d_b)
            if pca_dim < 1 or pca_dim > max_pca:
                raise ValueError(
                    f"pca_dim must be in [1, {max_pca}] for shapes "
                    f"keys_a={tuple(za_raw.shape)}, keys_b={tuple(zb_raw.shape)}, got {pca_dim}"
                )

            # Top-k principal components of each centered space.
            _, _, vha = torch.linalg.svd(z_a, full_matrices=False)
            _, _, vhb = torch.linalg.svd(z_b, full_matrices=False)
            p_a = vha[:pca_dim].T  # (d_a, k)
            p_b = vhb[:pca_dim].T  # (d_b, k)

            z_a_pca = z_a @ p_a  # (N, k)
            z_b_pca = z_b @ p_b  # (N, k)

            # Procrustes in k-dimensional PCA space, ordered by cross-covariance singular values.
            u_q, s_q, vh_q = torch.linalg.svd(z_b_pca.T @ z_a_pca, full_matrices=False)
            u_k = p_b @ u_q  # (d_b, k), orthonormal columns
            vh_k = vh_q @ p_a.T  # (k, d_a), orthonormal rows

            # Projected centered keys: (z_a @ Vh_k.T) @ U_k.T
            proj_a = z_a @ vh_k.T  # (N, k)
            proj_energy_a = proj_a.pow(2).sum(dim=0)  # (k,)
            rot_a = proj_a @ u_k.T  # (N, d_b)
            norm_rot_a = float(torch.linalg.norm(rot_a, ord="fro").item())
            if norm_rot_a == 0.0:
                raise ValueError(
                    "Cannot compute scale factor: projected centered source keys have zero norm."
                )

            scale = norm_b / norm_rot_a
            pred_b = mu_b + scale * rot_a
            metrics = compute_fit_metrics(zb_raw, pred_b, mu_b)

            fit_meta: dict[str, Any] = {
                "fit_method": "pca_procrustes",
                "num_keys": int(n_samples),
                "pca_dim": int(pca_dim),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "library_version": __version__,
                **metrics,
                **provenance,
            }
            if metadata:
                fit_meta.update(metadata)

            return cls(
                mu_a=mu_a.to(dtype=dtype),
                mu_b=mu_b.to(dtype=dtype),
                scale=scale,
                U=u_k.to(dtype=dtype),
                Vh=vh_k.to(dtype=dtype),
                metadata=fit_meta,
                _svd_u=u_k,
                _svd_vh=vh_k,
                _svd_s=s_q,
                _proj_energy_a=proj_energy_a,
                _norm_b=norm_b,
            )

        # Standard closed-form Procrustes: thin SVD of (Z_tilde_B.T @ Z_tilde_A)
        cross = z_b.T @ z_a  # (d_b, d_a)
        u_mat, s_vals, vh_mat = torch.linalg.svd(cross, full_matrices=False)
        r_mat = u_mat @ vh_mat  # (d_b, d_a), orthogonal or semi-orthogonal

        rot_a = z_a @ r_mat.T  # (N, d_b) == (R @ Z_tilde_A.T).T
        norm_rot_a = float(torch.linalg.norm(rot_a, ord="fro").item())
        if norm_rot_a == 0.0:
            raise ValueError(
                "Cannot compute scale factor: projected centered source keys have zero norm."
            )

        scale = norm_b / norm_rot_a
        pred_b = mu_b + scale * rot_a
        metrics = compute_fit_metrics(zb_raw, pred_b, mu_b)

        # Per-component projected energy ||z_a @ v_i||_2^2 for exact norm scaling under compress(k).
        proj_energy_a = (z_a @ vh_mat.T).pow(2).sum(dim=0)

        fit_meta = {
            "fit_method": "procrustes",
            "num_keys": int(n_samples),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "library_version": __version__,
            **metrics,
            **provenance,
        }
        if metadata:
            fit_meta.update(metadata)

        return cls(
            mu_a=mu_a.to(dtype=dtype),
            mu_b=mu_b.to(dtype=dtype),
            scale=scale,
            R=r_mat.to(dtype=dtype),
            metadata=fit_meta,
            _svd_u=u_mat,
            _svd_vh=vh_mat,
            _svd_s=s_vals,
            _proj_energy_a=proj_energy_a,
            _norm_b=norm_b,
        )

    @overload
    def apply(self, z: Tensor) -> Tensor: ...

    @overload
    def apply(self, z: np.ndarray) -> np.ndarray: ...

    @torch.no_grad()
    def apply(self, z: Tensor | np.ndarray) -> Tensor | np.ndarray:
        """Apply the map to a vector or batch of vectors: ``mu_B + s * R @ (z - mu_A)``.

        Accepts any tensor or numpy array of shape ``(..., in_dim)`` and returns
        the mapped output of shape ``(..., out_dim)`` with matching type, dtype,
        and device.
        """
        is_numpy = isinstance(z, np.ndarray)
        if is_numpy:
            z_t = torch.from_numpy(z)
        elif isinstance(z, Tensor):
            z_t = z
        else:
            raise TypeError(f"z must be a torch.Tensor or numpy.ndarray, got {type(z).__name__}")

        if z_t.ndim < 1 or z_t.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected z with last dimension {self.in_dim}, got shape {tuple(z_t.shape)}"
            )

        orig_dtype = z_t.dtype
        target_device = z_t.device

        # Compute in at least float32 (or float64 if either input or map is float64).
        promoted = torch.promote_types(orig_dtype, self.dtype)
        compute_dtype = (
            torch.float64 if promoted == torch.float64 else torch.float32
        )

        x = z_t.detach().to(device=target_device, dtype=compute_dtype)
        mu_a = self.mu_a.to(device=target_device, dtype=compute_dtype)
        mu_b = self.mu_b.to(device=target_device, dtype=compute_dtype)

        centered = x - mu_a
        if self._R is not None:
            r_mat = self._R.to(device=target_device, dtype=compute_dtype)
            rotated = centered @ r_mat.T
        else:
            assert self._U is not None and self._Vh is not None
            vh_mat = self._Vh.to(device=target_device, dtype=compute_dtype)
            u_mat = self._U.to(device=target_device, dtype=compute_dtype)
            rotated = (centered @ vh_mat.T) @ u_mat.T

        out = mu_b + self.scale * rotated
        out = out.to(dtype=orig_dtype)

        if is_numpy:
            return out.cpu().numpy()
        return out

    @overload
    def __call__(self, z: Tensor) -> Tensor: ...

    @overload
    def __call__(self, z: np.ndarray) -> np.ndarray: ...

    def __call__(self, z: Tensor | np.ndarray) -> Tensor | np.ndarray:
        """Shorthand for :meth:`apply`."""
        return self.apply(z)

    @torch.no_grad()
    def compose(self, other: Map) -> Map:
        """Chain this map (``A -> B``) with ``other`` (``B -> C``) to produce ``A -> C``.

        The composed map satisfies ``map_ab.compose(map_bc)(z) == map_bc(map_ab(z))``
        exactly for all inputs ``z``, even if the intermediate means differ.
        """
        if not isinstance(other, Map):
            raise TypeError(f"other must be a Map, got {type(other).__name__}")
        if self.out_dim != other.in_dim:
            raise ValueError(
                f"Cannot compose maps with mismatched intermediate dimensions: "
                f"self.out_dim={self.out_dim} != other.in_dim={other.in_dim}"
            )

        out_dtype = torch.promote_types(self.dtype, other.dtype)
        out_device = self.device

        mu_a_1 = self.mu_a.to(device=out_device, dtype=torch.float64)
        mu_b_1 = self.mu_b.to(device=out_device, dtype=torch.float64)
        mu_a_2 = other.mu_a.to(device=out_device, dtype=torch.float64)
        mu_b_2 = other.mu_b.to(device=out_device, dtype=torch.float64)

        r1 = self.R.to(device=out_device, dtype=torch.float64)
        r2 = other.R.to(device=out_device, dtype=torch.float64)

        # other(self(z)) = mu_b_2 + s2 * R2 @ (mu_b_1 - mu_a_2) + (s1 * s2) * (R2 @ R1) @ (z - mu_a_1)
        mu_c_new = mu_b_2 + other.scale * (r2 @ (mu_b_1 - mu_a_2))
        r_new = r2 @ r1
        scale_new = self.scale * other.scale

        composed_meta: dict[str, Any] = {
            "fit_method": "composed",
            "chain_length": int(self.metadata.get("chain_length", 1))
            + int(other.metadata.get("chain_length", 1)),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if "source_model" in self.metadata:
            composed_meta["source_model"] = self.metadata["source_model"]
        if "source_layer" in self.metadata:
            composed_meta["source_layer"] = self.metadata["source_layer"]
        if "target_model" in other.metadata:
            composed_meta["target_model"] = other.metadata["target_model"]
        if "target_layer" in other.metadata:
            composed_meta["target_layer"] = other.metadata["target_layer"]

        return Map(
            mu_a=mu_a_1.to(dtype=out_dtype),
            mu_b=mu_c_new.to(dtype=out_dtype),
            scale=scale_new,
            R=r_new.to(dtype=out_dtype),
            metadata=composed_meta,
        )

    @torch.no_grad()
    def compress(self, k: int) -> Map:
        """Compress this map to a rank-``k`` low-rank factorized representation ``(U, Vh)``.

        When called on a map produced by :meth:`fit`, uses the top-``k`` singular
        vectors of the cross-covariance matrix (ordered by alignment energy) and
        recomputes the exact Frobenius scale ``s_k = ||Z_tilde_B||_F / ||R_k @ Z_tilde_A||_F``.
        When called on an already-compressed map, truncates its factors to rank ``k``.
        When called on a dense map without cached SVD factors (e.g. loaded from disk
        or composed), performs a truncated SVD of ``R``.
        """
        max_rank = self.rank if self.is_compressed else min(self.in_dim, self.out_dim)
        assert max_rank is not None
        if not isinstance(k, int) or isinstance(k, bool) or k < 1 or k > max_rank:
            raise ValueError(
                f"k must be an integer in [1, {max_rank}], got {k!r}"
            )

        device = self.device
        dtype = self.dtype

        if self._svd_u is not None and self._svd_vh is not None:
            u_k = self._svd_u[:, :k].to(device=device)
            vh_k = self._svd_vh[:k, :].to(device=device)
            s_k_vals = self._svd_s[:k].to(device=device) if self._svd_s is not None else None
        elif self._U is not None and self._Vh is not None:
            u_k = self._U[:, :k].to(device=device, dtype=torch.float64)
            vh_k = self._Vh[:k, :].to(device=device, dtype=torch.float64)
            s_k_vals = None
        else:
            assert self._R is not None
            r64 = self._R.to(dtype=torch.float64)
            u_full, s_full, vh_full = torch.linalg.svd(r64, full_matrices=False)
            u_k = u_full[:, :k]
            vh_k = vh_full[:k, :]
            s_k_vals = s_full[:k]

        proj_energy_k: Tensor | None = None
        new_scale = self.scale
        if self._proj_energy_a is not None and self._norm_b is not None:
            proj_energy_k = self._proj_energy_a[:k]
            energy_sum = float(proj_energy_k.sum().item())
            if energy_sum > 0.0:
                new_scale = self._norm_b / (energy_sum ** 0.5)

        new_meta = dict(self.metadata)
        new_meta["compressed_rank"] = k

        return Map(
            mu_a=self.mu_a.clone(),
            mu_b=self.mu_b.clone(),
            scale=new_scale,
            U=u_k.to(device=device, dtype=dtype),
            Vh=vh_k.to(device=device, dtype=dtype),
            metadata=new_meta,
            _svd_u=u_k,
            _svd_vh=vh_k,
            _svd_s=s_k_vals,
            _proj_energy_a=proj_energy_k,
            _norm_b=self._norm_b,
        )

    @torch.no_grad()
    def to(
        self,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Map:
        """Return a copy of this map on the specified device and/or dtype."""
        target_device = self.device if device is None else torch.device(device)
        target_dtype = self.dtype if dtype is None else dtype

        return Map(
            mu_a=self.mu_a.to(device=target_device, dtype=target_dtype),
            mu_b=self.mu_b.to(device=target_device, dtype=target_dtype),
            scale=self.scale,
            R=self._R.to(device=target_device, dtype=target_dtype) if self._R is not None else None,
            U=self._U.to(device=target_device, dtype=target_dtype) if self._U is not None else None,
            Vh=self._Vh.to(device=target_device, dtype=target_dtype) if self._Vh is not None else None,
            metadata=dict(self.metadata),
            _svd_u=self._svd_u.to(device=target_device) if self._svd_u is not None else None,
            _svd_vh=self._svd_vh.to(device=target_device) if self._svd_vh is not None else None,
            _svd_s=self._svd_s.to(device=target_device) if self._svd_s is not None else None,
            _proj_energy_a=(
                self._proj_energy_a.to(device=target_device)
                if self._proj_energy_a is not None
                else None
            ),
            _norm_b=self._norm_b,
        )

    @torch.no_grad()
    def save(self, path: str | Path) -> Path:
        """Save the map and full metadata to a ``.safetensors`` file."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        tensors: dict[str, Tensor] = {
            "mu_a": self.mu_a.detach().cpu().contiguous(),
            "mu_b": self.mu_b.detach().cpu().contiguous(),
            "scale": torch.tensor([self.scale], dtype=torch.float64),
        }
        if self._R is not None:
            tensors["R"] = self._R.detach().cpu().contiguous()
        else:
            assert self._U is not None and self._Vh is not None
            tensors["U"] = self._U.detach().cpu().contiguous()
            tensors["Vh"] = self._Vh.detach().cpu().contiguous()

        header_fields: dict[str, str] = {
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            "in_dim": str(self.in_dim),
            "out_dim": str(self.out_dim),
            "scale": f"{self.scale:.12g}",
            "compressed": "true" if self.is_compressed else "false",
            "dtype": str(self.dtype).replace("torch.", ""),
        }
        if self.rank is not None:
            header_fields["rank"] = str(self.rank)

        meta_to_save = dict(self.metadata)
        meta_to_save.setdefault("created_at", datetime.now(timezone.utc).isoformat())

        encoded_meta = encode_metadata(header_fields, meta_to_save)
        save_file(tensors, str(dest), metadata=encoded_meta)
        return dest

    @classmethod
    @torch.no_grad()
    def load(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> Map:
        """Load a :class:`Map` from a ``.safetensors`` file."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Map file not found: {src}")

        device_str = str(device)
        with safe_open(str(src), framework="pt", device=device_str) as f:
            raw_meta = f.metadata()
            keys = set(f.keys())

            if "mu_a" not in keys or "mu_b" not in keys:
                raise ValueError(
                    f"Invalid plato-maps file {src}: missing required tensors 'mu_a' / 'mu_b'."
                )

            mu_a = f.get_tensor("mu_a")
            mu_b = f.get_tensor("mu_b")

            if "scale" in keys:
                scale = float(f.get_tensor("scale").reshape(-1)[0].item())
            elif raw_meta and "scale" in raw_meta:
                scale = float(raw_meta["scale"])
            else:
                raise ValueError(f"Invalid plato-maps file {src}: missing 'scale'.")

            r_mat: Tensor | None = None
            u_mat: Tensor | None = None
            vh_mat: Tensor | None = None

            if "R" in keys:
                r_mat = f.get_tensor("R")
            elif "U" in keys and "Vh" in keys:
                u_mat = f.get_tensor("U")
                vh_mat = f.get_tensor("Vh")
            else:
                raise ValueError(
                    f"Invalid plato-maps file {src}: expected 'R' or both 'U' and 'Vh'."
                )

        parsed_meta = decode_metadata(raw_meta, _RESERVED_HEADER_KEYS)
        return cls(
            mu_a=mu_a,
            mu_b=mu_b,
            scale=scale,
            R=r_mat,
            U=u_mat,
            Vh=vh_mat,
            metadata=parsed_meta,
        )

    @classmethod
    @torch.no_grad()
    def from_hub(
        cls,
        repo_id: str,
        filename: str | None = None,
        *,
        revision: str = "main",
        repo_type: str | None = None,
        token: str | None = None,
        cache_dir: str | Path | None = None,
        device: str | torch.device = "cpu",
    ) -> Map:
        """Download and load a precomputed :class:`Map` from Hugging Face Hub.

        Args:
            repo_id: Hugging Face repository ID (e.g. ``"user/plato-maps-qwen-to-llama"``).
            filename: Optional ``.safetensors`` path within the repository. If omitted,
                auto-selects ``map.safetensors`` or the single ``.safetensors`` file in the repo.
            revision: Git revision (branch, tag, or commit hash). Defaults to ``"main"``.
            repo_type: Optional HF repo type (``None`` for model, or ``"dataset"``).
            token: Optional Hugging Face auth token (falls back to ``HF_TOKEN`` env var).
            cache_dir: Optional local cache directory.
            device: Target torch device to load tensors onto.

        Returns:
            Loaded :class:`Map` instance.
        """
        local_path = resolve_hub_file(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            repo_type=repo_type,
            token=token,
            cache_dir=cache_dir,
        )
        return cls.load(local_path, device=device)

    def __repr__(self) -> str:
        parts = [
            f"in_dim={self.in_dim}",
            f"out_dim={self.out_dim}",
            f"scale={self.scale:.4g}",
        ]
        if self.is_compressed:
            parts.append(f"rank={self.rank}")
        parts.append(f"dtype={self.dtype}")
        if "source_model" in self.metadata and "target_model" in self.metadata:
            parts.append(
                f"{self.metadata['source_model']} -> {self.metadata['target_model']}"
            )
        return f"Map({', '.join(parts)})"

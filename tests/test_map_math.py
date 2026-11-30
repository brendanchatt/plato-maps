"""Tests for the mathematical core of plato_maps.Map."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from plato_maps import Map


def _random_orthogonal(d_out: int, d_in: int, seed: int) -> torch.Tensor:
    """Generate a random orthogonal or semi-orthogonal matrix of shape (d_out, d_in)."""
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn(d_out, d_in, generator=gen, dtype=torch.float64)
    u, _, vh = torch.linalg.svd(mat, full_matrices=False)
    return u @ vh


class TestFitAndApply:
    def test_exact_recovery_same_dimension(self) -> None:
        gen = torch.Generator().manual_seed(42)
        n, d = 200, 32
        keys_a = torch.randn(n, d, generator=gen, dtype=torch.float64) * 2.5 + 1.3
        r_true = _random_orthogonal(d, d, seed=7)
        s_true = 3.7
        shift_b = torch.randn(d, generator=gen, dtype=torch.float64) * 4.0

        keys_b = shift_b + s_true * ((keys_a - keys_a.mean(dim=0)) @ r_true.T)

        m = Map.fit(keys_a, keys_b, dtype=torch.float64)

        assert m.in_dim == d
        assert m.out_dim == d
        assert not m.is_compressed
        assert m.rank is None
        assert abs(m.scale - s_true) < 1e-10
        assert torch.allclose(m.R, r_true, atol=1e-10)
        assert torch.allclose(m.R.T @ m.R, torch.eye(d, dtype=torch.float64), atol=1e-10)
        assert torch.allclose(m.R @ m.R.T, torch.eye(d, dtype=torch.float64), atol=1e-10)

        pred_b = m(keys_a)
        assert torch.allclose(pred_b, keys_b, atol=1e-10)
        assert m.metadata["r2"] > 0.999999
        assert m.metadata["cosine_similarity"] > 0.999999
        assert m.metadata["num_keys"] == n

    def test_semi_orthogonal_up_projection(self) -> None:
        """d_b > d_a: R should have orthonormal columns (R.T @ R == I_{d_a})."""
        gen = torch.Generator().manual_seed(11)
        n, d_a, d_b = 150, 16, 48
        keys_a = torch.randn(n, d_a, generator=gen, dtype=torch.float64) + 0.5
        r_true = _random_orthogonal(d_b, d_a, seed=12)  # (48, 16), R.T @ R = I_16
        s_true = 2.25
        mu_b_true = torch.randn(d_b, generator=gen, dtype=torch.float64)

        keys_b = mu_b_true + s_true * ((keys_a - keys_a.mean(dim=0)) @ r_true.T)
        m = Map.fit(keys_a, keys_b, dtype=torch.float64)

        assert m.R.shape == (d_b, d_a)
        assert torch.allclose(m.R.T @ m.R, torch.eye(d_a, dtype=torch.float64), atol=1e-10)
        assert abs(m.scale - s_true) < 1e-10
        assert torch.allclose(m.apply(keys_a), keys_b, atol=1e-10)

    def test_semi_orthogonal_down_projection(self) -> None:
        """d_b < d_a: R should have orthonormal rows (R @ R.T == I_{d_b}) and exact scale."""
        gen = torch.Generator().manual_seed(21)
        n, d_a, d_b = 200, 48, 16
        r_true = _random_orthogonal(d_b, d_a, seed=22)  # (16, 48), R @ R.T = I_16
        s_true = 0.65
        mu_b_true = torch.randn(d_b, generator=gen, dtype=torch.float64)

        # 1) Isotropic source keys: exact recovery of R_true, s_true, and keys_b.
        raw_a = torch.randn(n, d_a, generator=gen, dtype=torch.float64)
        raw_a = raw_a - raw_a.mean(dim=0)
        q_a, _ = torch.linalg.qr(raw_a, mode="reduced")  # Q_a.T @ Q_a == I_{d_a}
        iso_a = q_a * (n**0.5) + 0.4
        iso_b = mu_b_true + s_true * ((iso_a - iso_a.mean(dim=0)) @ r_true.T)

        m_iso = Map.fit(iso_a, iso_b, dtype=torch.float64)
        assert m_iso.R.shape == (d_b, d_a)
        assert torch.allclose(m_iso.R @ m_iso.R.T, torch.eye(d_b, dtype=torch.float64), atol=1e-10)
        assert abs(m_iso.scale - s_true) < 1e-10
        assert torch.allclose(m_iso.R, r_true, atol=1e-10)
        assert torch.allclose(m_iso(iso_a), iso_b, atol=1e-10)

        # 2) General Gaussian source keys: semi-orthogonal, exact scale formula, optimal trace.
        keys_a = torch.randn(n, d_a, generator=gen, dtype=torch.float64) - 0.8
        keys_b = mu_b_true + s_true * ((keys_a - keys_a.mean(dim=0)) @ r_true.T)
        m = Map.fit(keys_a, keys_b, dtype=torch.float64)

        assert m.R.shape == (d_b, d_a)
        assert torch.allclose(m.R @ m.R.T, torch.eye(d_b, dtype=torch.float64), atol=1e-10)

        z_a = keys_a - keys_a.mean(dim=0)
        z_b = keys_b - keys_b.mean(dim=0)
        expected_s = torch.linalg.norm(z_b, ord="fro") / torch.linalg.norm(z_a @ m.R.T, ord="fro")
        assert abs(m.scale - float(expected_s.item())) < 1e-12

        cross = z_b.T @ z_a
        assert float(torch.trace(m.R.T @ cross)) >= float(torch.trace(r_true.T @ cross)) - 1e-10
        assert m.metadata["cosine_similarity"] > 0.9

    def test_apply_shapes_dtypes_numpy_and_no_grad(self) -> None:
        gen = torch.Generator().manual_seed(3)
        keys_a = torch.randn(64, 12, generator=gen)
        keys_b = torch.randn(64, 20, generator=gen)
        m = Map.fit(keys_a, keys_b)

        # 1D, 2D, 3D tensors
        for shape in [(12,), (5, 12), (2, 7, 12)]:
            z = torch.randn(*shape, requires_grad=True)
            out = m(z)
            assert out.shape == (*shape[:-1], 20)
            assert out.dtype == z.dtype
            assert not out.requires_grad

        # Low-precision dtypes preserved cleanly
        for dt in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
            z = torch.randn(4, 12, dtype=dt)
            out = m.apply(z)
            assert out.dtype == dt
            assert torch.isfinite(out).all()

        # Numpy arrays supported in both fit and apply
        np_a = keys_a.numpy()
        np_b = keys_b.numpy()
        m_np = Map.fit(np_a, np_b)
        out_np = m_np(np_a[:3])
        assert isinstance(out_np, np.ndarray)
        assert out_np.shape == (3, 20)
        assert np.allclose(out_np, m(keys_a[:3]).numpy(), atol=1e-5)

    def test_fit_validation_errors(self) -> None:
        a = torch.randn(10, 4)
        b = torch.randn(12, 4)
        with pytest.raises(ValueError, match="same number of samples"):
            Map.fit(a, b)

        with pytest.raises(ValueError, match="2D tensor"):
            Map.fit(torch.randn(10), torch.randn(10, 4))

        # Constant source keys -> zero centered norm
        const_a = torch.ones(10, 4)
        with pytest.raises(ValueError, match="zero norm"):
            Map.fit(const_a, torch.randn(10, 4))

        # NaN guard
        nan_a = torch.randn(10, 4)
        nan_a[0, 0] = float("nan")
        with pytest.raises(ValueError, match="NaN or Inf"):
            Map.fit(nan_a, torch.randn(10, 4))


class TestCompose:
    def test_compose_matches_sequential_application_exact(self) -> None:
        """Composed map A -> B -> C must equal map_bc(map_ab(z)) even with differing means."""
        gen = torch.Generator().manual_seed(101)
        keys_a = torch.randn(100, 16, generator=gen, dtype=torch.float64) + 1.0
        keys_b1 = torch.randn(100, 24, generator=gen, dtype=torch.float64) - 2.0
        # Deliberately use a different subset / shifted distribution for B -> C
        keys_b2 = torch.randn(80, 24, generator=gen, dtype=torch.float64) + 3.5
        keys_c = torch.randn(80, 12, generator=gen, dtype=torch.float64) + 0.7

        map_ab = Map.fit(
            keys_a,
            keys_b1,
            dtype=torch.float64,
            metadata={"source_model": "model-a", "target_model": "model-b"},
        )
        map_bc = Map.fit(
            keys_b2,
            keys_c,
            dtype=torch.float64,
            metadata={"source_model": "model-b", "target_model": "model-c"},
        )

        map_ac = map_ab.compose(map_bc)

        z_test = torch.randn(30, 16, generator=gen, dtype=torch.float64)
        expected = map_bc(map_ab(z_test))
        actual = map_ac(z_test)

        assert map_ac.in_dim == 16
        assert map_ac.out_dim == 12
        assert torch.allclose(actual, expected, atol=1e-11)
        assert map_ac.metadata["source_model"] == "model-a"
        assert map_ac.metadata["target_model"] == "model-c"
        assert map_ac.metadata["chain_length"] == 2

    def test_compose_three_hop_chain(self) -> None:
        gen = torch.Generator().manual_seed(202)
        m1 = Map.fit(torch.randn(50, 10, generator=gen), torch.randn(50, 14, generator=gen))
        m2 = Map.fit(torch.randn(50, 14, generator=gen), torch.randn(50, 18, generator=gen))
        m3 = Map.fit(torch.randn(50, 18, generator=gen), torch.randn(50, 8, generator=gen))

        chained = m1.compose(m2).compose(m3)
        z = torch.randn(12, 10, generator=gen)
        assert torch.allclose(chained(z), m3(m2(m1(z))), atol=1e-5)
        assert chained.metadata["chain_length"] == 3

    def test_compose_dimension_mismatch_raises(self) -> None:
        m1 = Map.fit(torch.randn(20, 8), torch.randn(20, 12))
        m2 = Map.fit(torch.randn(20, 10), torch.randn(20, 6))
        with pytest.raises(ValueError, match="mismatched intermediate dimensions"):
            m1.compose(m2)


class TestCompressionAndPCA:
    def test_compress_exact_on_low_rank_data(self) -> None:
        """If true paired data lives in a k-dim subspace, compress(k) has zero error."""
        gen = torch.Generator().manual_seed(303)
        n, d_a, d_b, true_rank = 120, 32, 40, 8

        latent = torch.randn(n, true_rank, generator=gen, dtype=torch.float64)
        basis_a = _random_orthogonal(d_a, true_rank, seed=304)
        basis_b = _random_orthogonal(d_b, true_rank, seed=305)
        q_rot = _random_orthogonal(true_rank, true_rank, seed=306)

        keys_a = latent @ basis_a.T + 1.5
        keys_b = 2.4 * (latent @ q_rot.T @ basis_b.T) - 0.7

        full_map = Map.fit(keys_a, keys_b, dtype=torch.float64)
        comp_map = full_map.compress(true_rank)

        assert comp_map.is_compressed
        assert comp_map.rank == true_rank
        assert comp_map.U is not None and comp_map.Vh is not None
        assert comp_map.U.shape == (d_b, true_rank)
        assert comp_map.Vh.shape == (true_rank, d_a)
        assert comp_map.num_parameters < full_map.num_parameters

        # Orthonormal factors
        eye_k = torch.eye(true_rank, dtype=torch.float64)
        assert torch.allclose(comp_map.U.T @ comp_map.U, eye_k, atol=1e-10)
        assert torch.allclose(comp_map.Vh @ comp_map.Vh.T, eye_k, atol=1e-10)

        # Zero reconstruction error on low-rank data
        assert torch.allclose(comp_map(keys_a), keys_b, atol=1e-10)
        assert torch.allclose(comp_map(keys_a), full_map(keys_a), atol=1e-10)

    def test_compress_full_rank_equals_uncompressed(self) -> None:
        gen = torch.Generator().manual_seed(404)
        keys_a = torch.randn(100, 16, generator=gen, dtype=torch.float64)
        keys_b = torch.randn(100, 20, generator=gen, dtype=torch.float64)

        full_map = Map.fit(keys_a, keys_b, dtype=torch.float64)
        comp_full = full_map.compress(16)

        assert comp_full.rank == 16
        assert abs(comp_full.scale - full_map.scale) < 1e-12
        assert torch.allclose(comp_full(keys_a), full_map(keys_a), atol=1e-11)

    def test_compress_preserves_exact_frobenius_scale(self) -> None:
        gen = torch.Generator().manual_seed(505)
        keys_a = torch.randn(120, 24, generator=gen, dtype=torch.float64)
        keys_b = torch.randn(120, 24, generator=gen, dtype=torch.float64) * 3.0

        m = Map.fit(keys_a, keys_b, dtype=torch.float64)
        m_k = m.compress(10)

        z_a = keys_a - keys_a.mean(dim=0)
        z_b = keys_b - keys_b.mean(dim=0)
        expected_s = torch.linalg.norm(z_b, ord="fro") / torch.linalg.norm(
            z_a @ m_k.R.T, ord="fro"
        )
        assert abs(m_k.scale - float(expected_s.item())) < 1e-11

        # Further compressing a compressed map works and stays exact
        m_k2 = m_k.compress(4)
        assert m_k2.rank == 4
        expected_s2 = torch.linalg.norm(z_b, ord="fro") / torch.linalg.norm(
            z_a @ m_k2.R.T, ord="fro"
        )
        assert abs(m_k2.scale - float(expected_s2.item())) < 1e-11

    def test_fit_with_pca_dim(self) -> None:
        gen = torch.Generator().manual_seed(606)
        n, d_a, d_b, k = 150, 32, 28, 10
        latent = torch.randn(n, k, generator=gen, dtype=torch.float64)
        basis_a = _random_orthogonal(d_a, k, seed=607)
        basis_b = _random_orthogonal(d_b, k, seed=608)
        q = _random_orthogonal(k, k, seed=609)

        keys_a = latent @ basis_a.T + 0.2
        keys_b = 1.8 * (latent @ q.T @ basis_b.T) - 0.4

        m_pca = Map.fit(keys_a, keys_b, pca_dim=k, dtype=torch.float64)
        assert m_pca.is_compressed
        assert m_pca.rank == k
        assert m_pca.metadata["fit_method"] == "pca_procrustes"
        assert m_pca.metadata["pca_dim"] == k
        assert torch.allclose(m_pca(keys_a), keys_b, atol=1e-10)

    def test_compress_invalid_k_raises(self) -> None:
        m = Map.fit(torch.randn(30, 10), torch.randn(30, 12))
        with pytest.raises(ValueError):
            m.compress(0)
        with pytest.raises(ValueError):
            m.compress(11)
        with pytest.raises(ValueError):
            m.compress(True)  # type: ignore[arg-type]

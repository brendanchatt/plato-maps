"""Tests for safetensors save/load, metadata preservation, and Hub loading."""

from __future__ import annotations

import builtins
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

from plato_maps import Map


class TestSaveLoadRoundtrip:
    def test_full_rank_roundtrip_and_metadata(self, tmp_path: Path) -> None:
        gen = torch.Generator().manual_seed(77)
        keys_a = torch.randn(80, 24, generator=gen)
        keys_b = torch.randn(80, 32, generator=gen)

        custom_meta = {
            "source_model": "Qwen/Qwen2.5-7B",
            "target_model": "meta-llama/Llama-3.1-8B",
            "source_layer": 14,
            "target_layer": 16,
            "tags": ["factual", "procrustes"],
        }
        m = Map.fit(keys_a, keys_b, metadata=custom_meta)

        out_file = tmp_path / "nested" / "qwen_to_llama.safetensors"
        saved_path = m.save(out_file)
        assert saved_path == out_file
        assert out_file.exists()

        # Verify raw safetensors header fields for Hub viewers
        with safe_open(str(out_file), framework="pt", device="cpu") as f:
            raw_meta = f.metadata()
            assert raw_meta is not None
            assert raw_meta["format"] == "plato-maps"
            assert raw_meta["in_dim"] == "24"
            assert raw_meta["out_dim"] == "32"
            assert raw_meta["compressed"] == "false"
            assert raw_meta["source_model"] == "Qwen/Qwen2.5-7B"
            assert set(f.keys()) == {"mu_a", "mu_b", "R", "scale"}

        loaded = Map.load(out_file)
        assert loaded.in_dim == 24
        assert loaded.out_dim == 32
        assert not loaded.is_compressed
        assert loaded.scale == pytest.approx(m.scale, rel=1e-12)
        assert torch.equal(loaded.mu_a, m.mu_a)
        assert torch.equal(loaded.mu_b, m.mu_b)
        assert torch.equal(loaded.R, m.R)

        # Typed metadata roundtrip
        assert loaded.metadata["source_model"] == "Qwen/Qwen2.5-7B"
        assert loaded.metadata["source_layer"] == 14
        assert loaded.metadata["num_keys"] == 80
        assert loaded.metadata["tags"] == ["factual", "procrustes"]
        assert isinstance(loaded.metadata["r2"], float)

        # Outputs identical
        z = torch.randn(10, 24, generator=gen)
        assert torch.allclose(loaded(z), m(z), atol=1e-7)

    def test_compressed_roundtrip_and_smaller_file(self, tmp_path: Path) -> None:
        gen = torch.Generator().manual_seed(88)
        keys_a = torch.randn(120, 128, generator=gen)
        keys_b = torch.randn(120, 128, generator=gen)

        full_map = Map.fit(keys_a, keys_b)
        comp_map = full_map.compress(16)

        full_path = tmp_path / "full.safetensors"
        comp_path = tmp_path / "comp.safetensors"
        full_map.save(full_path)
        comp_map.save(comp_path)

        assert comp_path.stat().st_size < full_path.stat().st_size * 0.4

        with safe_open(str(comp_path), framework="pt", device="cpu") as f:
            raw_meta = f.metadata()
            assert raw_meta is not None
            assert raw_meta["compressed"] == "true"
            assert raw_meta["rank"] == "16"
            assert set(f.keys()) == {"mu_a", "mu_b", "U", "Vh", "scale"}

        loaded = Map.load(comp_path)
        assert loaded.is_compressed
        assert loaded.rank == 16
        assert loaded.U is not None and loaded.Vh is not None
        assert comp_map.U is not None and comp_map.Vh is not None
        assert torch.equal(loaded.U, comp_map.U)
        assert torch.equal(loaded.Vh, comp_map.Vh)

        z = torch.randn(8, 128, generator=gen)
        assert torch.allclose(loaded(z), comp_map(z), atol=1e-7)

    def test_provenance_kwargs_and_auto_created_at(self, tmp_path: Path) -> None:
        m = Map.fit(
            torch.randn(30, 8),
            torch.randn(30, 12),
            source_model="Qwen/Qwen2.5-1.5B",
            target_model="HuggingFaceTB/SmolLM2-1.7B",
            source_layer=14,
            target_layer=12,
            extraction="hidden_states[layer], position=last",
        )
        p1 = m.save(tmp_path / "provenance.safetensors")
        with safe_open(str(p1), framework="pt", device="cpu") as f:
            raw = f.metadata()
            assert raw is not None
            assert raw["source_model"] == "Qwen/Qwen2.5-1.5B"
            assert raw["target_model"] == "HuggingFaceTB/SmolLM2-1.7B"
            assert raw["source_layer"] == "14"
            assert raw["target_layer"] == "12"
            assert raw["extraction"] == "hidden_states[layer], position=last"
            assert "created_at" in raw

        loaded = Map.load(p1)
        assert loaded.metadata["source_model"] == "Qwen/Qwen2.5-1.5B"
        assert loaded.metadata["target_model"] == "HuggingFaceTB/SmolLM2-1.7B"
        assert loaded.metadata["source_layer"] == 14
        assert loaded.metadata["target_layer"] == 12
        assert loaded.metadata["extraction"] == "hidden_states[layer], position=last"
        assert isinstance(loaded.metadata["created_at"], str)

        # Even a manually constructed Map gets created_at stamped on save.
        manual = Map(
            mu_a=torch.zeros(4),
            mu_b=torch.zeros(4),
            scale=1.0,
            R=torch.eye(4),
        )
        p2 = manual.save(tmp_path / "manual.safetensors")
        loaded_manual = Map.load(p2)
        assert isinstance(loaded_manual.metadata["created_at"], str)

    def test_load_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            Map.load(tmp_path / "does_not_exist.safetensors")

    def test_to_dtype_and_repr(self) -> None:
        m = Map.fit(
            torch.randn(20, 8),
            torch.randn(20, 12),
            metadata={"source_model": "A", "target_model": "B"},
        )
        m64 = m.to(dtype=torch.float64)
        assert m64.dtype == torch.float64
        assert m.dtype == torch.float32
        text = repr(m)
        assert "in_dim=8" in text
        assert "out_dim=12" in text
        assert "A -> B" in text


class TestFromHub:
    def test_from_hub_uses_huggingface_hub_when_installed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        m = Map.fit(torch.randn(20, 6), torch.randn(20, 8))
        saved = m.save(tmp_path / "map.safetensors")

        calls: dict[str, object] = {}

        class FakeHfApi:
            def __init__(self, token: str | None = None) -> None:
                calls["token"] = token

            def list_repo_files(
                self, repo_id: str, revision: str = "main", repo_type: str | None = None
            ) -> list[str]:
                calls["listed_repo"] = repo_id
                return ["README.md", "map.safetensors"]

        def fake_download(
            repo_id: str,
            filename: str,
            revision: str = "main",
            repo_type: str | None = None,
            token: str | None = None,
            cache_dir: str | None = None,
        ) -> str:
            calls["downloaded"] = (repo_id, filename, revision, repo_type)
            return str(saved)

        fake_mod = SimpleNamespace(HfApi=FakeHfApi, hf_hub_download=fake_download)
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

        loaded = Map.from_hub("someone/plato-map-demo")
        assert calls["listed_repo"] == "someone/plato-map-demo"
        assert calls["downloaded"] == ("someone/plato-map-demo", "map.safetensors", "main", None)
        assert torch.equal(loaded.R, m.R)

    def test_from_hub_ambiguous_files_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class FakeHfApi:
            def __init__(self, token: str | None = None) -> None:
                pass

            def list_repo_files(self, **kwargs: object) -> list[str]:
                return ["a_to_b.safetensors", "b_to_c.safetensors"]

        fake_mod = SimpleNamespace(HfApi=FakeHfApi, hf_hub_download=lambda **kw: "")
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

        with pytest.raises(ValueError, match="Multiple .safetensors files"):
            Map.from_hub("someone/plato-map-collection")

    def test_from_hub_stdlib_cache_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When huggingface_hub is unavailable, stdlib fallback loads cached file cleanly."""
        m = Map.fit(torch.randn(20, 6), torch.randn(20, 6))
        cache_file = (
            tmp_path
            / "hub"
            / "model"
            / "org--demo-map"
            / "main"
            / "custom.safetensors"
        )
        m.save(cache_file)

        real_import = builtins.__import__

        def block_hf_hub(name: str, *args: object, **kwargs: object) -> object:
            if name == "huggingface_hub":
                raise ImportError("simulated missing huggingface_hub")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", block_hf_hub)
        loaded = Map.from_hub("org/demo-map", filename="custom.safetensors", cache_dir=tmp_path)
        assert torch.equal(loaded.R, m.R)

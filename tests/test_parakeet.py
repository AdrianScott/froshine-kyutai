import os
import tempfile
import types
from pathlib import Path
import unittest
from unittest import mock

from brovis.asr.parakeet import ParakeetAsr, ParakeetUnavailableError


class FakeModel:
    pass


class FakeConformerEncoder:
    def __init__(self, feat_in=None, att_context_size=None, att_context_style=None):
        pass


class RetryModelClass:
    calls = []

    @classmethod
    def from_pretrained(cls, **kwargs):
        cls.calls.append(("from_pretrained", kwargs))
        if kwargs.get("return_config"):
            return {
                "encoder": {
                    "att_context_size": [-1, -1],
                    "att_chunk_context_size": [[70], [1, 2]],
                }
            }
        if kwargs.get("return_model_file"):
            return "/tmp/fake.nemo"
        raise TypeError("ConformerEncoder.__init__() got an unexpected keyword argument 'att_chunk_context_size'")

    @classmethod
    def restore_from(cls, **kwargs):
        cls.calls.append(("restore_from", kwargs))
        return FakeModel()


class FailedRetryModelClass(RetryModelClass):
    calls = []

    @classmethod
    def restore_from(cls, **kwargs):
        raise RuntimeError("still broken")


class WrappedRetryModelClass(RetryModelClass):
    calls = []

    @classmethod
    def from_pretrained(cls, **kwargs):
        cls.calls.append(("from_pretrained", kwargs))
        if kwargs.get("return_config"):
            return {"encoder": {"att_chunk_context_size": [1]}}
        if kwargs.get("return_model_file"):
            return "/tmp/fake.nemo"
        raise RuntimeError(
            "Hydra wrapper: TypeError(\"ConformerEncoder.__init__() got an "
            "unexpected keyword argument 'att_chunk_context_size'\")"
        )


class ParakeetLoaderTests(unittest.TestCase):
    def setUp(self):
        RetryModelClass.calls = []
        FailedRetryModelClass.calls = []
        WrappedRetryModelClass.calls = []
        # Exercise compatibility handling without importing the GPU/NeMo stack.
        dependencies = mock.patch.dict("sys.modules", {
            "torch": types.SimpleNamespace(
                cuda=types.SimpleNamespace(is_available=lambda: False)
            ),
            "nemo.collections.asr.modules": types.SimpleNamespace(
                ConformerEncoder=FakeConformerEncoder
            ),
        })
        dependencies.start()
        self.addCleanup(dependencies.stop)

    def test_remove_incompatible_config_keys_nested(self):
        cfg = {
            "encoder": {
                "att_chunk_context_size": [1],
                "child": {"att_chunk_context_size": [2]},
            },
            "other": [{"att_chunk_context_size": [3]}],
        }
        removed = ParakeetAsr._remove_incompatible_config_keys(cfg)
        self.assertEqual(removed, 3)
        self.assertNotIn("att_chunk_context_size", cfg["encoder"])
        self.assertNotIn("att_chunk_context_size", cfg["encoder"]["child"])
        self.assertNotIn("att_chunk_context_size", cfg["other"][0])

    def test_remove_unsupported_encoder_keys_preserves_hydra_target(self):
        cfg = {
            "encoder": {
                "_target_": "nemo.collections.asr.modules.ConformerEncoder",
                "feat_in": 80,
                "att_context_size": [-1, -1],
                "conv_context_style": "dcc",
            }
        }
        removed = ParakeetAsr._remove_unsupported_encoder_keys(
            cfg,
            {"self", "feat_in", "att_context_size"},
        )
        self.assertEqual(removed, 1)
        self.assertNotIn("conv_context_style", cfg["encoder"])
        self.assertIn("_target_", cfg["encoder"])

    def test_normalize_encoder_context_maps_chunked_limited_with_rc(self):
        cfg = {
            "encoder": {
                "att_context_style": "chunked_limited_with_rc",
                "att_context_size": [-1, -1],
                "att_chunk_context_size": [[70], [1, 2, 7, 13], [0, 1]],
            }
        }
        changed = ParakeetAsr._normalize_encoder_context(cfg)
        self.assertEqual(changed, 2)
        self.assertEqual(cfg["encoder"]["att_context_style"], "chunked_limited")
        self.assertEqual(cfg["encoder"]["att_context_size"], [70, 13])

    def test_ensure_transcribe_dataset_configs_replaces_none(self):
        cfg = {"validation_ds": None, "test_ds": None}
        changed = ParakeetAsr._ensure_transcribe_dataset_configs(cfg)
        self.assertEqual(changed, 2)
        self.assertEqual(cfg["validation_ds"], {})
        self.assertEqual(cfg["test_ds"], {})

    def test_default_parakeet_model_prefers_normalized_config(self):
        self.assertTrue(
            ParakeetAsr("nvidia/parakeet-unified-en-0.6b", "cpu")._prefers_normalized_config()
        )
        self.assertFalse(ParakeetAsr("other/model", "cpu")._prefers_normalized_config())

    def test_resolve_device_rejects_unavailable_cuda(self):
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False)
        )
        with mock.patch.dict("sys.modules", {"torch": fake_torch}):
            with self.assertRaises(ParakeetUnavailableError):
                ParakeetAsr._resolve_device("cuda")

    def test_resolve_device_auto_uses_cuda_when_available(self):
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: True)
        )
        with mock.patch.dict("sys.modules", {"torch": fake_torch}):
            self.assertEqual(ParakeetAsr._resolve_device("auto"), "cuda")

    def test_loader_retries_att_chunk_context_size_with_normalized_config(self):
        backend = ParakeetAsr("fake-model", "cpu")
        model = backend._load_with_model_class(RetryModelClass)
        self.assertIsInstance(model, FakeModel)
        restore_calls = [
            kwargs for name, kwargs in RetryModelClass.calls if name == "restore_from"
        ]
        self.assertEqual(len(restore_calls), 1)
        cfg = restore_calls[0]["override_config_path"]
        self.assertNotIn("att_chunk_context_size", cfg["encoder"])
        self.assertEqual(restore_calls[0]["restore_path"], "/tmp/fake.nemo")

    def test_loader_retries_wrapped_att_chunk_context_size_error(self):
        backend = ParakeetAsr("fake-model", "cpu")
        model = backend._load_with_model_class(WrappedRetryModelClass)
        self.assertIsInstance(model, FakeModel)

    def test_loader_reports_normalized_retry_failure(self):
        backend = ParakeetAsr("fake-model", "cpu")
        with self.assertRaises(ParakeetUnavailableError) as context:
            backend._load_with_model_class(FailedRetryModelClass)
        self.assertIn("compatibility retry", str(context.exception))

    def test_load_pretrained_model_tries_next_class_after_failure(self):
        class BadClass:
            @classmethod
            def from_pretrained(cls, **kwargs):
                raise RuntimeError("bad class")

        class GoodClass:
            @classmethod
            def from_pretrained(cls, **kwargs):
                return FakeModel()

        namespace = types.SimpleNamespace(
            EncDecRNNTBPEModel=BadClass,
            EncDecHybridRNNTCTCBPEModel=GoodClass,
        )
        backend = ParakeetAsr("fake-model", "cpu")
        self.assertIsInstance(backend._load_pretrained_model(namespace), FakeModel)

    def test_configure_runtime_environment_sets_writable_cache_dirs(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(
            os.environ, {"HOME": root}, clear=True
        ):
            ParakeetAsr.configure_runtime_environment()
            for key, folder in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "matplotlib")):
                path = Path(os.environ[key])
                self.assertEqual(path, Path(root) / ".cache" / "brovis" / folder)
                self.assertEqual(path.stat().st_mode & 0o777, 0o700)

    def test_cache_overrides_take_precedence(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(
            os.environ, {"XDG_CACHE_HOME": root, "MPLCONFIGDIR": root}, clear=True
        ):
            ParakeetAsr.configure_runtime_environment()
            self.assertEqual(os.environ["NUMBA_CACHE_DIR"], str(Path(root) / "brovis/numba"))
            self.assertEqual(os.environ["MPLCONFIGDIR"], root)


if __name__ == "__main__":
    unittest.main()

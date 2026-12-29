import importlib
import unittest

from app.adapters import available_adapters, get_adapter_class
from app.core.registry import load_registry


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = load_registry()

    def test_exactly_18_models(self):
        models = self.registry.models()
        self.assertEqual(len(models), 18)
        self.assertEqual([m.order for m in models], list(range(1, 19)))
        self.assertEqual(len({m.id for m in models}), 18)

    def test_every_model_has_verified_source_and_files(self):
        for model in self.registry.models():
            with self.subTest(model=model.id):
                self.assertTrue(model.source_url.startswith("https://huggingface.co/"), model.source_url)
                self.assertTrue(model.repo, "repo missing")
                self.assertTrue(model.revision, "revision missing")
                self.assertGreater(len(model.download_files), 0)
                for f in model.download_files:
                    self.assertGreater(f.size, 0, f"{model.id}:{f.remote} size unknown")
                    self.assertFalse(f.remote.startswith("/"), f.remote)
                self.assertTrue(model.description_fa)

    def test_every_adapter_is_real_and_importable(self):
        known = set(available_adapters())
        for model in self.registry.models():
            with self.subTest(model=model.id):
                self.assertIn(model.adapter, known)
                cls = get_adapter_class(model.adapter)
                self.assertTrue(hasattr(cls, "transcribe"))
                self.assertNotEqual(model.adapter, "mock")

    def test_runtime_specs_exist(self):
        for model in self.registry.models():
            with self.subTest(model=model.id):
                spec = self.registry.runtime(model.runtime)
                if spec.rust:
                    self.assertTrue(spec.rust)
                else:
                    self.assertTrue(spec.requirements.endswith(".txt"))
                    self.assertGreater(len(spec.imports), 0)

    def test_params_have_valid_defaults(self):
        for model in self.registry.models():
            for p in model.params:
                with self.subTest(model=model.id, param=p.key):
                    if p.type == "choice":
                        self.assertIn(p.default, p.choices)
                    elif p.type == "int":
                        self.assertIsInstance(p.default, int)
                        if p.min is not None:
                            self.assertGreaterEqual(p.default, p.min)
                        if p.max is not None:
                            self.assertLessEqual(p.default, p.max)
                    elif p.type == "bool":
                        self.assertIsInstance(p.default, bool)

    def test_required_models_present_and_distinct(self):
        ids = {m.id for m in self.registry.models()}
        for expected in (
            "taraneh-wlarge", "taraneh-wmedium", "nemotron-asr-streaming-farsi", "rizeh-v1.6-lm",
            "persian-lombalo", "buzzasr-persian", "taraneh-q0.6b", "fastconformer-115m",
            "persian-zipformer", "koochik-v1.0", "nava", "c1tech-whisper-small-persian",
            "taraneh-q1.7b", "qwen3-asr-1.7b", "qwen3-asr-0.6b", "whisper-large-v3",
            "whisper-medium", "whisper-small",
        ):
            self.assertIn(expected, ids)

    def test_rizeh_uses_lm_adapter_not_plain(self):
        model = self.registry.get("rizeh-v1.6-lm")
        self.assertEqual(model.adapter, "tinyasr_lm")
        self.assertEqual(model.runtime, "tinyasr_lm")
        json_text = " ".join(f.remote for f in model.download_files)
        self.assertIn("lm/", json_text)
        self.assertIn("tinyasr-lm-fusion-hotwords.patch", json_text)

    def test_nava_uses_nava_weights_not_base_whisper(self):
        model = self.registry.get("nava")
        self.assertEqual(model.repo, "Nimruz/Nava-ct2")
        self.assertEqual(model.adapter, "faster_whisper_nt")


if __name__ == "__main__":
    unittest.main()

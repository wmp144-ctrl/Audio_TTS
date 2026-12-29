import os
import tempfile
import unittest
from pathlib import Path

from app.storage.state import ERROR, NOT_INSTALLED, READY, StateStore


class StateTests(unittest.TestCase):
    def test_state_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            store = StateStore(path)
            self.assertEqual(store.status("x"), NOT_INSTALLED)
            store.set("x", status=READY, downloaded=True, test_text="سلام")
            again = StateStore(path)
            self.assertEqual(again.status("x"), READY)
            self.assertTrue(again.get("x")["downloaded"])
            again.set("x", status=ERROR, error="boom")
            self.assertEqual(again.get("x")["error"], "boom")
            again.remove("x")
            self.assertEqual(StateStore(path).status("x"), NOT_INSTALLED)


class SettingsTests(unittest.TestCase):
    def test_settings_defaults_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["PERSIAN_ASR_CONFIG_DIR"] = tmp
            try:
                from app.storage.settings import Settings

                s = Settings()
                self.assertEqual(s.device, "auto")
                self.assertGreaterEqual(s.threads, 1)
                s.update({"device": "cpu", "threads": 3})
                s2 = Settings()
                self.assertEqual(s2.device, "cpu")
                self.assertEqual(s2.threads, 3)
            finally:
                os.environ.pop("PERSIAN_ASR_CONFIG_DIR", None)


if __name__ == "__main__":
    unittest.main()

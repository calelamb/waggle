"""Every example runs with --quick, saves a model that opens, and agrees with C."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from waggle.export import load

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
SAVED = {"01_digits.py": "digits.wgl", "02_next_letter.py": "next_letter.wgl", "03_sine_gru.py": "sine_gru.wgl",
         "04_learning_on_device.py": "learner.wgl",
         "06_fit_to_a_budget.py": "best.wgl"}
AGREE = {"04_learning_on_device.py": "the same learn memory as the Python twin"}


class Examples(unittest.TestCase):
    def run_quick(self, script: str, *extra: str) -> str:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        environment = {**os.environ, "PYTHONPATH": str(ROOT)}
        done = subprocess.run([sys.executable, str(EXAMPLES / script), "--quick", "--out", folder.name, *extra],
                              capture_output=True, text=True, timeout=120, env=environment, cwd=folder.name)
        self.assertEqual(done.returncode, 0, done.stderr[-4000:])
        program = load(Path(folder.name) / SAVED[script])
        self.assertTrue(program.ops)
        if shutil.which("cc"):
            self.assertIn(AGREE.get(script, "the same bytes as the Python interpreter"), done.stdout)
        return done.stdout

    def test_every_numbered_example_is_here(self) -> None:
        self.assertEqual({p.name for p in EXAMPLES.glob("[0-9]*.py")}, set(SAVED))

    def test_digits(self) -> None:
        self.assertIn("accuracy in whole numbers", self.run_quick("01_digits.py"))

    def test_digits_int8(self) -> None:
        self.assertIn("int8 weights", self.run_quick("01_digits.py", "--weights", "int8"))

    def test_next_letter(self) -> None:
        self.assertIn("written from", self.run_quick("02_next_letter.py"))

    def test_sine_gru(self) -> None:
        self.assertIn("mean squared error", self.run_quick("03_sine_gru.py"))

    def test_learning_on_device(self) -> None:
        self.assertIn("accuracy after learning", self.run_quick("04_learning_on_device.py"))

    def test_guarded_learning_on_device(self) -> None:
        self.assertIn("batches of 20 refused", self.run_quick("04_learning_on_device.py", "--guard"))


if __name__ == "__main__":
    unittest.main()

"""The package and the documents: metadata, what gets installed, and that the written snippets work."""
from __future__ import annotations

import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path

import waggle
from waggle import interp
from waggle.export import load
from waggle.runtime import host

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())


def blocks(document: str, language: str) -> list[str]:
    text = (ROOT / "docs" / document).read_text()
    return re.findall(rf"^```{language}\n(.*?)^```$", text, flags=re.M | re.S)


def can_build_wheels() -> bool:
    try:
        version = importlib.metadata.version("setuptools")
        importlib.metadata.version("pip")
    except importlib.metadata.PackageNotFoundError:
        return False
    return int(version.split(".")[0]) >= 77


class Metadata(unittest.TestCase):
    def test_name_version_and_command(self) -> None:
        project = PROJECT["project"]
        self.assertEqual(project["name"], "waggle-ml")
        self.assertEqual(project["version"], waggle.__version__)
        self.assertEqual(project["dependencies"], ["numpy"])
        self.assertEqual(project["scripts"], {"waggle": "waggle.cli:main"})
        self.assertIn("MIT License", (ROOT / "LICENSE").read_text())

    def test_the_runtime_is_part_of_the_package(self) -> None:
        self.assertTrue(os.path.samefile(host.RUNTIME, ROOT / "runtime"))
        for source in (*host.SOURCES, host.RUNTIME / "waggle.h"):
            self.assertTrue(source.is_file(), source)

    @unittest.skipUnless(can_build_wheels(), "needs pip and setuptools 77 or newer")
    def test_the_wheel_holds_the_c_sources(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            shutil.copytree(ROOT, source, symlinks=True,
                            ignore=shutil.ignore_patterns(".git", ".claude", ".venv", "build", "*.egg-info"))
            done = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                                   "-w", folder, str(source)], capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr[-4000:])
            names = set(zipfile.ZipFile(next(Path(folder).glob("*.whl"))).namelist())
        wanted = [f"waggle/runtime/{p.name}" for p in (ROOT / "runtime").iterdir() if p.suffix in (".c", ".h", ".py")]
        self.assertEqual([n for n in (*wanted, "waggle/cli.py", "waggle/__main__.py") if n not in names], [])


class Documents(unittest.TestCase):
    """The snippets of getting-started.md and the C program of c-runtime.md, as written there."""

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        script = cls.folder / "tour.py"
        snippets = blocks("getting-started.md", "python")
        if shutil.which("cc") is None:
            snippets = snippets[:1]
        script.write_text("\n".join(snippets))
        cls.done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=200,
                                  cwd=folder.name, env={**os.environ, "PYTHONPATH": str(ROOT)})

    def test_the_tour_runs(self) -> None:
        self.assertEqual(self.done.returncode, 0, self.done.stderr[-4000:])
        self.assertRegex(self.done.stdout, r"0\.\d{3} of the test digits")
        if shutil.which("cc"):
            said = re.search(r"C says (\d) and Python says (\d)", self.done.stdout)
            self.assertEqual(said.group(1), said.group(2))

    @unittest.skipUnless(shutil.which("cc"), "needs a C compiler")
    def test_the_c_program_gives_the_interpreters_bytes(self) -> None:
        (program_c,) = [b for b in blocks("c-runtime.md", "c") if "int main" in b]
        source = self.folder / "run.c"
        source.write_text(program_c)
        binary = host.compile_c([source, *host.SOURCES], self.folder / "run", ("-O2",))
        program = load(self.folder / "digits.wgl")
        size = program.tensors[program.inputs[0]].nbytes
        inputs = bytes((7 * i) % 128 for i in range(2 * size))
        done = subprocess.run([str(binary), str(self.folder / "digits.wgl")], input=inputs,
                              capture_output=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        machine, expected = interp.Interpreter(program), []
        for start in (0, size):
            machine.run([v for v in inputs[start:start + size]])
            expected.append(list(machine.tensor_bytes(program.outputs[0])))
        self.assertEqual([[int(n) for n in line.split()] for line in done.stdout.decode().splitlines()], expected)


if __name__ == "__main__":
    unittest.main()

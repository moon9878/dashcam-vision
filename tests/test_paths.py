import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dashcam_cv import paths


class DataRootTests(unittest.TestCase):
    def test_explicit_data_root_wins_and_sets_input_output(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {paths.ENV_DATA_ROOT: tmp}, clear=False):
            os.environ.pop(paths.ENV_INPUT, None)
            os.environ.pop(paths.ENV_OUTPUT, None)
            root = Path(tmp).resolve()
            self.assertEqual(paths.data_root(), root)
            self.assertEqual(paths.input_dir(), root / "input")
            self.assertEqual(paths.output_dir(), root / "output")
            self.assertEqual(paths.samples_dir(), root / "input" / "web_samples")
            self.assertEqual(paths.default_dataset(), root / "output" / "evaluation_40")
            self.assertIn(paths.ENV_DATA_ROOT, paths.describe()["source"])

    def test_input_and_output_can_be_overridden_separately(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, tempfile.TemporaryDirectory() as c:
            env = {paths.ENV_DATA_ROOT: a, paths.ENV_INPUT: b, paths.ENV_OUTPUT: c}
            with patch.dict(os.environ, env, clear=False):
                self.assertEqual(paths.input_dir(), Path(b).resolve())
                self.assertEqual(paths.output_dir(), Path(c).resolve())

    def test_worktree_resolves_to_main_checkouts_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            main = Path(tmp) / "main"
            wt = main / ".worktrees" / "enhancement"
            (main / ".git" / "worktrees" / "enhancement").mkdir(parents=True)
            wt.mkdir(parents=True)
            (wt / ".git").write_text(f"gitdir: {main / '.git' / 'worktrees' / 'enhancement'}\n", encoding="utf-8")
            self.assertEqual(paths.main_checkout_root(wt), main.resolve())
            self.assertEqual(paths.main_checkout_root(main), main.resolve())  # a normal checkout resolves to itself

    def test_plain_folder_resolves_to_itself(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(paths.main_checkout_root(Path(tmp)), Path(tmp).resolve())

    def test_nothing_is_created_by_resolving_paths(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {paths.ENV_DATA_ROOT: str(Path(tmp) / "nope")}, clear=False):
            paths.describe()
            paths.samples_dir()
            self.assertFalse((Path(tmp) / "nope").exists())


if __name__ == "__main__":
    unittest.main()

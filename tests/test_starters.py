"""回归测试只运行参考解和受控样例，保留学员草稿的独立性。"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from starters import checks, grade, reference


class ReferenceSolutions(checks.Cases):
    api = reference


class Grader(unittest.TestCase):
    def test_every_exercise_has_a_case(self):
        files = (ROOT / "starters").glob("*_starter.py")
        self.assertEqual({p.name.removesuffix("_starter.py") for p in files}, set(grade.TASKS))

    def test_all_references(self):
        log = StringIO()
        with redirect_stdout(log):
            self.assertEqual(grade.main(["--reference"]), 0)
        self.assertIn(f"{len(grade.TASKS)}/{len(grade.TASKS)}", log.getvalue())

    def test_single_exercise_diagnostics(self):
        def blank(*args):
            raise NotImplementedError("试着跳过两项")

        for api, message in [(SimpleNamespace(replace=blank), "待填写"),
                             (SimpleNamespace(replace=lambda *args: []), "未通过"),
                             (SimpleNamespace(), "运行出错")]:
            log = StringIO()
            with patch.object(grade, "import_module", return_value=api) as loader:
                with redirect_stdout(log):
                    self.assertEqual(grade.main(["bpe"]), 1)
                loader.assert_called_once_with("starters.bpe_starter")
            self.assertIn(message, log.getvalue())
            self.assertIn("0/1", log.getvalue())

"""Exercise every published command for the six standard-library case studies."""
from pathlib import Path
import re
import shlex
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PublishedExamples(unittest.TestCase):
    def test_offline_examples(self):
        for topic in ("sm", "context", "kv", "decode", "microscale", "rollout"):
            md = (ROOT / "docs" / f"{topic}.md").read_text(encoding="utf-8")
            script = f"labs/{topic}.py"
            commands = []
            for block in re.findall(r"^```bash\n(.*?)^```", md, re.S | re.M):
                for line in block.splitlines():
                    words = shlex.split(line, comments=True)
                    if words[:2] == ["python3", script]:
                        commands.append(words[2:])
            self.assertIn([], commands, topic)
            self.assertTrue(any(commands), topic)
            for args in commands:
                with self.subTest(topic=topic, args=args):
                    proc = subprocess.run(
                        [sys.executable, "-B", "-S", script, *args], cwd=ROOT,
                        capture_output=True, timeout=15, text=True)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertTrue(proc.stdout.strip())

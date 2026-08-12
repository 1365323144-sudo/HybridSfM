import sys
import unittest
from pathlib import Path

from scripts.run_3dgs import build_commands


class Run3DGSTest(unittest.TestCase):
    def test_builds_train_render_and_metrics_commands(self) -> None:
        commands = build_commands(
            python=sys.executable,
            gs_repo=Path("/tmp/gaussian-splatting"),
            source_dir=Path("/tmp/scene"),
            output_dir=Path("/tmp/model"),
            iterations=123,
            resolution=-1,
            data_device="cuda",
        )

        self.assertEqual(len(commands), 3)
        self.assertIn("--eval", commands[0])
        self.assertIn("--iterations", commands[0])
        self.assertIn("123", commands[0])
        self.assertEqual(commands[1][1], "render.py")
        self.assertEqual(commands[2][1], "metrics.py")


if __name__ == "__main__":
    unittest.main()

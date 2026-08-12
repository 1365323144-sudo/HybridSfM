import tempfile
import unittest
from pathlib import Path

from scripts.prepare_3dgs import prepare_3dgs_dataset


class Prepare3DGSTest(unittest.TestCase):
    def test_stages_sparse_model_and_registered_images(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            text = root / "model_text"
            image_root = root / "source"
            model.mkdir()
            text.mkdir()
            image_root.mkdir()
            for name in ("cameras.bin", "images.bin", "points3D.bin"):
                (model / name).write_bytes(name.encode())
            for name in ("view0.png", "view1.png"):
                (image_root / name).write_bytes(b"image")
            (text / "images.txt").write_text(
                "# header\n"
                "1 1 0 0 0 0 0 0 1 view0.png\n"
                "0 0 -1\n"
                "2 1 0 0 0 0 0 0 1 view1.png\n"
                "0 0 -1\n",
                encoding="utf-8",
            )

            output = prepare_3dgs_dataset(
                model_dir=model,
                model_text=text,
                image_root=image_root,
                output_dir=root / "scene",
            )

            self.assertTrue((output / "sparse/0/cameras.bin").is_file())
            self.assertTrue((output / "sparse/0/points3D.bin").is_file())
            self.assertTrue((output / "images/view0.png").is_file())
            self.assertTrue((output / "images/view1.png").is_file())


if __name__ == "__main__":
    unittest.main()

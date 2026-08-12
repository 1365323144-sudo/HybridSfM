import tempfile
import unittest
from pathlib import Path

from hybridsfm.datasets import load_dataset_manifest


class DatasetManifestTest(unittest.TestCase):
    def test_manifest_resolves_paths_and_keeps_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_a = root / "view.001.ppm"
            image_b = root / "view.000.ppm"
            camera_a = root / "view.001.ppm.camera"
            camera_b = root / "view.000.ppm.camera"
            for path in (image_a, image_b, camera_a, camera_b):
                path.write_bytes(b"test")
            manifest = root / "dataset.yaml"
            manifest.write_text(
                "name: toy\nimages: [view.001.ppm, view.000.ppm]\n"
                "cameras: [view.001.ppm.camera, view.000.ppm.camera]\n",
                encoding="utf-8",
            )

            spec = load_dataset_manifest(manifest)

            self.assertEqual(spec.name, "toy")
            self.assertEqual(spec.images, (image_a, image_b))
            self.assertEqual(spec.cameras, (camera_a, camera_b))

    def test_manifest_supports_glob_and_inferred_cameras(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("view.002.ppm", "view.000.ppm"):
                (root / name).write_bytes(b"test")
                (root / f"{name}.camera").write_bytes(b"test")
            manifest = root / "dataset.yaml"
            manifest.write_text("image_glob: '*.ppm'\n", encoding="utf-8")

            spec = load_dataset_manifest(manifest)

            self.assertEqual(
                [path.name for path in spec.images], ["view.000.ppm", "view.002.ppm"]
            )
            self.assertTrue(all(path.suffix == ".camera" for path in spec.cameras))

    def test_manifest_rejects_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "dataset.yaml"
            manifest.write_text(
                "images: [missing.000.ppm, missing.001.ppm]\n"
                "cameras: [missing.000.ppm.camera, missing.001.ppm.camera]\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(FileNotFoundError, "missing file"):
                load_dataset_manifest(manifest)


if __name__ == "__main__":
    unittest.main()

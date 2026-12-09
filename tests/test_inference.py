from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from PIL import Image

TORCH_AVAILABLE = (
    importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
)


@unittest.skipUnless(TORCH_AVAILABLE, "torch and torchvision are required for inference tests")
class TestInference(unittest.TestCase):
    def test_missing_checkpoint_raises_model_load_error(self) -> None:
        from src.inference import ModelLoadError, load_model

        with self.assertRaises(ModelLoadError):
            load_model(Path("/nonexistent/model.pth"))

    def test_lfs_pointer_raises_actionable_error(self) -> None:
        from src.inference import ModelLoadError, load_model

        with tempfile.TemporaryDirectory() as tmp_dir:
            pointer = Path(tmp_dir) / "model.pth"
            pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n")
            with self.assertRaises(ModelLoadError) as ctx:
                load_model(pointer)
            self.assertIn("git lfs pull", str(ctx.exception))

    def test_rgba_image_converts_to_rgb_and_predicts_top_k(self) -> None:
        import torch

        from src.classes import NUM_CLASSES
        from src.inference import predict_top_k, preprocess_image

        rgba_image = Image.new("RGBA", (300, 300), (255, 0, 0, 128))
        tensor = preprocess_image(rgba_image)
        self.assertEqual(tuple(tensor.shape), (1, 3, 224, 224))

        class _DummyModel(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                logits = torch.zeros((x.shape[0], NUM_CLASSES), dtype=torch.float32)
                logits[:, 45] = 10.0  # FateZero -> Fate/Zero
                logits[:, 10] = 5.0   # Attack on Titan
                return logits

        results = predict_top_k(rgba_image, model=_DummyModel(), device=torch.device("cpu"), top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].class_index, 45)
        self.assertEqual(results[0].raw_label, "FateZero")
        self.assertEqual(results[0].label, "Fate/Zero")
        self.assertGreater(results[0].confidence, results[1].confidence)
        self.assertEqual(results[1].class_index, 10)


if __name__ == "__main__":
    unittest.main()

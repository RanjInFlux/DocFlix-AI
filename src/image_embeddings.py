
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .config import IMAGE_MODEL_NAME, IMAGE_BATCH_SIZE


class CLIPImageEmbedder:

    def __init__(self):

        print(f"Loading CLIP model: {IMAGE_MODEL_NAME}")

        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Using device:", self.device)

        self.model = CLIPModel.from_pretrained(
            IMAGE_MODEL_NAME
        ).to(self.device)

        self.processor = CLIPProcessor.from_pretrained(
            IMAGE_MODEL_NAME
        )

        self.model.eval()

        print("CLIP model loaded successfully.")

    @staticmethod
    def _extract_features(outputs):

        # Support both tensor and model-output formats.
        if isinstance(outputs, torch.Tensor):
            return outputs

        if hasattr(outputs, "pooler_output"):
            return outputs.pooler_output

        raise TypeError(
            "Unsupported CLIP feature output format."
        )

    def embed_images(self, images):

        if not images:
            return np.empty((0, 512), dtype=np.float32)

        all_embeddings = []

        for start in range(
            0, len(images), IMAGE_BATCH_SIZE
        ):

            batch = images[
                start:start + IMAGE_BATCH_SIZE
            ]

            pil_images = []

            for image_info in batch:

                image_path = Path(
                    image_info["image_path"]
                )

                with Image.open(image_path) as image:
                    pil_images.append(
                        image.convert("RGB")
                    )

            inputs = self.processor(
                images=pil_images,
                return_tensors="pt"
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            with torch.inference_mode():

                outputs = self.model.get_image_features(
                    **inputs
                )

                features = self._extract_features(outputs)

                features = F.normalize(
                    features.float(),
                    p=2,
                    dim=1
                )

            all_embeddings.append(
                features.cpu().numpy().astype(np.float32)
            )

            print(
                f"Image embeddings: "
                f"{min(start + IMAGE_BATCH_SIZE, len(images))}"
                f"/{len(images)}"
            )

        return np.vstack(all_embeddings)

    def embed_query(self, query):

        inputs = self.processor(
            text=[query],
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = self.model.get_text_features(
                **inputs
            )

            features = self._extract_features(outputs)

            features = F.normalize(
                features.float(),
                p=2,
                dim=1
            )

        return features.cpu().numpy().astype(np.float32)


import json
import os
import tempfile

from pathlib import Path

import faiss
import numpy as np

from .config import (
    TEXT_EMBEDDING_DIM,
    IMAGE_EMBEDDING_DIM,
    CACHE_DIR
)


def create_faiss_index(
    vectors: np.ndarray,
    expected_dim: int
):
    """
    Create a cosine-similarity FAISS index
    using normalized vectors and inner product.
    """

    vectors = np.asarray(
        vectors,
        dtype=np.float32
    ).copy()

    if vectors.ndim != 2:
        raise ValueError("Vectors must be a 2D array.")

    if vectors.shape[1] != expected_dim:
        raise ValueError(
            f"Expected dimension {expected_dim}, "
            f"got {vectors.shape[1]}"
        )

    if not np.isfinite(vectors).all():
        raise ValueError("Vectors contain NaN or infinity.")

    index = faiss.IndexFlatIP(expected_dim)

    if len(vectors) == 0:
        return index

    norms = np.linalg.norm(vectors, axis=1)

    if np.any(norms == 0):
        raise ValueError("Zero-length embedding detected.")

    faiss.normalize_L2(vectors)

    index.add(
        np.ascontiguousarray(vectors)
    )

    return index


def validate_alignment(
    index,
    metadata,
    name
):
    if index.ntotal != len(metadata):
        raise ValueError(
            f"{name} index and metadata mismatch: "
            f"{index.ntotal} vectors vs "
            f"{len(metadata)} metadata records."
        )


def _atomic_json_save(data, filepath):

    filepath = Path(filepath)
    filepath.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = filepath.with_name(
        filepath.name + ".tmp"
    )

    with open(
        temp_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )

    os.replace(temp_path, filepath)


def _atomic_index_save(index, filepath):

    filepath = Path(filepath)
    filepath.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = filepath.with_name(
        filepath.name + ".tmp"
    )

    faiss.write_index(
        index,
        str(temp_path)
    )

    os.replace(temp_path, filepath)


def save_vector_store(
    text_index,
    image_index,
    text_metadata,
    image_metadata,
    cache_dir=None
):
    """
    Save V2 indexes and their metadata.
    """

    cache_path = Path(
        cache_dir if cache_dir is not None else CACHE_DIR
    )

    cache_path.mkdir(
        parents=True,
        exist_ok=True
    )

    validate_alignment(
        text_index,
        text_metadata,
        "Text"
    )

    validate_alignment(
        image_index,
        image_metadata,
        "Image"
    )

    _atomic_index_save(
        text_index,
        cache_path / "text_index.faiss"
    )

    _atomic_index_save(
        image_index,
        cache_path / "image_index.faiss"
    )

    _atomic_json_save(
        text_metadata,
        cache_path / "text_metadata.json"
    )

    _atomic_json_save(
        image_metadata,
        cache_path / "image_metadata.json"
    )

    print(f"V2 vector store saved: {cache_path}")


def load_vector_store(cache_dir=None):

    """
    Load V2 indexes and metadata.
    """

    cache_path = Path(
        cache_dir if cache_dir is not None else CACHE_DIR
    )

    required_files = [
        "text_index.faiss",
        "image_index.faiss",
        "text_metadata.json",
        "image_metadata.json"
    ]

    for filename in required_files:

        filepath = cache_path / filename

        if not filepath.exists():
            raise FileNotFoundError(
                f"Missing cache file: {filepath}"
            )

    text_index = faiss.read_index(
        str(cache_path / "text_index.faiss")
    )

    image_index = faiss.read_index(
        str(cache_path / "image_index.faiss")
    )

    with open(
        cache_path / "text_metadata.json",
        encoding="utf-8"
    ) as file:

        text_metadata = json.load(file)

    with open(
        cache_path / "image_metadata.json",
        encoding="utf-8"
    ) as file:

        image_metadata = json.load(file)

    if text_index.d != TEXT_EMBEDDING_DIM:
        raise ValueError("Invalid text index dimension.")

    if image_index.d != IMAGE_EMBEDDING_DIM:
        raise ValueError("Invalid image index dimension.")

    validate_alignment(
        text_index,
        text_metadata,
        "Text"
    )

    validate_alignment(
        image_index,
        image_metadata,
        "Image"
    )

    print(f"V2 vector store loaded: {cache_path}")

    return (
        text_index,
        image_index,
        text_metadata,
        image_metadata
    )


if __name__ == "__main__":

    print("Testing V2 FAISS vector store...")

    rng = np.random.default_rng(42)

    text_vectors = rng.random(
        (5, TEXT_EMBEDDING_DIM)
    ).astype("float32")

    image_vectors = rng.random(
        (3, IMAGE_EMBEDDING_DIM)
    ).astype("float32")

    text_metadata = [
        {"chunk_id": f"chunk_{i}"}
        for i in range(5)
    ]

    image_metadata = [
        {"image_id": f"image_{i}"}
        for i in range(3)
    ]

    text_index = create_faiss_index(
        text_vectors,
        TEXT_EMBEDDING_DIM
    )

    image_index = create_faiss_index(
        image_vectors,
        IMAGE_EMBEDDING_DIM
    )

    print("Text index size:", text_index.ntotal)
    print("Image index size:", image_index.ntotal)

    # Use a temporary directory for testing.
    with tempfile.TemporaryDirectory() as temp_dir:

        save_vector_store(
            text_index,
            image_index,
            text_metadata,
            image_metadata,
            cache_dir=temp_dir
        )

        (
            loaded_text,
            loaded_image,
            loaded_text_metadata,
            loaded_image_metadata
        ) = load_vector_store(temp_dir)

        assert loaded_text.ntotal == 5
        assert loaded_image.ntotal == 3

        assert len(loaded_text_metadata) == 5
        assert len(loaded_image_metadata) == 3

    print("\nAll V2 vector store tests passed.")

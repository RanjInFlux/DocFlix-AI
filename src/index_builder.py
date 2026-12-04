import sys
import hashlib
import json
import time
import shutil

from pathlib import Path


# --------------------------------------------------
# PROJECT PATH SETUP
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# --------------------------------------------------
# V1 PDF PARSING AND CHUNKING
# --------------------------------------------------

from src.pdf_parser import extract_text_per_page
from src.text_chunker import build_text_chunks


# --------------------------------------------------
# V2 IMPORTS
# --------------------------------------------------

from .config import (
    CACHE_DIR,
    SCHEMA_VERSION,
    V2_VERSION,
    TEXT_MODEL_NAME,
    IMAGE_MODEL_NAME,
    TEXT_EMBEDDING_DIM,
    IMAGE_EMBEDDING_DIM
)

from .text_embeddings import BGETextEmbedder
from .image_embeddings import CLIPImageEmbedder
from .image_extractor import extract_unique_images

from .vector_store import (
    create_faiss_index,
    save_vector_store
)

from .bm25_retriever import (
    BM25Retriever,
    save_bm25
)


# --------------------------------------------------
# SHA256 CALCULATION
# --------------------------------------------------

def calculate_sha256(filepath):
    """Calculate SHA256 hash of a PDF file."""

    sha256 = hashlib.sha256()

    with open(filepath, "rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


# --------------------------------------------------
# MANIFEST HELPERS
# --------------------------------------------------

def save_manifest(manifest, cache_path):
    """Save manifest atomically."""

    manifest_path = cache_path / "manifest.json"
    temp_path = cache_path / "manifest.json.tmp"

    with open(
        temp_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=2
        )

    temp_path.replace(manifest_path)


def is_index_complete(cache_path, pdf_hash):
    """Check whether a complete index already exists."""

    required_files = [
        "text_index.faiss",
        "image_index.faiss",
        "text_metadata.json",
        "image_metadata.json",
        "bm25.pkl",
        "manifest.json"
    ]

    if not all(
        (cache_path / filename).exists()
        for filename in required_files
    ):
        return False

    try:
        with open(
            cache_path / "manifest.json",
            encoding="utf-8"
        ) as file:
            manifest = json.load(file)

        return (
            manifest.get("pdf_sha256") == pdf_hash
            and manifest.get("status") == "multimodal_indexed"
        )

    except (OSError, json.JSONDecodeError):
        return False


# --------------------------------------------------
# MAIN DYNAMIC INDEX BUILDER
# --------------------------------------------------

def build_index(pdf_path, force_rebuild=False):
    """
    Build a multimodal V2 index for any PDF.

    Parameters
    ----------
    pdf_path : str or Path
        Path to the PDF file.

    force_rebuild : bool
        Rebuild the index even if a valid cached index exists.

    Returns
    -------
    dict
        Index information, cache path and manifest.
    """

    start_time = time.time()

    pdf_path = Path(pdf_path).expanduser().resolve()

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if not pdf_path.is_file():
        raise ValueError(
            f"Provided path is not a file: {pdf_path}"
        )

    is_docx = pdf_path.suffix.lower() == ".docx"
    if pdf_path.suffix.lower() not in {".pdf", ".docx"}:
        raise ValueError(
            "Only PDF and DOCX files are supported."
        )

    print("\nV2 MULTIMODAL INDEX BUILD")
    print("=" * 60)

    # --------------------------------------------------
    # 1. HASH AND CACHE
    # --------------------------------------------------

    print("\n[1/9] Calculating document hash...")

    pdf_hash = calculate_sha256(pdf_path)

    cache_path = CACHE_DIR / pdf_hash
    image_dir = cache_path / "images"

    print("PDF:", pdf_path.name)
    print("SHA256:", pdf_hash)
    print("Cache:", cache_path)

    # Reuse an already completed index.
    if (
        not force_rebuild
        and is_index_complete(cache_path, pdf_hash)
    ):
        print("\nExisting complete index found.")
        print("Skipping index generation.")

        with open(
            cache_path / "manifest.json",
            encoding="utf-8"
        ) as file:
            manifest = json.load(file)

        return {
            "status": "cached",
            "pdf_hash": pdf_hash,
            "pdf_name": pdf_path.name,
            "cache_path": cache_path,
            "manifest": manifest
        }

    # Remove incomplete cache or rebuild when requested.
    if cache_path.exists():
        print("\nRemoving incomplete/old cache...")
        shutil.rmtree(cache_path)

    cache_path.mkdir(
        parents=True,
        exist_ok=True
    )

    image_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save an initial manifest so incomplete builds
    # are never mistaken for completed indexes.
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "v2_version": V2_VERSION,
        "pdf_name": pdf_path.name,
        "pdf_sha256": pdf_hash,
        "status": "building",
        "created_at": time.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    }

    save_manifest(manifest, cache_path)

    try:

        # --------------------------------------------------
        # 2. EXTRACT PDF TEXT
        # --------------------------------------------------

        print("\n[2/9] Extracting document text...")

        if is_docx:
            from .docx_extractor import extract_docx_chunks
            text_metadata, block_count = extract_docx_chunks(pdf_path)
            pages = range(block_count)
            if not text_metadata:
                raise ValueError("No extractable DOCX body text found.")
            texts = [item['text'] for item in text_metadata]
        else:
            pages = extract_text_per_page(
                str(pdf_path)
            )

            if not pages:
                raise ValueError(
                    "No pages could be extracted from PDF."
                )

            print("Total pages:", len(pages))

            # --------------------------------------------------
            # 3. BUILD TEXT CHUNKS
            # --------------------------------------------------

            print("\n[3/9] Building text chunks...")

            chunks = build_text_chunks(pages)

            if not chunks:
                raise ValueError(
                    "No extractable text found in PDF. "
                    "Scanned/image-only PDFs need OCR support."
                )

            texts = [
                chunk.text
                for chunk in chunks
            ]

            text_metadata = [
                {
                    "chunk_id": chunk.chunk_id,
                    "page_number": chunk.page_number,
                    "content_type": chunk.content_type,
                    "text": chunk.text
                }
                for chunk in chunks
            ]

        print("Total text chunks:", len(text_metadata))

        # --------------------------------------------------
        # 4. BGE TEXT EMBEDDINGS
        # --------------------------------------------------

        print("\n[4/9] Loading BGE text model...")

        text_embedder = BGETextEmbedder()

        print("Generating text embeddings...")

        text_vectors = text_embedder.embed_documents(
            texts
        )

        if text_vectors.shape != (
            len(text_metadata),
            TEXT_EMBEDDING_DIM
        ):
            raise ValueError(
                "Text embedding and metadata alignment failed."
            )

        print("Text embedding shape:", text_vectors.shape)

        # --------------------------------------------------
        # 5. TEXT FAISS INDEX
        # --------------------------------------------------

        print("\n[5/9] Creating text FAISS index...")

        text_index = create_faiss_index(
            text_vectors,
            TEXT_EMBEDDING_DIM
        )

        print("Text index vectors:", text_index.ntotal)

        # --------------------------------------------------
        # 6. EXTRACT UNIQUE IMAGES
        # --------------------------------------------------

        print("\n[6/9] Extracting unique PDF images...")

        image_metadata = [] if is_docx else extract_unique_images(
            pdf_path,
            image_dir
        )

        print("Unique images:", len(image_metadata))

        # --------------------------------------------------
        # 7. CLIP IMAGE EMBEDDINGS
        # --------------------------------------------------

        if image_metadata:

            print("\nLoading CLIP image model...")

            image_embedder = CLIPImageEmbedder()

            print("Generating image embeddings...")

            image_vectors = image_embedder.embed_images(
                image_metadata
            )

            if image_vectors.shape != (
                len(image_metadata),
                IMAGE_EMBEDDING_DIM
            ):
                raise ValueError(
                    "Image embedding and metadata alignment failed."
                )

        else:
            # A PDF without extractable images is still valid.
            print(
                "No eligible images found. "
                "Creating an empty image index."
            )

            import numpy as np

            image_vectors = np.empty(
                (0, IMAGE_EMBEDDING_DIM),
                dtype=np.float32
            )

        print("Image embedding shape:", image_vectors.shape)

        # --------------------------------------------------
        # 8. IMAGE FAISS + SAVE VECTOR STORES
        # --------------------------------------------------

        print("\n[8/9] Creating image FAISS index...")

        image_index = create_faiss_index(
            image_vectors,
            IMAGE_EMBEDDING_DIM
        )

        print("Image index vectors:", image_index.ntotal)

        print("Saving vector stores...")

        save_vector_store(
            text_index,
            image_index,
            text_metadata,
            image_metadata,
            cache_dir=cache_path
        )

        # --------------------------------------------------
        # 9. BUILD BM25 INDEX
        # --------------------------------------------------

        print("\n[9/9] Building BM25 index...")

        bm25_retriever = BM25Retriever(
            text_metadata
        )

        save_bm25(
            bm25_retriever,
            cache_path / "bm25.pkl"
        )

        # --------------------------------------------------
        # FINAL MANIFEST
        # --------------------------------------------------

        elapsed = time.time() - start_time

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "v2_version": V2_VERSION,

            "pdf_name": pdf_path.name,
            "pdf_sha256": pdf_hash,

            "text_model": TEXT_MODEL_NAME,
            "image_model": IMAGE_MODEL_NAME,

            "text_embedding_dimension": TEXT_EMBEDDING_DIM,
            "image_embedding_dimension": IMAGE_EMBEDDING_DIM,

            "total_pages": len(pages) if not is_docx else None,
            "total_blocks": len(pages) if is_docx else None,
            "document_format": pdf_path.suffix.lower(),

            "text_chunks": len(text_metadata),
            "unique_images": len(image_metadata),

            "text_index_count": text_index.ntotal,
            "image_index_count": image_index.ntotal,

            "bm25_document_count": len(text_metadata),

            "build_time_seconds": round(elapsed, 2),

            "status": "multimodal_indexed",

            "created_at": time.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }

        save_manifest(manifest, cache_path)

        # --------------------------------------------------
        # SUMMARY
        # --------------------------------------------------

        print("\n" + "=" * 60)
        print("V2 MULTIMODAL INDEX BUILD COMPLETED")
        print("=" * 60)

        print("\nPDF:", pdf_path.name)
        print("Pages:", len(pages))

        print("\nTEXT INDEX")
        print("Text chunks:", text_index.ntotal)
        print("Dimensions:", text_index.d)

        print("\nIMAGE INDEX")
        print("Unique images:", image_index.ntotal)
        print("Dimensions:", image_index.d)

        print("\nBM25")
        print("Documents:", len(text_metadata))

        print("\nCACHE")
        print("Location:", cache_path)

        print(f"\nTotal time: {elapsed:.2f} seconds")

        print("\nManifest saved successfully.")

        return {
            "status": "built",
            "pdf_hash": pdf_hash,
            "pdf_name": pdf_path.name,
            "cache_path": cache_path,
            "manifest": manifest
        }

    except Exception as error:

        manifest["status"] = "failed"
        manifest["error"] = str(error)

        try:
            save_manifest(manifest, cache_path)
        except OSError:
            pass

        raise


# --------------------------------------------------
# COMMAND LINE ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Build a V2 index for a PDF or DOCX."
    )

    parser.add_argument(
        "pdf_path",
        help="Path to the PDF or DOCX file to index."
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild the index even if a cached index exists."
    )

    args = parser.parse_args()

    build_index(
        args.pdf_path,
        force_rebuild=args.force
    )
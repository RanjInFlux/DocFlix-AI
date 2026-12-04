
from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
CACHE_DIR = DATA_DIR / "cache_v2"

# V2 model configuration
TEXT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
IMAGE_MODEL_NAME = "openai/clip-vit-base-patch32"

# Embedding configuration
TEXT_EMBEDDING_DIM = 384
IMAGE_EMBEDDING_DIM = 512

TEXT_BATCH_SIZE = 32
IMAGE_BATCH_SIZE = 16

# Chunking configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Retrieval configuration
TEXT_TOP_K = 10
BM25_TOP_K = 10
IMAGE_TOP_K = 15
MAX_IMAGES = 3

# Cache versioning
SCHEMA_VERSION = 1
V2_VERSION = "2.0.0"

# RRF configuration
RRF_K = 60

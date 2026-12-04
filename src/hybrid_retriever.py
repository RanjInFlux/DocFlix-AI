
import numpy as np

from .config import (
    RRF_K,
    TEXT_TOP_K,
    BM25_TOP_K
)


class HybridRetriever:

    def __init__(
        self,
        embedder,
        text_index,
        text_metadata,
        bm25_retriever
    ):

        self.embedder = embedder
        self.text_index = text_index
        self.text_metadata = text_metadata
        self.bm25_retriever = bm25_retriever

        if text_index.ntotal != len(text_metadata):
            raise ValueError(
                "FAISS index and metadata count mismatch."
            )

        self.metadata_by_id = {
            item["chunk_id"]: item
            for item in text_metadata
        }

        if len(self.metadata_by_id) != len(text_metadata):
            raise ValueError(
                "Duplicate chunk_id found in metadata."
            )

    def search(
        self,
        query,
        top_k=TEXT_TOP_K,
        dense_top_k=20,
        bm25_top_k=BM25_TOP_K
    ):

        if not query or not query.strip():
            return []

        # -------------------------
        # 1. Dense retrieval using BGE
        # -------------------------

        query_vector = self.embedder.embed_queries(
            [query]
        )

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32
        )

        dense_scores, dense_ids = self.text_index.search(
            query_vector,
            min(dense_top_k, self.text_index.ntotal)
        )

        dense_results = []

        for rank, (score, idx) in enumerate(
            zip(dense_scores[0], dense_ids[0]),
            start=1
        ):

            if idx == -1:
                continue

            result = self.text_metadata[idx].copy()

            result["dense_rank"] = rank
            result["dense_score"] = float(score)

            dense_results.append(result)

        # -------------------------
        # 2. Keyword retrieval using BM25
        # -------------------------

        bm25_results = self.bm25_retriever.search(
            query,
            top_k=bm25_top_k
        )

        # -------------------------
        # 3. Reciprocal Rank Fusion
        # -------------------------

        fused = {}

        for result in dense_results:

            chunk_id = result["chunk_id"]

            fused[chunk_id] = {
                **result,
                "rrf_score": 0.0,
                "bm25_rank": None,
                "bm25_score": None
            }

            fused[chunk_id]["rrf_score"] += (
                1.0 / (RRF_K + result["dense_rank"])
            )

        for result in bm25_results:

            chunk_id = result["chunk_id"]

            if chunk_id not in self.metadata_by_id:
                continue

            if chunk_id not in fused:

                fused[chunk_id] = {
                    **self.metadata_by_id[chunk_id],
                    "dense_rank": None,
                    "dense_score": None,
                    "rrf_score": 0.0,
                    "bm25_rank": None,
                    "bm25_score": None
                }

            fused[chunk_id]["bm25_rank"] = (
                result["bm25_rank"]
            )

            fused[chunk_id]["bm25_score"] = (
                result["bm25_score"]
            )

            fused[chunk_id]["rrf_score"] += (
                1.0 / (RRF_K + result["bm25_rank"])
            )

        # -------------------------
        # 4. Final ranking
        # -------------------------

        final_results = sorted(
            fused.values(),
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        return final_results[:top_k]


if __name__ == "__main__":

    import faiss

    from .bm25_retriever import BM25Retriever

    class DummyEmbedder:

        def embed_queries(self, queries):

            vectors = np.zeros(
                (len(queries), 384),
                dtype=np.float32
            )

            vectors[:, 0] = 1.0

            return vectors

    documents = [

        {
            "chunk_id": "chunk_1",
            "page_number": 10,
            "text": "Navier Stokes equations describe fluid motion."
        },

        {
            "chunk_id": "chunk_2",
            "page_number": 20,
            "text": "Bernoulli equation relates pressure and velocity."
        },

        {
            "chunk_id": "chunk_3",
            "page_number": 30,
            "text": "Reynolds number determines flow regime."
        }

    ]

    # Synthetic normalized vectors.
    vectors = np.zeros(
        (3, 384),
        dtype=np.float32
    )

    vectors[0, 0] = 1.0
    vectors[1, 1] = 1.0
    vectors[2, 2] = 1.0

    index = faiss.IndexFlatIP(384)
    index.add(vectors)

    bm25 = BM25Retriever(documents)

    retriever = HybridRetriever(
        embedder=DummyEmbedder(),
        text_index=index,
        text_metadata=documents,
        bm25_retriever=bm25
    )

    results = retriever.search(
        "Navier Stokes equations",
        top_k=3
    )

    print("\nHybrid search results:")

    for result in results:

        print(
            result["chunk_id"],
            "| Page:",
            result["page_number"],
            "| Dense rank:",
            result["dense_rank"],
            "| BM25 rank:",
            result["bm25_rank"],
            "| RRF:",
            round(result["rrf_score"], 5)
        )

    assert results[0]["chunk_id"] == "chunk_1"

    assert results[0]["dense_rank"] == 1
    assert results[0]["bm25_rank"] == 1

    print("\nHybrid retrieval test passed.")

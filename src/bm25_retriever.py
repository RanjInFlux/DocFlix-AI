
import re
import json
import pickle

from pathlib import Path
from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self, documents):

        if not documents:
            raise ValueError(
                "BM25 requires at least one document."
            )

        self.documents = documents

        self.tokenized_corpus = [
            self.tokenize(doc["text"])
            for doc in documents
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_corpus
        )

        print(
            f"BM25 initialized with "
            f"{len(documents)} documents."
        )

    @staticmethod
    def tokenize(text):

        text = text.lower()

        # Preserve technical terms and numbers.
        tokens = re.findall(
            r"[a-z0-9]+(?:[-'][a-z0-9]+)*",
            text
        )

        return tokens

    def search(self, query, top_k=10):

        if not query.strip():
            return []

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(
            query_tokens
        )

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        
        results = []

        for idx in ranked_indices:

            # Ignore documents with no keyword match.
            if scores[idx] <= 0:
                continue

            result = self.documents[idx].copy()

            result["bm25_score"] = float(
                scores[idx]
            )

            result["bm25_rank"] = len(results) + 1

            results.append(result)

            if len(results) >= top_k:
                break

        return results



def save_bm25(retriever, filepath):

    filepath = Path(filepath)
    filepath.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(filepath, "wb") as file:

        pickle.dump(
            retriever,
            file
        )

    print(f"BM25 index saved: {filepath}")


def load_bm25(filepath):

    with open(filepath, "rb") as file:

        retriever = pickle.load(file)

    print(f"BM25 index loaded: {filepath}")

    return retriever


if __name__ == "__main__":

    documents = [

        {
            "chunk_id": "chunk_1",
            "page_number": 10,
            "text": (
                "The Navier-Stokes equations "
                "describe fluid motion."
            )
        },

        {
            "chunk_id": "chunk_2",
            "page_number": 20,
            "text": (
                "Bernoulli equation relates "
                "pressure and velocity."
            )
        },

        {
            "chunk_id": "chunk_3",
            "page_number": 30,
            "text": (
                "Reynolds number determines "
                "the flow regime."
            )
        }

    ]

    retriever = BM25Retriever(documents)

    query = "Navier-Stokes equations"

    results = retriever.search(
        query,
        top_k=3
    )

    print("\nSearch results:")

    for result in results:

        print(
            result["chunk_id"],
            "| Page:",
            result["page_number"],
            "| Score:",
            round(result["bm25_score"], 4)
        )

    assert results[0]["chunk_id"] == "chunk_1"

    print("\nBM25 test passed.")

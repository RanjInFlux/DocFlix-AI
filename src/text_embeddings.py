
import numpy as np
import torch

from transformers import AutoTokenizer, AutoModel

from .config import (
    TEXT_MODEL_NAME,
    TEXT_EMBEDDING_DIM,
    TEXT_BATCH_SIZE
)


QUERY_PREFIX = (
    "Represent this sentence for searching "
    "relevant passages: "
)

MAX_TOKEN_LENGTH = 512


class BGETextEmbedder:

    def __init__(self, model_name=TEXT_MODEL_NAME):

        self.model_name = model_name

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Loading BGE model: {model_name}")
        print(f"Using device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModel.from_pretrained(
            model_name
        )

        self.model.to(self.device)
        self.model.eval()

        print("BGE model loaded successfully.")

    def _mean_pooling(self, model_output, attention_mask):

        token_embeddings = model_output.last_hidden_state

        input_mask_expanded = (
            attention_mask
            .unsqueeze(-1)
            .expand(token_embeddings.size())
            .float()
        )

        return token_embeddings[:, 0]

    def _encode(
        self,
        texts,
        batch_size=TEXT_BATCH_SIZE
    ):

        if not texts:
            return np.empty(
                (0, TEXT_EMBEDDING_DIM),
                dtype="float32"
            )

        all_embeddings = []

        for start in range(0, len(texts), batch_size):

            batch = texts[start:start + batch_size]

            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_TOKEN_LENGTH,
                return_tensors="pt"
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            with torch.inference_mode():

                outputs = self.model(**inputs)

                embeddings = self._mean_pooling(
                    outputs,
                    inputs["attention_mask"]
                )

                embeddings = torch.nn.functional.normalize(
                    embeddings,
                    p=2,
                    dim=1
                )

            batch_embeddings = (
                embeddings
                .cpu()
                .numpy()
                .astype("float32")
            )

            all_embeddings.append(batch_embeddings)

            print(
                f"Encoded {min(start + batch_size, len(texts))}"
                f"/{len(texts)} texts"
            )

        result = np.vstack(all_embeddings)

        if result.shape[1] != TEXT_EMBEDDING_DIM:
            raise ValueError(
                f"Expected dimension {TEXT_EMBEDDING_DIM}, "
                f"got {result.shape[1]}"
            )

        return result

    def embed_documents(
        self,
        texts,
        batch_size=TEXT_BATCH_SIZE
    ):

        """
        Generate embeddings for document chunks.
        No query prefix is added.
        """

        return self._encode(
            texts,
            batch_size=batch_size
        )

    def embed_queries(
        self,
        queries,
        batch_size=TEXT_BATCH_SIZE
    ):

        """
        Generate embeddings for user queries.
        BGE retrieval instruction is added.
        """

        prefixed_queries = [
            QUERY_PREFIX + query
            for query in queries
        ]

        return self._encode(
            prefixed_queries,
            batch_size=batch_size
        )


if __name__ == "__main__":

    embedder = BGETextEmbedder()

    sample_documents = [
        "Fluid mechanics deals with the behavior of fluids.",
        "The Navier-Stokes equations describe fluid motion.",
        "Bernoulli's equation relates pressure and velocity."
    ]

    sample_queries = [
        "What are the Navier-Stokes equations?"
    ]

    document_vectors = embedder.embed_documents(
        sample_documents
    )

    query_vectors = embedder.embed_queries(
        sample_queries
    )

    print("\nDocument embeddings:", document_vectors.shape)
    print("Query embeddings:", query_vectors.shape)

    print(
        "Document vector norms:",
        np.linalg.norm(document_vectors, axis=1)
    )

    print(
        "Query vector norm:",
        np.linalg.norm(query_vectors, axis=1)
    )

    print("\nBGE embedding test completed.")

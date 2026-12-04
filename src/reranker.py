"""CPU cross-encoder reranking for V2 retrieval."""
import math

from sentence_transformers import CrossEncoder


class TextReranker:
    def __init__(self):
        self.model = CrossEncoder(
            'cross-encoder/ms-marco-MiniLM-L6-v2',
            device='cpu', max_length=512
        )

    def rerank(self, query, candidates):
        if not candidates:
            return []
        pairs = [(query, item['text']) for item in candidates]
        scores = self.model.predict(pairs, batch_size=8, show_progress_bar=False)
        if len(scores) != len(candidates):
            raise ValueError('Reranker score count mismatch.')
        ranked = []
        for rank, (item, score) in enumerate(zip(candidates, scores), 1):
            score = float(score)
            if not math.isfinite(score):
                raise ValueError('Non-finite reranker score.')
            ranked.append({**item, 'original_rrf_rank': rank, 'reranker_score': score})
        ranked.sort(key=lambda item: item['reranker_score'], reverse=True)
        for rank, item in enumerate(ranked, 1):
            item['reranker_rank'] = rank
        return ranked


"""Document-aware adaptive retrieval for DocFlix AI."""

import hashlib
import re

from pathlib import Path
from time import perf_counter
from collections import defaultdict


# ==================================================
# 1. RETRIEVAL CONFIGURATION
# ==================================================

CANDIDATES_PER_DOCUMENT = 20

DENSE_TOP_K = 100
BM25_TOP_K = 100

SIMPLE_CONTEXT_SIZE = 8
COMPLEX_CONTEXT_SIZE = 12

MAX_CONTEXT_SIZE = 24
MAX_CONTEXT_CHARS = 30000

# Weighted reciprocal rank fusion.
# Cross-encoder ranking remains the primary signal.

FUSION_K = 10

RERANK_WEIGHT = 0.60
HYBRID_WEIGHT = 0.40

# Preserve strong candidates from hybrid retrieval.

HYBRID_PROTECTED_COUNT = 2


# ==================================================
# 2. DOCUMENT MAPPING
# ==================================================

def build_document_map(documents):

    return {
        f"D{index}": document
        for index, document in enumerate(
            documents,
            start=1
        )
    }


# ==================================================
# 3. QUERY CLEANING
# ==================================================

def clean_retrieval_query(query, documents):

    original = str(query).strip()

    cleaned = original

    filenames = set()

    for document in documents:

        filename = str(
            document.get("pdf_name")
            or document.get("filename")
            or ""
        ).strip()

        if not filename:
            continue

        filenames.add(filename)

        stem = Path(filename).stem

        if len(stem) >= 4:
            filenames.add(stem)

    # Remove longer filename variants first.

    for filename in sorted(
        filenames,
        key=len,
        reverse=True
    ):

        pattern = (
            r"(?<!\w)"
            + re.escape(filename)
            + r"(?!\w)"
        )

        cleaned = re.sub(
            pattern,
            " ",
            cleaned,
            flags=re.I
        )

    # Remove common document-reference phrases.

    cleaned = re.sub(
        r"\baccording\s+to\s*[,:\-]?",
        " ",
        cleaned,
        flags=re.I
    )

    cleaned = re.sub(
        r"\b(?:in|from|within|according to)\s+"
        r"(?:the\s+)?"
        r"(?:uploaded|provided|attached|selected)\s+"
        r"(?:document|file|pdf|report|paper)\b",
        " ",
        cleaned,
        flags=re.I
    )

    cleaned = re.sub(
        r"\b(?:in|from|within)\s+"
        r"(?:the\s+)?"
        r"(?:document|file|pdf|report|paper|study)"
        r"\s*$",
        "",
        cleaned,
        flags=re.I
    )

    cleaned = re.sub(
        r"\s+",
        " ",
        cleaned
    ).strip(" ,;:-")

    # Never replace a meaningful query with
    # an empty or excessively short query.

    if len(cleaned.split()) < 2:
        return original

    return cleaned


# ==================================================
# 4. PASSAGE IDENTIFICATION
# ==================================================

def passage_key(item):

    text = str(
        item.get("text", "")
    ).strip()

    normalized = " ".join(
        text.split()
    )

    text_hash = hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()

    return (
        item.get("pdf_hash"),
        item.get("pdf_name"),
        item.get("page_number"),
        text_hash
    )


# ==================================================
# 5. HYBRID RETRIEVAL
# ==================================================

def retrieve_candidates(query, documents):

    candidates = []

    seen = set()

    for document in documents:

        results = document["retriever"].search(
            query,
            top_k=CANDIDATES_PER_DOCUMENT,
            dense_top_k=DENSE_TOP_K,
            bm25_top_k=BM25_TOP_K
        )

        for item in results:

            enriched = dict(item)

            enriched["pdf_name"] = document[
                "pdf_name"
            ]

            enriched["pdf_hash"] = document[
                "pdf_hash"
            ]

            text = str(
                enriched.get("text", "")
            ).strip()

            if not text:
                continue

            key = passage_key(enriched)

            if key in seen:
                continue

            seen.add(key)

            candidates.append(enriched)

    candidates.sort(
        key=lambda item: item.get(
            "rrf_score",
            0.0
        ),
        reverse=True
    )

    for rank, item in enumerate(
        candidates,
        start=1
    ):

        item["hybrid_rank"] = rank

    return candidates


# ==================================================
# 6. HYBRID + CROSS-ENCODER RANK FUSION
# ==================================================

def fuse_rankings(pool, reranked):

    if not pool:
        return []

    if not reranked:

        results = []

        for rank, item in enumerate(
            pool,
            start=1
        ):

            enriched = dict(item)

            enriched["hybrid_rank"] = rank
            enriched["fusion_rank"] = rank

            enriched["fusion_score"] = (
                1.0 / (FUSION_K + rank)
            )

            results.append(enriched)

        return results

    hybrid_rank_map = {
        passage_key(item): rank
        for rank, item in enumerate(
            pool,
            start=1
        )
    }

    fused = []

    for rerank_position, item in enumerate(
        reranked,
        start=1
    ):

        enriched = dict(item)

        key = passage_key(item)

        hybrid_rank = hybrid_rank_map.get(
            key,
            len(pool) + 1
        )

        reranker_rank = rerank_position

        hybrid_component = (
            HYBRID_WEIGHT
            / (FUSION_K + hybrid_rank)
        )

        reranker_component = (
            RERANK_WEIGHT
            / (FUSION_K + reranker_rank)
        )

        enriched["hybrid_rank"] = hybrid_rank

        enriched["reranker_rank"] = (
            reranker_rank
        )

        enriched["fusion_score"] = (
            hybrid_component
            + reranker_component
        )

        fused.append(enriched)

    fused.sort(
        key=lambda item: item[
            "fusion_score"
        ],
        reverse=True
    )

    for rank, item in enumerate(
        fused,
        start=1
    ):

        item["fusion_rank"] = rank

    return fused


# ==================================================
# 7. RETRIEVAL TASK CONSTRUCTION
# ==================================================

def build_retrieval_tasks(plan, documents):

    document_map = build_document_map(
        documents
    )

    all_ids = list(document_map)

    tasks = []
    seen = set()

    coverage = plan.get(
        "coverage",
        "relevant"
    )

    mode = plan.get(
        "mode",
        "simple"
    )

    def add_task(query, document_ids):

        ids = list(dict.fromkeys(
            document_id
            for document_id in document_ids
            if document_id in document_map
        ))

        if not ids:
            ids = all_ids.copy()

        if not ids or not str(query).strip():
            return

        original_query = str(query).strip()

        target_documents = [
            document_map[document_id]
            for document_id in ids
        ]

        cleaned_query = clean_retrieval_query(
            original_query,
            target_documents
        )

        key = (
            " ".join(
                cleaned_query.casefold().split()
            ),
            tuple(sorted(ids))
        )

        if key in seen:
            return

        seen.add(key)

        tasks.append({
            "task_id": f"T{len(tasks) + 1}",
            "query": cleaned_query,
            "original_query": original_query,
            "document_ids": ids
        })

    for item in plan.get("queries", []):

        query = str(
            item.get("query", "")
        ).strip()

        ids = [
            document_id
            for document_id in item.get(
                "document_ids",
                []
            )
            if document_id in document_map
        ]

        if coverage == "all":

            for document_id in ids or all_ids:

                add_task(
                    query,
                    [document_id]
                )

        elif (
            mode == "comparison"
            and len(ids) > 1
        ):

            for document_id in ids:

                add_task(
                    query,
                    [document_id]
                )

        else:

            add_task(
                query,
                ids or all_ids
            )

    # Fallback if no valid retrieval tasks exist.

    if not tasks:

        add_task(
            plan.get(
                "resolved_question",
                ""
            ),
            all_ids
        )

    # Preserve explicit all-document coverage.

    if coverage == "all":

        represented = {
            document_id
            for task in tasks
            for document_id in task[
                "document_ids"
            ]
        }

        for document_id in all_ids:

            if document_id not in represented:

                add_task(
                    plan.get(
                        "resolved_question",
                        ""
                    ),
                    [document_id]
                )

    return tasks, document_map


# ==================================================
# 8. ADAPTIVE CONTEXT SIZE
# ==================================================

def calculate_context_size(plan, task_count):

    mode = plan.get(
        "mode",
        "simple"
    )

    if (
        mode == "simple"
        and task_count == 1
        and plan.get("coverage") != "all"
    ):

        return SIMPLE_CONTEXT_SIZE

    return min(
        MAX_CONTEXT_SIZE,
        max(
            COMPLEX_CONTEXT_SIZE,
            task_count * 3
        )
    )


# ==================================================
# 9. ADAPTIVE CONTEXT SELECTION
# ==================================================

def select_context(
    ranked_groups,
    context_size
):

    selected = []

    selected_keys = set()

    total_chars = 0

    def add_passage(item, reason):

        nonlocal total_chars

        key = passage_key(item)

        if key in selected_keys:
            return False

        if len(selected) >= context_size:
            return False

        text = str(
            item.get("text", "")
        ).strip()

        if not text:
            return False

        text_length = len(text)

        if (
            total_chars + text_length
            > MAX_CONTEXT_CHARS
        ):
            return False

        enriched = dict(item)

        enriched["selection_reason"] = reason

        selected.append(enriched)

        selected_keys.add(key)

        total_chars += text_length

        return True

    # ----------------------------------------------
    # Pass 1:
    # Reserve one high-ranked passage per task.
    # ----------------------------------------------

    for group in ranked_groups:

        for item in group["results"]:

            if passage_key(item) in selected_keys:
                break

            if add_passage(
                item,
                "task_coverage"
            ):
                break

    # ----------------------------------------------
    # Pass 2:
    # Preserve strong original hybrid candidates.
    # ----------------------------------------------

    for protected_rank in range(
        1,
        HYBRID_PROTECTED_COUNT + 1
    ):

        for group in ranked_groups:

            if len(selected) >= context_size:
                break

            protected = next(
                (
                    item
                    for item in group["results"]
                    if item.get("hybrid_rank")
                    == protected_rank
                ),
                None
            )

            if protected is not None:

                add_passage(
                    protected,
                    "hybrid_preservation"
                )

    # ----------------------------------------------
    # Pass 3:
    # Fill remaining context using fused rankings.
    # ----------------------------------------------

    positions = [
        0 for _ in ranked_groups
    ]

    while len(selected) < context_size:

        progress = False

        for index, group in enumerate(
            ranked_groups
        ):

            results = group["results"]

            while positions[index] < len(
                results
            ):

                item = results[
                    positions[index]
                ]

                positions[index] += 1

                if add_passage(
                    item,
                    "fused_ranking"
                ):

                    progress = True

                    break

            if len(selected) >= context_size:
                break

        if not progress:
            break

    return selected, total_chars


# ==================================================
# 10. RETRIEVAL ORCHESTRATION
# ==================================================

def retrieve_with_plan(
    plan,
    documents,
    reranker
):

    started = perf_counter()

    tasks, document_map = (
        build_retrieval_tasks(
            plan,
            documents
        )
    )

    ranked_groups = []

    baseline = []

    candidate_count = 0

    rerank_seconds = 0.0

    task_diagnostics = []

    retrieval_cache = {}

    for task in tasks:

        query = task["query"]

        target_documents = [
            document_map[document_id]
            for document_id in task[
                "document_ids"
            ]
        ]

        cache_key = (
            query,
            tuple(sorted(
                task["document_ids"]
            ))
        )

        if cache_key in retrieval_cache:

            pool, ranked, fused = (
                retrieval_cache[cache_key]
            )

        else:

            pool = retrieve_candidates(
                query,
                target_documents
            )

            candidate_count += len(pool)

            rerank_started = perf_counter()

            ranked = (
                reranker.rerank(
                    query,
                    pool
                )
                if pool
                else []
            )

            rerank_seconds += (
                perf_counter()
                - rerank_started
            )

            fused = fuse_rankings(
                pool,
                ranked
            )

            retrieval_cache[cache_key] = (
                pool,
                ranked,
                fused
            )

        baseline.extend(pool[:5])

        enriched_results = []

        for rank, item in enumerate(
            fused,
            start=1
        ):

            enriched = dict(item)

            enriched["retrieval_task"] = task[
                "task_id"
            ]

            enriched["retrieval_query"] = query

            enriched["task_rank"] = rank

            enriched_results.append(
                enriched
            )

        ranked_groups.append({
            "task_id": task["task_id"],
            "query": query,
            "results": enriched_results
        })

        task_diagnostics.append({

            "task_id": task["task_id"],

            "original_query": task[
                "original_query"
            ],

            "query": query,

            "documents": [
                document["pdf_name"]
                for document in target_documents
            ],

            "candidate_count": len(pool),

            "reranked_count": len(ranked),

            "fused_count": len(fused),

            "hybrid_top_locations": [
                {
                    "document": item.get(
                        "pdf_name"
                    ),
                    "location": (
                        item.get(
                            "page_number",
                            0
                        ) + 1
                    ),
                    "rank": rank
                }
                for rank, item in enumerate(
                    pool[:5],
                    start=1
                )
            ],

            "fused_top_locations": [
                {
                    "document": item.get(
                        "pdf_name"
                    ),
                    "location": (
                        item.get(
                            "page_number",
                            0
                        ) + 1
                    ),
                    "fusion_score": round(
                        item.get(
                            "fusion_score",
                            0.0
                        ),
                        6
                    )
                }
                for item in fused[:5]
            ]
        })

    context_size = calculate_context_size(
        plan,
        len(tasks)
    )

    selected, context_chars = select_context(
        ranked_groups,
        context_size
    )

    # ----------------------------------------------
    # Track retrieval task coverage.
    # This measures passage presence,
    # not semantic answer correctness.
    # ----------------------------------------------

    selected_keys = {
        passage_key(item)
        for item in selected
    }

    uncovered_tasks = []

    for group in ranked_groups:

        covered = any(
            passage_key(item) in selected_keys
            for item in group["results"]
        )

        if not covered:

            uncovered_tasks.append({
                "task_id": group["task_id"],
                "query": group["query"]
            })

    document_coverage = defaultdict(int)

    selection_reasons = defaultdict(int)

    for item in selected:

        document_coverage[
            item["pdf_name"]
        ] += 1

        selection_reasons[
            item.get(
                "selection_reason",
                "unknown"
            )
        ] += 1

    # Preserve existing return keys so app_v2.py
    # does not require changes.

    return {

        "results": selected,

        "baseline": baseline[:10],

        "candidate_count": candidate_count,

        "rerank_seconds": rerank_seconds,

        "retrieval_seconds": (
            perf_counter() - started
        ),

        "context_size": len(selected),

        "context_chars": context_chars,

        "task_count": len(tasks),

        "tasks": task_diagnostics,

        "document_coverage": dict(
            document_coverage
        ),

        "uncovered_tasks": uncovered_tasks,

        "selection_reasons": dict(
            selection_reasons
        ),

        "ranking_method": (
            "weighted_hybrid_cross_encoder_fusion"
        ),

        "ranking_weights": {
            "hybrid": HYBRID_WEIGHT,
            "cross_encoder": RERANK_WEIGHT
        }
    }

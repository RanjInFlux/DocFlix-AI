
import hashlib
import json
import re
import sys

from time import perf_counter
from pathlib import Path

import streamlit as st


# ==================================================
# 1. PROJECT PATHS AND IMPORTS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CACHE_DIR
from src.index_builder import build_index
from src.vector_store import load_vector_store
from src.bm25_retriever import load_bm25
from src.text_embeddings import BGETextEmbedder
from src.hybrid_retriever import HybridRetriever
from src.reranker import TextReranker

from src.llm_pipeline import (
    create_groq_client,
    generate_answer,
    plan_question,
    CITATION_FAILURE
)

from src.query_retriever import (
    retrieve_with_plan
)


UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="DocFlix AI",
    page_icon="📚",
    layout="wide"
)

st.title("DocFlix AI")

st.caption(
    "Your documents. Your AI. | "
    "Source-grounded multi-document conversations"
)


# ==================================================
# 3. CACHED MODELS AND RETRIEVERS
# ==================================================

@st.cache_resource
def get_text_embedder():

    return BGETextEmbedder()


@st.cache_resource
def get_groq_client_cached():

    return create_groq_client()


@st.cache_resource
def get_reranker():

    return TextReranker()


@st.cache_resource
def get_hybrid_retriever(cache_path_string):

    cache_path = Path(cache_path_string)

    (
        text_index,
        _image_index,
        text_metadata,
        _image_metadata
    ) = load_vector_store(cache_path)

    bm25_retriever = load_bm25(
        cache_path / "bm25.pkl"
    )

    return HybridRetriever(
        embedder=get_text_embedder(),
        text_index=text_index,
        text_metadata=text_metadata,
        bm25_retriever=bm25_retriever
    )


# ==================================================
# 4. DOCUMENT UTILITY FUNCTIONS
# ==================================================

def calculate_pdf_hash(file_bytes):

    return hashlib.sha256(
        file_bytes
    ).hexdigest()


def safe_filename(filename):

    filename = Path(filename).name

    filename = re.sub(
        r"[^A-Za-z0-9._-]",
        "_",
        filename
    )

    return filename or "uploaded.pdf"


def save_uploaded_pdf(
    uploaded_file,
    file_bytes,
    pdf_hash
):

    filename = safe_filename(
        uploaded_file.name
    )

    saved_path = (
        UPLOAD_DIR / f"{pdf_hash}_{filename}"
    )

    if not saved_path.exists():

        saved_path.write_bytes(
            file_bytes
        )

    return saved_path


def validate_index(cache_path, pdf_hash):

    required_files = [
        "text_index.faiss",
        "image_index.faiss",
        "text_metadata.json",
        "image_metadata.json",
        "bm25.pkl",
        "manifest.json"
    ]

    missing = [
        name
        for name in required_files
        if not (cache_path / name).is_file()
    ]

    if missing:

        raise ValueError(
            f"Incomplete index. "
            f"Missing files: {missing}"
        )

    with open(
        cache_path / "manifest.json",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    if manifest.get("pdf_sha256") != pdf_hash:

        raise ValueError(
            "Document hash does not match "
            "index manifest."
        )

    if manifest.get("status") != "multimodal_indexed":

        raise ValueError(
            "Index is not marked as complete."
        )

    return manifest


def location_label(filename):

    if Path(filename).suffix.lower() == ".docx":
        return "DOCX block"

    return "PDF page"


# ==================================================
# 5. BUILD LLM CONTEXT
# ==================================================

def build_v2_context(results):

    context = []

    for item in results:

        # Stored locations are zero-based.
        # Displayed locations are one-based.

        page = int(
            item["page_number"]
        ) + 1

        filename = item["pdf_name"]

        context.append({
            "type": "text",
            "page_number": page,
            "source_pdf": filename,
            "text": (
                f"Source document: {filename}\n"
                f"{location_label(filename)}: {page}\n"
                f"Content:\n{item['text']}"
            )
        })

    return context


# ==================================================
# 6. SESSION STATE
# ==================================================

SESSION_DEFAULTS = {
    "documents": [],
    "upload_signature": None,
    "chat_history": [],
    "turn_details": {},
    "edit_index": None,
    "edit_revision": 0
}

for key, value in SESSION_DEFAULTS.items():

    if key not in st.session_state:

        st.session_state[key] = value


def clear_chat():

    st.session_state.chat_history = []

    st.session_state.turn_details = {}

    st.session_state.edit_index = None

    st.session_state.edit_revision += 1


# ==================================================
# 7. DOCUMENT WORKSPACE
# ==================================================

with st.sidebar:

    st.header("Document workspace")

    uploaded_files = st.file_uploader(
        "Upload PDF or DOCX",
        type=["pdf", "docx"],
        accept_multiple_files=True
    )

    uploads = [
        (file, file.getvalue())
        for file in uploaded_files or []
    ]

    signature = tuple(
        (
            calculate_pdf_hash(data),
            file.name
        )
        for file, data in uploads
    )

    # Reset the active workspace when
    # uploaded documents change.

    if signature != st.session_state.upload_signature:

        st.session_state.upload_signature = signature

        st.session_state.documents = []

        clear_chat()

    # Show cache availability before processing.

    for pdf_hash, name in signature:

        try:

            validate_index(
                CACHE_DIR / pdf_hash,
                pdf_hash
            )

            status_label = "Cached index available"

        except (OSError, ValueError, KeyError):

            status_label = "Index required"

        st.write(name)

        st.caption(status_label)

    # Process uploaded documents.

    if st.button(
        "Process documents",
        type="primary",
        disabled=not uploads
    ):

        loaded = []

        progress = st.progress(0)

        status = st.empty()

        try:

            seen_uploads = set()
            used_names = set()

            for i, (
                (file, data),
                (pdf_hash, name)
            ) in enumerate(
                zip(uploads, signature)
            ):

                upload_key = (
                    pdf_hash,
                    name
                )

                # Ignore identical duplicate uploads.

                if upload_key in seen_uploads:

                    progress.progress(
                        (i + 1) / len(uploads)
                    )

                    continue

                seen_uploads.add(upload_key)

                status.info(
                    f"Processing "
                    f"{i + 1}/{len(uploads)}: {name}"
                )

                path = save_uploaded_pdf(
                    file,
                    data,
                    pdf_hash
                )

                # Existing index builder handles
                # persistent cache reuse.

                build_index(path)

                cache = CACHE_DIR / pdf_hash

                manifest = validate_index(
                    cache,
                    pdf_hash
                )

                # Disambiguate different documents
                # uploaded with the same filename.

                display_name = name

                if display_name.casefold() in used_names:

                    original = Path(name)

                    display_name = (
                        f"{original.stem}_"
                        f"{pdf_hash[:12]}"
                        f"{original.suffix}"
                    )

                    suffix_number = 2

                    while display_name.casefold() in used_names:

                        display_name = (
                            f"{original.stem}_"
                            f"{pdf_hash[:12]}_"
                            f"{suffix_number}"
                            f"{original.suffix}"
                        )

                        suffix_number += 1

                used_names.add(
                    display_name.casefold()
                )

                loaded.append({
                    "pdf_name": display_name,
                    "pdf_hash": pdf_hash,
                    "cache_path": str(cache),
                    "manifest": manifest,
                    "retriever": get_hybrid_retriever(
                        str(cache)
                    )
                })

                progress.progress(
                    (i + 1) / len(uploads)
                )

            st.session_state.documents = loaded

            clear_chat()

            status.success("Documents ready")

        except Exception as exc:

            st.session_state.documents = []

            clear_chat()

            status.error(
                f"Processing failed "
                f"({type(exc).__name__}). "
                "Check the document and "
                "local configuration."
            )

    documents = st.session_state.documents

    # Document statistics.

    if documents:

        st.success(
            f"{len(documents)} document(s) ready"
        )

        st.metric(
            "Text chunks",
            sum(
                document["manifest"].get(
                    "text_chunks", 0
                )
                for document in documents
            )
        )

        for document in documents:

            with st.expander(
                document["pdf_name"]
            ):

                st.write(
                    f"Text chunks: "
                    f"{document['manifest'].get('text_chunks', 0)}"
                )

                st.caption(
                    f"Cache ID: "
                    f"{document['pdf_hash'][:16]}"
                )

    # Conversation controls.

    st.button(
        "New chat",
        on_click=clear_chat,
        disabled=not st.session_state.chat_history
    )

    if st.session_state.chat_history:

        transcript = (
            "# DocFlix AI\n\n"
            + "\n\n".join(
                f"## {message['role'].title()}\n\n"
                f"{message['content']}"
                for message
                in st.session_state.chat_history
            )
        )

        st.download_button(
            "Download conversation",
            transcript,
            "docflix-chat.md",
            "text/markdown"
        )

    debug = st.checkbox(
        "Show retrieval diagnostics",
        value=False
    )

    st.divider()

    st.caption(
        "BGE · FAISS · BM25 · MiniLM · Groq"
    )

    st.caption(
        "Intelligent query planning · "
        "Hybrid retrieval · Adaptive context"
    )

    st.caption(
        "Text-based answers. Retrieved excerpts "
        "may be incomplete; verify important "
        "equations in the original document."
    )


# ==================================================
# 8. RETRIEVAL DIAGNOSTICS
# ==================================================

def show_details(details):

    st.caption(
        f"Response time: "
        f"{details['seconds']:.2f}s"
    )

    # Retrieved source passages.

    with st.expander("Retrieved evidence"):

        if not details.get("results"):

            st.info(
                "No source passages were selected."
            )

        for i, item in enumerate(
            details.get("results", []),
            start=1
        ):

            filename = item["pdf_name"]

            location = item["page_number"] + 1

            st.markdown(
                f"**{i}. {filename} — "
                f"{location_label(filename)} "
                f"{location}**"
            )

            if debug and item.get("retrieval_query"):

                st.caption(
                    f"Search query: "
                    f"{item['retrieval_query']}"
                )

            st.text(item["text"])

    if not debug:
        return

    # Query planning diagnostics.

    with st.expander("Query planning"):

        plan = details.get("plan", {})

        st.write(
            "Original question:",
            details.get("original_question", "")
        )

        st.write(
            "Resolved question:",
            details.get("query", "")
        )

        st.write(
            "Query mode:",
            plan.get("mode", "simple")
        )

        st.write(
            "Document coverage:",
            plan.get("coverage", "relevant")
        )

        st.write(
            "Planner used:",
            plan.get("planner_used", False)
        )

        if plan.get("fallback_reason"):

            st.warning(
                "Planner fallback: "
                + str(plan["fallback_reason"])
            )

        st.caption(
            f"Planning time: "
            f"{details.get('planning_seconds', 0):.2f}s"
        )

        st.write("Planned subqueries")

        for i, item in enumerate(
            plan.get("queries", []),
            start=1
        ):

            st.markdown(
                f"**Subquery {i}**"
            )

            st.write(item["query"])

            st.caption(
                "Document IDs: "
                + (
                    ", ".join(
                        item.get("document_ids", [])
                    )
                    or "All available documents"
                )
            )

    # Retrieval performance diagnostics.

    with st.expander("Retrieval diagnostics"):

        st.write(
            "Retrieval tasks:",
            details.get("task_count", 0)
        )

        st.write(
            "Total candidates:",
            details.get("candidate_count", 0)
        )

        st.write(
            "Selected passages:",
            len(details.get("results", []))
        )

        st.write(
            "Context characters:",
            details.get("context_chars", 0)
        )

        st.write(
            "Retrieval time:",
            f"{details.get('retrieval_seconds', 0):.2f}s"
        )

        st.write(
            "Reranking time:",
            f"{details.get('rerank_seconds', 0):.2f}s"
        )

        st.write(
            "Generation time:",
            f"{details.get('generation_seconds', 0):.2f}s"
        )

        st.divider()

        st.markdown("**Document coverage**")

        coverage = details.get(
            "document_coverage",
            {}
        )

        if coverage:

            st.dataframe(
                [
                    {
                        "Document": name,
                        "Selected passages": count
                    }
                    for name, count
                    in coverage.items()
                ],
                hide_index=True,
                use_container_width=True
            )

        else:

            st.caption(
                "No selected document passages."
            )

        # Individual retrieval tasks.

        st.markdown("**Retrieval tasks**")

        for task in details.get("tasks", []):

            st.write({
                "task_id": task["task_id"],
                "query": task["query"],
                "documents": task["documents"],
                "candidates": task["candidate_count"],
                "reranked": task["reranked_count"]
            })

        uncovered = details.get(
            "uncovered_tasks",
            []
        )

        if uncovered:

            st.warning(
                "Some retrieval tasks have no "
                "selected passages."
            )

            st.write(uncovered)

        st.divider()

        st.markdown(
            "**Before reranking — candidate sample**"
        )

        for i, item in enumerate(
            details.get("baseline", []),
            start=1
        ):

            filename = item["pdf_name"]

            st.write(
                f"{i}. {filename} | "
                f"{location_label(filename)} "
                f"{item['page_number'] + 1}"
            )

        st.markdown(
            "**Selected passages after reranking**"
        )

        selected_rows = []

        for item in details.get("results", []):

            selected_rows.append({
                "Document": item["pdf_name"],
                "Location": item["page_number"] + 1,
                "Task": item.get("retrieval_task"),
                "Task rank": item.get("task_rank"),
                "Dense rank": item.get("dense_rank"),
                "BM25 rank": item.get("bm25_rank"),
                "RRF score": item.get("rrf_score"),
                "Reranker score": item.get(
                    "reranker_score"
                )
            })

        if selected_rows:

            st.dataframe(
                selected_rows,
                hide_index=True,
                use_container_width=True
            )

        st.caption(
            "Passage coverage indicates retrieval "
            "coverage, not verified answer correctness."
        )


# ==================================================
# 9. INTELLIGENT ANSWER PIPELINE
# ==================================================

def answer_turn(question, start_index):

    """
    Generate an answer using intelligent query
    planning and independent retrieval tasks.

    Commit conversation changes only after
    successful answer generation.
    """

    history = list(
        st.session_state.chat_history[
            :start_index
        ][-10:]
    )

    started = perf_counter()

    try:

        with st.status(
            "Preparing your answer…",
            expanded=True
        ) as status:

            client = get_groq_client_cached()

            # --------------------------------------
            # Stage 1: Query planning
            # --------------------------------------

            st.write(
                "Understanding your question…"
            )

            planning_started = perf_counter()

            plan = plan_question(
                question=question,
                documents=documents,
                client=client,
                chat_history=history
            )

            planning_seconds = (
                perf_counter() - planning_started
            )

            resolved_question = plan[
                "resolved_question"
            ]

            st.write(
                f"Query mode: {plan['mode']}"
            )

            st.write(
                f"Planned subqueries: "
                f"{len(plan['queries'])}"
            )

            if plan.get("fallback_reason"):

                st.write(
                    "Using fallback retrieval plan."
                )

            # --------------------------------------
            # Stage 2: Hybrid retrieval
            # --------------------------------------

            st.write(
                "Searching relevant documents "
                "and reranking passages…"
            )

            retrieval = retrieve_with_plan(
                plan=plan,
                documents=documents,
                reranker=get_reranker()
            )

            results = retrieval["results"]

            st.write(
                f"Retrieval tasks: "
                f"{retrieval['task_count']}"
            )

            st.write(
                f"Selected evidence passages: "
                f"{len(results)}"
            )

            # --------------------------------------
            # Stage 3: Adaptive context
            # --------------------------------------

            st.write(
                "Preparing source-grounded context…"
            )

            context = build_v2_context(
                results
            )

            # --------------------------------------
            # Stage 4: Answer generation
            # --------------------------------------

            st.write(
                "Generating and validating answer…"
            )

            generation_started = perf_counter()

            answer = generate_answer(
                question=question,
                context=context,
                client=client,
                chat_history=history,
                query_plan=plan
            )

            generation_seconds = (
                perf_counter()
                - generation_started
            )

            if answer == CITATION_FAILURE:

                status.update(
                    label="Citation validation failed",
                    state="error"
                )

                st.warning(answer)

                return False

            status.update(
                label="Answer ready",
                state="complete",
                expanded=False
            )

        # ------------------------------------------
        # Stage 5: Save retrieval diagnostics
        # ------------------------------------------

        details = {
            **retrieval,
            "seconds": perf_counter() - started,
            "original_question": question,
            "query": resolved_question,
            "plan": plan,
            "planning_seconds": planning_seconds,
            "generation_seconds": generation_seconds
        }

        # ------------------------------------------
        # Stage 6: Commit conversation
        # ------------------------------------------

        st.session_state.chat_history = (
            st.session_state.chat_history[
                :start_index
            ]
            + [
                {
                    "role": "user",
                    "content": question
                },
                {
                    "role": "assistant",
                    "content": answer
                }
            ]
        )

        st.session_state.turn_details = {
            index: detail
            for index, detail
            in st.session_state.turn_details.items()
            if index < start_index
        }

        st.session_state.turn_details[
            start_index + 1
        ] = details

        st.session_state.edit_index = None

        st.session_state.edit_revision += 1

        return True

    except Exception as exc:

        if getattr(exc, "status_code", None) == 429:

            st.warning(
                "The API rate limit was reached. "
                "Please try again later."
            )

        else:

            st.error(
                f"Unable to answer "
                f"({type(exc).__name__}). "
                "Check your configuration "
                "and try again."
            )

            if debug:

                st.exception(exc)

        return False


# ==================================================
# 10. MAIN CHAT INTERFACE
# ==================================================

if not documents:

    st.subheader(
        "Chat with your documents"
    )

    st.write(
        "Upload one or more PDF or DOCX files "
        "in the sidebar, process them, "
        "and start asking questions."
    )

    st.info(
        "Ask for explanations, summaries, "
        "comparisons, or follow-up questions. "
        "Answers include source references "
        "when supported."
    )

else:

    pending = None

    messages = st.session_state.chat_history

    # Suggested starter questions.

    if not messages:

        st.subheader(
            "What would you like to know?"
        )

        st.caption(
            "Try a specific question "
            "about your documents."
        )

        suggestions = [
            "What is the main topic of these documents?",
            "Explain a key concept from the documents.",
            "What are the main differences between "
            "the uploaded documents?"
        ]

        for index, prompt in enumerate(
            suggestions
        ):

            if index == 2 and len(documents) < 2:
                continue

            if st.button(
                prompt,
                key=f"suggest_{index}"
            ):

                pending = (prompt, 0)

    # ----------------------------------------------
    # Conversation history
    # ----------------------------------------------

    for i, message in enumerate(messages):

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            # --------------------------------------
            # Edit user question
            # --------------------------------------

            if message["role"] == "user":

                if st.button(
                    "Edit question",
                    key=f"edit_{i}",
                    disabled=(
                        st.session_state.edit_index
                        is not None
                    )
                ):

                    st.session_state.edit_index = i

                    st.session_state.edit_revision += 1

                    st.rerun()

                if st.session_state.edit_index == i:

                    with st.form(
                        f"edit_form_{i}_"
                        f"{st.session_state.edit_revision}"
                    ):

                        edited = st.text_area(
                            "Edit your question",
                            value=message["content"]
                        )

                        st.caption(
                            "Saving replaces this answer "
                            "and removes later messages, "
                            "only if generation succeeds."
                        )

                        a, b = st.columns(2)

                        save = a.form_submit_button(
                            "Save & regenerate"
                        )

                        cancel = b.form_submit_button(
                            "Cancel"
                        )

                    if cancel:

                        st.session_state.edit_index = None

                        st.rerun()

                    if save:

                        if edited.strip():

                            pending = (
                                edited.strip(),
                                i
                            )

                        else:

                            st.warning(
                                "Enter a question first."
                            )

            # --------------------------------------
            # Assistant answer controls
            # --------------------------------------

            else:

                if i in st.session_state.turn_details:

                    show_details(
                        st.session_state.turn_details[i]
                    )

                a, b = st.columns(2)

                if a.button(
                    "Regenerate",
                    key=f"regen_{i}",
                    disabled=(
                        st.session_state.edit_index
                        is not None
                    )
                ):

                    pending = (
                        messages[i - 1]["content"],
                        i - 1
                    )

                with b.popover("Copy answer"):

                    st.caption(
                        "Use the copy icon "
                        "in the text block."
                    )

                    st.code(
                        message["content"],
                        language=None
                    )

                if i < len(messages) - 1:

                    st.caption(
                        "Regenerating replaces this "
                        "turn and removes later "
                        "messages on success."
                    )

    # ----------------------------------------------
    # Chat input
    # ----------------------------------------------

    question = st.chat_input(
        "Ask a question about your documents",
        disabled=(
            st.session_state.edit_index
            is not None
        )
    )

    if question and question.strip():

        pending = (
            question.strip(),
            len(messages)
        )

    # ----------------------------------------------
    # Execute answer pipeline
    # ----------------------------------------------

    if pending:

        if answer_turn(*pending):

            st.rerun()

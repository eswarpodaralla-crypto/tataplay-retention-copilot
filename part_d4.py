
import re
import pandas as pd
import chromadb

from pathlib import Path
from chromadb.utils import embedding_functions

import mock_llm

from llm_client import (
    call_llm,
    reset_stats
)


# =====================================
# D4 - RETRIEVAL AUGMENTED GENERATION
# =====================================

FALLBACK = (
    "I don't have enough information "
    "to answer that."
)

THRESHOLD = 0.32

client = None
collection = None
embedding_function = None


# =====================================
# D4A - DOCUMENT CHUNKING
# =====================================

def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character chunks."""

    if not 0 <= overlap < size:
        raise ValueError("Invalid chunk parameters")

    chunks = []
    start = 0

    while start + overlap < len(text):

        chunks.append(
            text[start:start + size]
        )

        start += size - overlap

    return chunks


def load_policies():
    """Load all policy documents."""

    return {
        file.name: file.read_text(
            encoding="utf-8"
        )
        for file in sorted(
            Path("data/policies").glob("*.txt")
        )
    }


# =====================================
# D4B - EMBEDDINGS AND CHROMADB
# =====================================

def build_collection(size=400, overlap=60):
    """Create an in-memory cosine vector store."""

    global client
    global collection
    global embedding_function

    if client is None:

        client = chromadb.Client()

    if embedding_function is None:

        embedding_function = (
            embedding_functions
            .SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
        )

    name = f"policies_{size}_{overlap}"

    collection = client.get_or_create_collection(
        name=name,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    documents = []
    metadatas = []
    ids = []

    policies = load_policies()

    assert len(policies) == 5

    print(
        "\nChunk size:", size,
        "| Overlap:", overlap
    )

    for source, text in policies.items():

        chunks = chunk_text(
            text, size, overlap
        )

        print(
            source,
            "| Chunks:", len(chunks)
        )

        for i, chunk in enumerate(chunks):

            documents.append(chunk)

            metadatas.append({
                "source": source,
                "chunk": i
            })

            ids.append(
                f"{source}_{i}"
            )

    collection.upsert(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print("Total chunks:", collection.count())

    return collection


# =====================================
# D4C - RETRIEVAL FUNCTION
# =====================================

def retrieve(query, k=3):
    """Return the most similar policy chunks."""

    if collection is None:

        build_collection()

    result = collection.query(
        query_texts=[query],
        n_results=min(k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved = []

    for text, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0]
    ):

        retrieved.append({
            "source": metadata["source"],
            "similarity": 1 - float(distance),
            "text": text
        })

    return retrieved


def words(text):
    """Return words excluding common stopwords."""

    return set(
        re.findall(r"[a-z]+", text.lower())
    ) - mock_llm.STOP


def keyword_baseline(question, policies):
    """Rank policy files by keyword overlap."""

    question_words = words(question)

    ranked = sorted(
        policies,
        key=lambda source: (
            -len(
                question_words
                & words(policies[source])
            ),
            source
        )
    )

    return ranked[0]


# =====================================
# D4D - GROUNDED QUESTION ANSWERING
# =====================================

def answer(question):
    """Answer using retrieved context or abstain."""

    hits = retrieve(question, k=3)

    if hits[0]["similarity"] < THRESHOLD:

        return FALLBACK, []

    context = "\n\n".join(
        f"[{hit['source']}]\n{hit['text']}"
        for hit in hits
    )

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. "
                "Answer using only the context below. "
                "If the context does not contain "
                "the answer, say: " + FALLBACK
            )
        },
        {
            "role": "user",
            "content": (
                "CONTEXT:\n"
                + context
                + "\nQUESTION:\n"
                + question
            )
        }
    ]

    response = call_llm(messages)

    sources = list(dict.fromkeys(
        hit["source"] for hit in hits
    ))

    return response, sources


def ungrounded_answer(question):
    """Answer without retrieval or grounding."""

    return call_llm([
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. "
                "Answer the question."
            )
        },
        {
            "role": "user",
            "content": question
        }
    ])


def normalize(text):
    """Normalize case and whitespace for fact checks."""

    return " ".join(
        str(text).lower().split()
    )


# =====================================
# FULL EVALUATION
# =====================================

def main():
    """Run retrieval and generation experiments."""

    global THRESHOLD

    print("\n--- D4: RAG POLICY ASSISTANT ---")

    evaluation = pd.read_csv(
        "data/raw/policy_eval.csv"
    ).fillna("")

    policies = load_policies()

    assert len(evaluation) == 16

    mock_llm.reset()
    reset_stats()

    # Standard chunk configuration
    build_collection(
        size=400,
        overlap=60
    )

    standard_count = collection.count()

    retrieval_results = []

    for row in evaluation.itertuples(
        index=False
    ):

        hits = retrieve(row.question)

        retrieval_results.append({
            "question": row.question,
            "expected_file": row.expected_file,
            "expected_fact": row.expected_fact,
            "top1_source": hits[0]["source"],
            "top1_similarity": hits[0]["similarity"],
            "hit_at_3": (
                row.expected_file != ""
                and row.expected_file in [
                    h["source"] for h in hits
                ]
            ),
            "keyword_source": keyword_baseline(
                row.question, policies
            ),
            "fact_in_chunks": (
                row.expected_fact != ""
                and any(
                    normalize(row.expected_fact)
                    in normalize(h["text"])
                    for h in hits
                )
            )
        })

    results = pd.DataFrame(
        retrieval_results
    )

    answerable = results[
        results["expected_file"] != ""
    ]

    unanswerable = results[
        results["expected_file"] == ""
    ]

    assert len(answerable) == 12
    assert len(unanswerable) == 4

    top3_correct = int(
        answerable["hit_at_3"].sum()
    )

    top1_correct = int(
        (
            answerable["top1_source"]
            == answerable["expected_file"]
        ).sum()
    )

    keyword_correct = int(
        (
            answerable["keyword_source"]
            == answerable["expected_file"]
        ).sum()
    )

    print("\n--- RETRIEVAL PERFORMANCE ---")

    print("Top-3 correct:", top3_correct)
    print("Top-1 correct:", top1_correct)

    print("Keyword baseline:", keyword_correct)

    low_answerable = (
        answerable["top1_similarity"].min()
    )

    high_unanswerable = (
        unanswerable["top1_similarity"].max()
    )

    print(
        "\nAnswerable similarity range:",
        round(low_answerable, 4),
        "to",
        round(
            answerable["top1_similarity"].max(),
            4
        )
    )

    print(
        "Answerable mean similarity:",
        round(
            answerable["top1_similarity"].mean(),
            4
        )
    )

    print("\nUnanswerable questions:")

    print(
        unanswerable[[
            "question",
            "top1_similarity"
        ]].round(4).to_string(index=False)
    )

    # Calibrate rejection threshold
    THRESHOLD = float(
        (
            low_answerable
            + high_unanswerable
        ) / 2
    )

    margin = (
        low_answerable - high_unanswerable
    )

    print(
        "\nSelected threshold:",
        round(THRESHOLD, 4)
    )

    print(
        "Separation margin:",
        round(margin, 4)
    )

    if margin <= 0:

        print(
            "Warning: similarity ranges overlap."
        )

    closest = unanswerable.loc[
        unanswerable[
            "top1_similarity"
        ].idxmax()
    ]

    print(
        "Closest unanswerable question:",
        closest["question"]
    )

    # Grounded and ungrounded answers
    grounded = []
    ungrounded = []

    for row in results.itertuples(
        index=False
    ):

        response, sources = answer(
            row.question
        )

        grounded.append(response)

        ungrounded.append(
            ungrounded_answer(
                row.question
            )
        )

    results["grounded_answer"] = grounded

    results["ungrounded_answer"] = ungrounded

    results["correct_fact"] = [
        bool(fact)
        and normalize(fact) in normalize(response)
        for fact, response in zip(
            results["expected_fact"],
            results["grounded_answer"]
        )
    ]

    correct_grounded = int(
        results["correct_fact"].sum()
    )

    correct_refusals = int(
        (
            (
                results["expected_file"] == ""
            )
            & (
                results["grounded_answer"]
                == FALLBACK
            )
        ).sum()
    )

    standard_facts = int(
        results["fact_in_chunks"].sum()
    )

    print("\n--- GROUNDED ANSWERS ---")

    print(
        "Correct grounded answers:",
        correct_grounded
    )

    print(
        "Correct refusals:",
        correct_refusals
    )

    print(
        "Unique ungrounded answers:",
        results["ungrounded_answer"].nunique()
    )

    print(
        "Example ungrounded answer:",
        ungrounded[0]
    )

    print(
        results[[
            "question",
            "expected_fact",
            "grounded_answer",
            "correct_fact"
        ]].to_string(index=False)
    )

    # Export evaluation
    Path("outputs").mkdir(
        parents=True,
        exist_ok=True
    )

    results[[
        "question",
        "expected_file",
        "top1_source",
        "top1_similarity",
        "hit_at_3",
        "grounded_answer",
        "ungrounded_answer"
    ]].to_csv(
        "outputs/rag_eval.csv",
        index=False
    )

    # Save calibrated threshold for reuse
    Path(
        "outputs/rag_threshold.txt"
    ).write_text(
        str(THRESHOLD),
        encoding="utf-8"
    )

    # =================================
    # D4E - SMALLER CHUNK EXPERIMENT
    # =================================

    print("\n--- SMALLER CHUNK EXPERIMENT ---")

    mock_llm.reset()
    reset_stats()

    build_collection(
        size=200,
        overlap=30
    )

    small_count = collection.count()

    small_facts = 0
    small_correct = 0

    for row in answerable.itertuples(
        index=False
    ):

        hits = retrieve(
            row.question
        )

        fact_present = any(
            normalize(row.expected_fact)
            in normalize(hit["text"])
            for hit in hits
        )

        small_facts += int(
            fact_present
        )

        response, sources = answer(
            row.question
        )

        correct = (
            normalize(row.expected_fact)
            in normalize(response)
        )

        small_correct += int(correct)

        print(
            row.question,
            "| Fact retrieved:", fact_present,
            "| Correct answer:", correct
        )

    comparison = pd.DataFrame([
        {
            "Chunk size": 400,
            "Overlap": 60,
            "Chunks": standard_count,
            "Facts in top 3": standard_facts,
            "Correct answers": correct_grounded
        },
        {
            "Chunk size": 200,
            "Overlap": 30,
            "Chunks": small_count,
            "Facts in top 3": small_facts,
            "Correct answers": small_correct
        }
    ])

    print("\n--- CHUNK SIZE COMPARISON ---")

    print(
        comparison.to_string(index=False)
    )

    # Restore standard collection
    build_collection(
        size=400,
        overlap=60
    )

    print("\n--- ACCEPTANCE CRITERIA ---")

    print("13 standard chunks:",
          standard_count == 13)

    print("12 top-3 retrieval hits:",
          top3_correct == 12)

    print("12 top-1 retrieval hits:",
          top1_correct == 12)

    print("12 correct grounded answers:",
          correct_grounded == 12)

    print("4 correct refusals:",
          correct_refusals == 4)

    print("25 smaller chunks:",
          small_count == 25)

    print("11 facts in smaller chunks:",
          small_facts == 11)

    print("8 correct smaller-chunk answers:",
          small_correct == 8)

    print("\nRAG evaluation exported.")

    print("D4 EXECUTION COMPLETED.")


if __name__ == "__main__":
    main()



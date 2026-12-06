
import pandas as pd
from pathlib import Path

import mock_llm

from llm_client import (
    call_llm,
    reset_stats,
    STATS
)

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# =====================================
# D2 - PROMPT ENGINEERING
# =====================================

LABELS = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]


def invoke_llm(prompt_value):
    """Convert LangChain messages into API messages."""

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = [
        {
            "role": role_map[message.type],
            "content": message.content
        }
        for message in prompt_value.to_messages()
    ]

    return call_llm(messages)


# =====================================
# LOAD TICKETS AND EXAMPLES
# =====================================

tickets = pd.read_csv(
    "data/raw/tickets.csv"
)

examples = pd.read_csv(
    "data/raw/few_shot_examples.csv"
)

readable = tickets[
    tickets["text"].notna()
    & (tickets["text"].str.strip() != "...")
    & (tickets["text"].str.strip() != "")
].copy()

assert len(readable) == 146
assert len(examples) == 13

print("\n--- D2: PROMPT ENGINEERING ---")

print("Total tickets:", len(tickets))
print("Readable tickets:", len(readable))
print("Few-shot examples:", len(examples))


# =====================================
# STRATEGY 1 - WEAK PROMPT
# =====================================

weak_prompt = (
    "TICKET CLASSIFIER. Classify the ticket."
)


# =====================================
# STRATEGY 2 - STRONG ZERO-SHOT PROMPT
# =====================================

strong_prompt = """
TICKET CLASSIFIER.

You are a Tata Play customer support classifier.

Classify the customer ticket into exactly
one of the following four labels:

billing
signal
plan_change
cancellation

Respond with only the label.
Do not create new labels.
""".strip()


# =====================================
# STRATEGY 3 - FEW-SHOT PROMPT
# =====================================

example_text = "\n\n".join(
    f"Ticket: {row.text}\nLabel: {row.label}"
    for row in examples.itertuples(index=False)
)

few_shot_prompt = (
    strong_prompt
    + "\n\nExamples:\n\n"
    + example_text
)


# =====================================
# BUILD LANGCHAIN CLASSIFIER
# =====================================

def build_classifier(system_prompt):
    """Create a reusable ticket classification chain."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", "{instructions}"),
        ("human", "{ticket}")
    ]).partial(
        instructions=system_prompt
    )

    return (
        prompt
        | invoke_llm
        | StrOutputParser()
    )


# =====================================
# EVALUATE EACH PROMPT
# =====================================

results = []

for name, system_prompt in [
    ("weak", weak_prompt),
    ("zero_shot", strong_prompt),
    ("few_shot", few_shot_prompt)
]:

    mock_llm.reset()
    reset_stats()

    classifier = build_classifier(
        system_prompt
    )

    predictions = []

    for ticket in readable["text"]:

        prediction = classifier.invoke({
            "ticket": ticket
        })

        predictions.append(
            prediction.strip()
        )

    readable[name] = predictions

    valid = int(
        readable[name].isin(LABELS).sum()
    )

    correct = int(
        (
            readable[name]
            == readable["true_category"]
        ).sum()
    )

    accuracy = (
        correct / len(readable) * 100
    )

    results.append({
        "Prompt": name,
        "Valid labels": valid,
        "Correct": correct,
        "Accuracy (%)": accuracy,
        "Recovered 429": STATS["recovered"]
    })

    print("\nCompleted:", name)
    print("Valid labels:", valid)
    print("Correct:", correct)
    print("Accuracy:", round(accuracy, 2))
    print("Recovered rate limits:",
          STATS["recovered"])


# =====================================
# COMPARE RESULTS
# =====================================

comparison = pd.DataFrame(results)

print("\n--- PROMPT COMPARISON ---")

print(
    comparison.round(2)
    .to_string(index=False)
)


# =====================================
# ANALYSE CLASSIFICATION ERRORS
# =====================================

errors = readable[
    readable["few_shot"]
    != readable["true_category"]
]

print("\n--- FEW-SHOT ERRORS ---")

print(
    errors[[
        "ticket_id",
        "text",
        "true_category",
        "few_shot"
    ]].to_string(index=False)
)

print("\nRemaining errors:", len(errors))

print(
    "\nError interpretation: "
    "Mixed-intent tickets contain competing "
    "customer support topics."
)

print(
    "Proposed fix: Add examples that distinguish "
    "the primary requested action from secondary "
    "complaints. Route ambiguous tickets to "
    "human review when necessary."
)


# =====================================
# EXPORT CLASSIFICATION RESULTS
# =====================================

Path("outputs").mkdir(
    parents=True,
    exist_ok=True
)

readable[[
    "ticket_id",
    "true_category",
    "zero_shot",
    "few_shot"
]].to_csv(
    "outputs/ticket_classification.csv",
    index=False
)

print("\nClassification rows exported:",
      len(readable))


# =====================================
# ACCEPTANCE CRITERIA
# =====================================

print("\n--- ACCEPTANCE CRITERIA ---")

print("Weak valid labels = 0:",
      results[0]["Valid labels"] == 0)

print("Zero-shot correct = 123:",
      results[1]["Correct"] == 123)

print("Few-shot correct = 142:",
      results[2]["Correct"] == 142)

print("All runs recovered 18 rate limits:",
      all(
          r["Recovered 429"] == 18
          for r in results
      ))

print("\nD2 EXECUTION COMPLETED.")


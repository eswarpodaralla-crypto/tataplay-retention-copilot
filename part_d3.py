
import json
import pandas as pd

from pathlib import Path
from collections import Counter
from typing import Optional, Literal

from pydantic import (
    BaseModel,
    Field,
    ValidationError
)

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.output_parsers import (
    PydanticOutputParser
)

from langchain_core.exceptions import (
    OutputParserException
)

import mock_llm

from llm_client import (
    call_llm,
    reset_stats,
    STATS
)


# =====================================
# D3 - PYDANTIC SCHEMA
# =====================================

class TicketRecord(BaseModel):
    """Validated customer support record."""

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


# =====================================
# VALIDATION DEMONSTRATION
# =====================================

print("\n--- D3: PYDANTIC VALIDATION ---")

sample = {
    "subscriber_id": "TP00001",
    "category": "billing",
    "urgency": "3",
    "wants_refund": True
}

record = TicketRecord(**sample)

print("\nString urgency converted:", record.urgency)
print("Data type:", type(record.urgency).__name__)

for invalid_sample in [
    {**sample, "urgency": 9},
    {**sample, "category": "refund"}
]:

    try:
        TicketRecord(**invalid_sample)

    except ValidationError as error:

        for item in error.errors():

            print(
                "Invalid field:", item["loc"],
                "| Error type:", item["type"]
            )


# =====================================
# BUILD EXTRACTION CHAIN
# =====================================

parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "TICKET EXTRACTOR. "
        "Extract the required customer support "
        "information from the ticket. "
        "Use null when subscriber ID is absent. "
        "Respond with JSON only.\n"
        "{format_instructions}"
    ),
    ("human", "{ticket}"),
    MessagesPlaceholder("history")
]).partial(
    format_instructions=(
        parser.get_format_instructions()
    )
)

last_reply = {"text": ""}


def invoke_llm(prompt_value):
    """Call the LLM and retain its raw response."""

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

    raw = call_llm(
        messages,
        temperature=0.0,
        max_tokens=300
    )

    last_reply["text"] = raw

    return raw


extraction_chain = (
    prompt
    | invoke_llm
    | parser
)


# =====================================
# PROCESS ALL 150 TICKETS
# =====================================

tickets = pd.read_csv(
    "data/raw/tickets.csv"
)

assert len(tickets) == 150

mock_llm.reset()
reset_stats()

outcomes = Counter()
first_failures = Counter()
extracted_records = []

print("\n--- PROCESSING TICKETS ---")

for row in tickets.itertuples(index=False):

    history = []
    record = None
    status = "manual_review"

    # First attempt plus two retries
    for attempt in range(1, 4):

        try:

            record = extraction_chain.invoke({
                "ticket": row.text,
                "history": history
            })

            status = "valid"

            break

        except OutputParserException as error:

            raw = last_reply["text"]

            # Categorize first-attempt failure
            if attempt == 1:

                try:
                    parsed_json = json.loads(raw)

                except json.JSONDecodeError:

                    first_failures["invalid_json"] += 1

                    if row.text.strip() == "...":

                        first_failures["unreadable"] += 1

                    else:

                        first_failures["chatty_prose"] += 1

                else:

                    first_failures["schema_error"] += 1

                    if parsed_json.get("urgency") == 7:

                        first_failures["invalid_urgency"] += 1

                    if parsed_json.get("category") not in [
                        "billing",
                        "signal",
                        "plan_change",
                        "cancellation",
                        "other"
                    ]:

                        first_failures["invalid_category"] += 1

            # Provide feedback for next attempt
            history.extend([
                ("ai", raw),
                (
                    "human",
                    "VALIDATION ERROR: " + str(error)
                )
            ])

    # Record final outcome
    if status == "valid":

        if attempt == 1:

            outcomes["first_attempt"] += 1

        elif attempt == 2:

            outcomes["one_retry"] += 1

        else:

            outcomes["two_retries"] += 1

    else:

        outcomes["manual_review"] += 1

    extracted_records.append({
        "ticket_id": row.ticket_id,
        "status": status,
        "attempts": attempt,
        "record": (
            json.loads(record.model_dump_json())
            if record is not None
            else None
        )
    })


# =====================================
# EXPORT JSONL OUTPUT
# =====================================

Path("outputs").mkdir(
    parents=True,
    exist_ok=True
)

with open(
    "outputs/ticket_extractions.jsonl",
    "w",
    encoding="utf-8"
) as file:

    for item in extracted_records:

        file.write(
            json.dumps(item) + "\n"
        )

print("\n--- EXTRACTION RESULTS ---")

print("Total tickets:", len(extracted_records))

print("Valid on first attempt:",
      outcomes["first_attempt"])

print("Valid after one retry:",
      outcomes["one_retry"])

print("Valid after two retries:",
      outcomes["two_retries"])

print("Manual review:",
      outcomes["manual_review"])


# =====================================
# ANALYSE FIRST-ATTEMPT FAILURES
# =====================================

print("\n--- FIRST-ATTEMPT FAILURES ---")

print(
    "Total:",
    first_failures["invalid_json"]
    + first_failures["schema_error"]
)

print("Invalid JSON:",
      first_failures["invalid_json"])

print("Chatty prose:",
      first_failures["chatty_prose"])

print("Unreadable:",
      first_failures["unreadable"])

print("Schema errors:",
      first_failures["schema_error"])

print("Invalid urgency:",
      first_failures["invalid_urgency"])

print("Invalid category:",
      first_failures["invalid_category"])


# =====================================
# ANALYSE VALID RECORDS
# =====================================

valid_records = [
    item["record"]
    for item in extracted_records
    if item["status"] == "valid"
]

refund_count = sum(
    record["wants_refund"]
    for record in valid_records
)

null_subscriber_count = sum(
    record["subscriber_id"] is None
    for record in valid_records
)

print("\n--- VALID RECORD ANALYSIS ---")

print("Valid records:", len(valid_records))

print("Refund requests:", refund_count)

print("Null subscriber IDs:",
      null_subscriber_count)

print("Recovered rate limits:",
      STATS["recovered"])


# =====================================
# MANUAL REVIEW
# =====================================

print("\n--- MANUAL REVIEW TICKETS ---")

for item in extracted_records:

    if item["status"] == "manual_review":

        print(item["ticket_id"])


# =====================================
# ACCEPTANCE CRITERIA
# =====================================

print("\n--- ACCEPTANCE CRITERIA ---")

print("118 first-attempt valid:",
      outcomes["first_attempt"] == 118)

print("28 valid after one retry:",
      outcomes["one_retry"] == 28)

print("4 manual review:",
      outcomes["manual_review"] == 4)

print("32 first-attempt failures:",
      first_failures["invalid_json"]
      + first_failures["schema_error"] == 32)

print("16 invalid JSON:",
      first_failures["invalid_json"] == 16)

print("16 schema errors:",
      first_failures["schema_error"] == 16)

print("23 recovered rate limits:",
      STATS["recovered"] == 23)

print("31 refund requests:",
      refund_count == 31)

print("75 null subscriber IDs:",
      null_subscriber_count == 75)

print("\nJSONL records exported:",
      len(extracted_records))

print("D3 EXECUTION COMPLETED.")



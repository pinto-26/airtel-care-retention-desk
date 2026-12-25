
import json
import os

import pandas as pd

from contract import CONTRACT
from mock_llm import mock_extract


# --------------------------------------------------
# E1.1: CLEAN CUSTOMER TEXT
# --------------------------------------------------

def clean_for_prompt(text):
    return " ".join(str(text).replace("!", "").split())


# --------------------------------------------------
# E1.2: BUILD THE PROMPT
# --------------------------------------------------

def build_prompt(text, feedback=""):
    contract_text = json.dumps(CONTRACT, indent=2)

    prompt = (
        "You are a telecom customer-support information extractor.\n"
        "Extract the requested information from the customer message.\n"
        "Write only valid JSON following this contract.\n"
        "Do not add markdown fences or explanations.\n"
        "CONTRACT:\n"
        + contract_text
        + "\n"
    )

    if feedback:
        prompt += feedback.strip() + "\n"

    prompt += "MESSAGE: " + clean_for_prompt(text)

    return prompt


# --------------------------------------------------
# E1.3: STRICT JSON PARSING
# --------------------------------------------------

def parse(raw):
    result = json.loads(raw)

    if not isinstance(result, dict):
        raise ValueError("JSON must be an object")

    return result


# --------------------------------------------------
# E1.4: VALIDATE THE EXTRACTED DATA
# --------------------------------------------------

def check(result):
    problems = []

    for field, rules in CONTRACT.items():

        if field not in result:
            problems.append(f"{field}: missing")
            continue

        value = result[field]
        field_type = rules["type"]

        if value is None:
            if field_type not in ("string_or_null", "number_or_null"):
                problems.append(f"{field}: null not allowed")
            continue

        if field_type == "string":
            if not isinstance(value, str):
                problems.append(f"{field}: must be string")

        elif field_type == "string_or_null":
            if not isinstance(value, str):
                problems.append(f"{field}: must be string or null")

        elif field_type == "boolean":
            if not isinstance(value, bool):
                problems.append(f"{field}: must be boolean")

        elif field_type == "number_or_null":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"{field}: must be number or null")

        if "allowed" in rules and value not in rules["allowed"]:
            problems.append(f"{field}: invalid allowed value")

    # Reasoning must contain exactly one sentence.
    reasoning = result.get("reasoning")
    if isinstance(reasoning, str):
        sentences = [
            s for s in reasoning.split(".")
            if s.strip()
        ]
        if len(sentences) != 1:
            problems.append("reasoning: must be one sentence")

    return problems


# --------------------------------------------------
# E1.5: EXTRACTION WITH RETRIES
# --------------------------------------------------

def extract(ticket_id, text, max_attempts):
    feedback = ""
    total_prompt_chars = 0

    for attempt in range(1, max_attempts + 1):

        prompt = build_prompt(text, feedback)
        total_prompt_chars += len(prompt)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
        except (ValueError, json.JSONDecodeError):
            feedback = (
                "Your previous response was invalid: "
                "it was not valid JSON. Return only a valid JSON object."
            )
            continue

        problems = check(result)

        if not problems:
            return {
                "ticket_id": ticket_id,
                "status": "accepted",
                "attempts": attempt,
                "failure_reason": "",
                "result": result,
                "prompt_chars": total_prompt_chars
            }

        feedback = (
            "Your previous response was invalid: "
            + "; ".join(problems)
            + ". Correct the errors and return only valid JSON."
        )

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": "parse",
        "result": None,
        "prompt_chars": total_prompt_chars
    }


# --------------------------------------------------
# E1.6: RUN THE EXPERIMENT
# --------------------------------------------------

def run_experiment(tickets, max_attempts):
    records = []
    total_calls = 0
    total_prompt_chars = 0

    for _, ticket in tickets.iterrows():

        outcome = extract(
            ticket["ticket_id"],
            ticket["text"],
            max_attempts
        )

        total_calls += outcome["attempts"]
        total_prompt_chars += outcome["prompt_chars"]

        records.append(outcome)

    accepted = sum(r["status"] == "accepted" for r in records)
    rejected = len(records) - accepted

    summary = {
        "max_attempts": max_attempts,
        "accepted": accepted,
        "rejected": rejected,
        "mean_attempts": total_calls / len(records),
        "prompt_chars": total_prompt_chars
    }

    return records, summary


# --------------------------------------------------
# E1.7: MAIN
# --------------------------------------------------

def main():

    os.makedirs("outputs", exist_ok=True)

    tickets = pd.read_csv(
        "data/clean/tickets.csv",
        dtype={"ticket_id": str}
    )

    tickets = tickets.sort_values("ticket_id").head(300).copy()

    # Prompt cleaning measurement
    chars_before = sum(len(str(t)) for t in tickets["text"])
    chars_after = sum(
        len(clean_for_prompt(t))
        for t in tickets["text"]
    )

    reduction_pct = (
        (chars_before - chars_after) / chars_before * 100
        if chars_before else 0
    )

    cleaning_report = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(reduction_pct, 2)
    }

    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, indent=2)

    # Compare 1, 2 and 3 attempts
    summaries = []
    two_attempt_records = None

    for attempts in (1, 2, 3):
        records, summary = run_experiment(tickets, attempts)
        summaries.append(summary)

        print(
            f"Attempts={attempts}: "
            f"accepted={summary['accepted']}, "
            f"rejected={summary['rejected']}, "
            f"mean_attempts={summary['mean_attempts']:.4f}, "
            f"prompt_chars={summary['prompt_chars']}"
        )

        if attempts == 2:
            two_attempt_records = records

    pd.DataFrame(summaries).to_csv(
        "outputs/extraction_tradeoff.csv",
        index=False
    )

    # Detailed results for two attempts
    result_rows = []

    for record in two_attempt_records:
        extracted = record["result"] or {}

        result_rows.append({
            "ticket_id": record["ticket_id"],
            "status": record["status"],
            "attempts": record["attempts"],
            "failure_reason": record["failure_reason"],
            "issue_type": extracted.get("issue_type", ""),
            "urgency": extracted.get("urgency", "")
        })

    pd.DataFrame(result_rows).to_csv(
        "outputs/extraction_results.csv",
        index=False
    )

    # Extraction quality against source categories
    category_map = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other"
    }

    accepted_records = [
        r for r in two_attempt_records
        if r["status"] == "accepted"
    ]

    agreements = 0

    for record in accepted_records:
        ticket = tickets.loc[
            tickets["ticket_id"] == record["ticket_id"]
        ].iloc[0]

        source_category = str(ticket["category"]).strip().lower()
        expected = category_map.get(source_category, "other")
        predicted = record["result"]["issue_type"]

        if predicted == expected:
            agreements += 1

    quality_report = {
        "accepted": len(accepted_records),
        "issue_type_agreement": (
            agreements / len(accepted_records)
            if accepted_records else 0
        )
    }

    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)

    print("\nPrompt cleaning:", cleaning_report)
    print("Extraction quality:", quality_report)
    print("\nE1 extraction experiment complete.")


if __name__ == "__main__":
    main()

import json
import os
import time

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")

    headers = {
        "Authorization": f"Bearer {token}"
    }

    rows = []
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
        "auth_failure_status": None,
        "auth_failure_retried": False,
    }

    page = 1

    while True:
        consecutive_failures = 0

        while True:
            stats["api_calls"] += 1

            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers
                )

            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                consecutive_failures += 1

                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed after 5 consecutive attempts"
                    )

                wait = 2 ** (consecutive_failures - 1)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue

            status = response.status_code

            if status == 429:
                stats["rate_limited_429"] += 1
                consecutive_failures += 1

                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed after 5 consecutive attempts"
                    )

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    wait = float(retry_after)
                else:
                    wait = 2 ** (consecutive_failures - 1)

                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue

            if status in (400, 401):
                raise RuntimeError(
                    f"API request failed with status code {status}"
                )

            if not response.ok:
                raise RuntimeError(
                    f"Unexpected API status code: {status}"
                )

            page_rows = response.json()
            break

        if not page_rows:
            break

        rows.extend(page_rows)
        stats["pages_with_data"] += 1

        page += 1

    stats["raw_rows_fetched"] = len(rows)

    seen_ids = set()
    unique_rows = []

    for ticket in rows:
        ticket_id = ticket["ticket_id"]

        if ticket_id not in seen_ids:
            seen_ids.add(ticket_id)
            unique_rows.append(ticket)

    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = (
        stats["raw_rows_fetched"] - stats["unique_tickets"]
    )

    return unique_rows, stats


def check_auth_failure():
    api = MockTicketAPI()

    try:
        response = api.get(page=1, per_page=50, headers={})

        if response.status_code == 401:
            return 401, False

        return response.status_code, False

    except Exception:
        return None, False


def main():
    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None
    )

    auth_status, auth_retried = check_auth_failure()

    stats["auth_failure_status"] = auth_status
    stats["auth_failure_retried"] = auth_retried

    os.makedirs("outputs", exist_ok=True)

    with open(
        "outputs/ingest_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(stats, file, indent=4)

    print("Ticket ingestion completed.")
    print(f"Unique tickets fetched: {len(rows)}")
    print("Report saved to outputs/ingest_report.json")


if __name__ == "__main__":
    main()
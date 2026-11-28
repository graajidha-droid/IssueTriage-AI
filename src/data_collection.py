"""
data_collection.py

Collects closed GitHub issues from a target repository and normalizes
their priority labels into a 3-class target variable (high/medium/low).
"""

import os
import time
import json
from typing import Optional

import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()  # reads the .env file and loads GITHUB_TOKEN into environment

GITHUB_TOKEN: Optional[str] = os.getenv("GITHUB_TOKEN")
if not GITHUB_TOKEN:
    raise ValueError("GITHUB_TOKEN not found. Check your .env file.")

HEADERS = {
    "Authorization": f"Bearer {GITHUB_TOKEN}",
    "Accept": "application/vnd.github+json",
}
def map_priority(labels: list[str]) -> Optional[str]:
    """
    Maps a list of raw GitHub label names (from kubernetes/kubernetes)
    to one of: 'high', 'medium', 'low'.
    Returns None if no recognizable priority label is found (row will be dropped).
    """
    labels_lower = [label.lower() for label in labels]

    if "priority/critical-urgent" in labels_lower:
        return "high"

    if "priority/important-soon" in labels_lower or "priority/important-longterm" in labels_lower:
        return "medium"

    if "priority/backlog" in labels_lower:
        return "low"

    return None
BASE_URL = "https://api.github.com/search/issues"
REPO = "kubernetes/kubernetes"

PRIORITY_LABELS = [
    "priority/critical-urgent",
    "priority/important-soon",
    "priority/important-longterm",
    "priority/backlog",
]


def fetch_issues_for_label(label: str, max_pages: int = 10) -> list[dict]:
    """
    Fetches closed issues from REPO that have the given label.
    Paginates up to max_pages (100 issues per page).
    """
    all_issues: list[dict] = []

    for page in range(1, max_pages + 1):
        query = f'repo:{REPO} is:issue is:closed label:"{label}"'
        params = {
            "q": query,
            "per_page": 100,
            "page": page,
        }

        response = requests.get(BASE_URL, headers=HEADERS, params=params)

        if response.status_code != 200:
            print(f"Error {response.status_code} on page {page} for label '{label}': {response.text}")
            break

        data = response.json()
        items = data.get("items", [])

        if not items:
            break  # no more results, stop paginating

        all_issues.extend(items)
        print(f"  Label '{label}' — page {page}: fetched {len(items)} issues (total so far: {len(all_issues)})")

        time.sleep(2)  # respect the 30 req/min search API limit

    return all_issues
def collect_all_issues() -> pd.DataFrame:
    """
    Runs fetch_issues_for_label() across all PRIORITY_LABELS,
    tags each issue with its priority class, and returns a combined DataFrame.
    """
    records: list[dict] = []

    for label in PRIORITY_LABELS:
        print(f"Fetching issues for label: {label}")
        issues = fetch_issues_for_label(label)

        for issue in issues:
            label_names = [l["name"] for l in issue.get("labels", [])]
            priority = map_priority(label_names)

            if priority is None:
                continue  # shouldn't happen since we queried by label, but safe to guard

            records.append({
                "id": issue["id"],
                "title": issue.get("title", ""),
                "body": issue.get("body") or "",
                "num_comments": issue.get("comments", 0),
                "labels": label_names,
                "num_labels": len(label_names),
                "author_association": issue.get("author_association", "NONE"),
                "created_at": issue.get("created_at"),
                "closed_at": issue.get("closed_at"),
                "priority": priority,
            })

    df = pd.DataFrame(records)
    print(f"\nTotal issues collected: {len(df)}")
    print(df["priority"].value_counts())
    return df


if __name__ == "__main__":
    df = collect_all_issues()
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/github_issues_raw.csv", index=False)
    print("Saved to data/raw/github_issues_raw.csv")
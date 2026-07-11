"""
Test Gmail search for recruiter emails. Prints matching thread subjects/senders.
Run: conda run -n recruiter-tracker python search_test.py
"""
import re
import time
from email.utils import parsedate
from auth import get_gmail_service

# Tier 1: definitive recruiter signals (LinkedIn InMail + ATS platforms)
_TIER1 = (
    "from:hit-reply@linkedin.com OR from:inmail-hit-reply@linkedin.com "
    "OR from:greenhouse.io OR from:lever.co OR from:ashbyhq.com "
    "OR from:workday.com OR from:smartrecruiters.com OR from:recruitenclave.org "
    "OR from:icims.com OR from:jobvite.com OR from:breezy.hr "
)

# Tier 2: keyword signals — must appear in subject (much stricter than body keywords)
_TIER2 = (
    "subject:(\"software engineer\" OR \"ml engineer\" OR \"open role\" "
    "OR \"job opportunity\" OR \"founding engineer\" OR \"engineering role\" "
    "OR \"i wanted to reach out\" OR \"I came across your profile\") "
)

# Domains to always exclude (newsletters, job-prep, church, alerts, etc.)
_EXCLUDE = (
    "-from:tldrnewsletter.com "
    "-from:substack.com "
    "-from:skool.com "
    "-from:tealhq.com "
    "-from:jointaro.com "
    "-from:formation.dev "
    "-from:glassdoor.com "
    "-from:noreply@linkedin.com "
    "-from:jobalerts-noreply@linkedin.com "
    "-from:groups-noreply@linkedin.com "
    "-from:careers.linkedin.com "
    "-label:promotions "
)

RECRUITER_QUERY = f"({_TIER1} OR {_TIER2}) {_EXCLUDE}"

# Normalize a subject for dedup: strip Re/Fwd prefixes, [UPDATED], leading punct
_STRIP = re.compile(r"^\s*(re|fwd?|fw|\[updated\]|\[re\])[:\s]+", re.IGNORECASE)
_BRACKET = re.compile(r"^\[.*?\]\s*")

def normalize_subject(subject):
    s = subject.strip()
    while True:
        s2 = _STRIP.sub("", s).strip()
        s2 = _BRACKET.sub("", s2).strip()
        if s2 == s:
            break
        s = s2
    return s.lower()


def parse_timestamp(date_str):
    """Parse RFC 2822 date string to a sortable integer timestamp."""
    try:
        t = parsedate(date_str)
        return int(time.mktime(t)) if t else 0
    except Exception:
        return 0


def sender_key(from_header):
    """Extract email address from 'Name <email>' or plain 'email'."""
    m = re.search(r"<([^>]+)>", from_header)
    return (m.group(1) if m else from_header).strip().lower()


def search_recruiter_emails(max_results=100):
    service = get_gmail_service()
    results = service.users().threads().list(
        userId="me",
        q=RECRUITER_QUERY,
        maxResults=max_results,
    ).execute()

    threads = results.get("threads", [])

    # Fetch metadata for all threads
    rows = []
    for thread in threads:
        t = service.users().threads().get(
            userId="me", id=thread["id"], format="metadata",
            metadataHeaders=["From", "Subject", "Date"],
        ).execute()
        # Use the first (oldest) message for From/Subject, last for most-recent date
        first_msg = t["messages"][0]
        last_msg = t["messages"][-1]
        headers = {h["name"]: h["value"] for h in first_msg["payload"]["headers"]}
        last_headers = {h["name"]: h["value"] for h in last_msg["payload"]["headers"]}
        rows.append({
            "thread_id": thread["id"],
            "from": headers.get("From", ""),
            "subject": headers.get("Subject", "(no subject)"),
            "date": last_headers.get("Date", ""),
            "timestamp": parse_timestamp(last_headers.get("Date", "")),
            "msg_count": len(t["messages"]),
        })

    # Deduplicate: same sender email + normalized subject → keep latest
    seen = {}
    for row in rows:
        key = (sender_key(row["from"]), normalize_subject(row["subject"]))
        if key not in seen:
            seen[key] = row
        else:
            if row["timestamp"] > seen[key]["timestamp"]:
                seen[key] = row

    deduped = sorted(seen.values(), key=lambda r: r["timestamp"], reverse=True)
    print(f"Raw threads: {len(rows)}  →  after dedup: {len(deduped)}\n")

    for row in deduped:
        replies = f"  [{row['msg_count']} msgs]" if row["msg_count"] > 1 else ""
        date_display = row["date"][:16] if row["date"] else "unknown"
        print(f"  [{date_display}]{replies} {row['from']}")
        print(f"    {row['subject']}")
        print()


if __name__ == "__main__":
    search_recruiter_emails()

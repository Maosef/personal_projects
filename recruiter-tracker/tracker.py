"""
Recruiter email tracker — SQLite-backed CLI.

Commands:
  python tracker.py scan [--days N] [--max N]   fetch emails, upsert DB
  python tracker.py enrich [--all] [--dry-run]  LLM-extract company/role/salary
  python tracker.py list [--status STATUS]       show tracked threads
  python tracker.py update <id> --status STATUS [--notes TEXT]
  python tracker.py stats                        summary by status

Proxy note: scan/enrich reach Gmail; auth.py auto-sets NO_PROXY for Google hosts
so they bypass an Anthropic-only proxy while Claude still routes through it. Pass
--reauth-safe to scan/enrich to print this behavior and the off-network fallback.
"""
import argparse
import base64
import os
import re
import sqlite3
import time
from email.utils import parsedate
from pathlib import Path

import json
import subprocess
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic
from auth import get_gmail_service

DB_PATH = Path(__file__).parent / "recruiter.db"

STATUSES = ["new", "replied", "screening", "interviewing", "offer", "declined", "ghosted"]

_REAUTH_NOTE = (
    "reauth-safe: NO_PROXY is auto-set for Google hosts (see auth.py), so Gmail bypasses\n"
    "the Anthropic-only proxy while Claude still uses it. A stale access token is refreshed\n"
    "silently via the saved refresh_token — no browser needed. If Gmail still can't be\n"
    "reached, your network has no direct route to Google: run this off the corporate\n"
    "network (home wifi / personal hotspot).\n"
)

# ── Gmail query ────────────────────────────────────────────────────────────────

_TIER1 = (
    "from:hit-reply@linkedin.com OR from:inmail-hit-reply@linkedin.com "
    "OR from:greenhouse.io OR from:lever.co OR from:ashbyhq.com "
    "OR from:workday.com OR from:smartrecruiters.com OR from:recruitenclave.org "
    "OR from:icims.com OR from:jobvite.com OR from:breezy.hr "
)
_TIER2 = (
    "subject:(\"software engineer\" OR \"ml engineer\" OR \"open role\" "
    "OR \"job opportunity\" OR \"founding engineer\" OR \"engineering role\" "
    "OR \"i wanted to reach out\" OR \"I came across your profile\" "
    "OR \"came across your background\" OR \"quick question\" "
    "OR \"new opportunity\" OR \"exciting opportunity\" OR \"interview\" "
    "OR \"your experience\" OR \"your background\" OR \"reach out\") "
)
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
)

def build_query(days=None):
    date_filter = f"newer_than:{days}d " if days else ""
    return f"{date_filter}({_TIER1} OR {_TIER2}) {_EXCLUDE}"


# ── Parsing helpers ────────────────────────────────────────────────────────────

_STRIP_RE = re.compile(r"^\s*(re|fwd?|fw|\[updated\]|\[re\])[:\s]+", re.IGNORECASE)
_BRACKET_RE = re.compile(r"^\[.*?\]\s*")
_MSG_REPLIED_RE = re.compile(r"^message replied:\s*", re.IGNORECASE)


def normalize_subject(subject):
    s = subject.strip()
    while True:
        s2 = _MSG_REPLIED_RE.sub("", s).strip()
        s2 = _STRIP_RE.sub("", s2).strip()
        s2 = _BRACKET_RE.sub("", s2).strip()
        if s2 == s:
            break
        s = s2
    return s.lower()


def parse_from(from_header):
    """Return (name, email) from a From header."""
    m = re.match(r"^(.*?)\s*<([^>]+)>", from_header)
    if m:
        return m.group(1).strip().strip('"'), m.group(2).strip().lower()
    return "", from_header.strip().lower()


def parse_timestamp(date_str):
    try:
        t = parsedate(date_str)
        return int(time.mktime(t)) if t else 0
    except Exception:
        return 0


def extract_company_role(subject, from_email):
    """Best-effort extraction from subject. Returns (company, role) strings or empty."""
    clean = normalize_subject(subject)

    # "Role at/with/@ Company" patterns
    m = re.search(r"@\s*([A-Za-z0-9 .]+?)(?:\s*[-|!?]|$)", subject, re.IGNORECASE)
    company = m.group(1).strip() if m else ""

    if not company:
        m = re.search(r"\b(?:at|with|for|join)\s+([A-Z][A-Za-z0-9 .]{1,30}?)(?:\s*[-|!?]|$)", subject)
        company = m.group(1).strip() if m else ""

    # Use sender domain as fallback company hint
    if not company:
        domain = from_email.split("@")[-1] if "@" in from_email else ""
        if domain and domain not in ("hit-reply@linkedin.com", "linkedin.com", "inmail-hit-reply@linkedin.com"):
            company = domain.split(".")[0].title()

    # Role is often the first segment of a dash-separated subject
    parts = re.split(r"\s*[-|]\s*", clean)
    role = parts[0].strip().title() if parts else ""

    return company[:100], role[:150]


# ── Database ───────────────────────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS threads (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            gmail_thread_id TEXT UNIQUE NOT NULL,
            subject         TEXT,
            recruiter_name  TEXT,
            recruiter_email TEXT,
            company         TEXT,
            role            TEXT,
            salary_range    TEXT DEFAULT '',
            first_contact   INTEGER,
            last_activity   INTEGER,
            msg_count       INTEGER DEFAULT 1,
            status          TEXT DEFAULT 'new',
            notes           TEXT DEFAULT '',
            llm_processed   INTEGER DEFAULT 0,
            created_at      INTEGER,
            updated_at      INTEGER
        )
    """)
    # migrate existing DBs that predate these columns
    for col, definition in [
        ("salary_range",  "TEXT DEFAULT ''"),
        ("llm_processed", "INTEGER DEFAULT 0"),
        ("score",         "INTEGER DEFAULT NULL"),
        ("score_reason",  "TEXT DEFAULT ''"),
    ]:
        try:
            conn.execute(f"ALTER TABLE threads ADD COLUMN {col} {definition}")
        except sqlite3.OperationalError:
            pass  # column already exists
    conn.commit()
    conn.close()


def upsert_thread(conn, row):
    now = int(time.time())
    existing = conn.execute(
        "SELECT id, status FROM threads WHERE gmail_thread_id = ?",
        (row["gmail_thread_id"],)
    ).fetchone()

    if existing:
        conn.execute("""
            UPDATE threads
            SET subject=?, recruiter_name=?, recruiter_email=?, company=?, role=?,
                last_activity=?, msg_count=?, updated_at=?
            WHERE gmail_thread_id=?
        """, (
            row["subject"], row["recruiter_name"], row["recruiter_email"],
            row["company"], row["role"],
            row["last_activity"], row["msg_count"], now,
            row["gmail_thread_id"],
        ))
        return "updated"
    else:
        conn.execute("""
            INSERT INTO threads
              (gmail_thread_id, subject, recruiter_name, recruiter_email,
               company, role, first_contact, last_activity, msg_count,
               status, notes, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            row["gmail_thread_id"], row["subject"], row["recruiter_name"], row["recruiter_email"],
            row["company"], row["role"],
            row["first_contact"], row["last_activity"], row["msg_count"],
            "new", "", now, now,
        ))
        return "inserted"


# ── Email body extraction ──────────────────────────────────────────────────────

def _decode_part(data):
    return base64.urlsafe_b64decode(data + "==").decode("utf-8", errors="replace")


def _walk_parts(payload):
    """Recursively extract text/plain content from a MIME payload."""
    mime = payload.get("mimeType", "")
    if mime == "text/plain":
        body_data = payload.get("body", {}).get("data", "")
        return _decode_part(body_data) if body_data else ""
    if mime.startswith("multipart/"):
        for part in payload.get("parts", []):
            # skip attachments — only recurse into inline parts
            disposition = ""
            for h in part.get("headers", []):
                if h["name"].lower() == "content-disposition":
                    disposition = h["value"].lower()
            if "attachment" in disposition:
                continue
            text = _walk_parts(part)
            if text:
                return text
    return ""


def get_email_body(service, thread_id, max_chars=3000):
    """Return plain-text body of the first message in a thread, truncated."""
    t = service.users().threads().get(
        userId="me", id=thread_id, format="full",
        fields="messages/payload",
    ).execute()
    for msg in t["messages"]:
        text = _walk_parts(msg["payload"])
        if text.strip():
            return text[:max_chars]
    return ""


# ── LLM extraction ─────────────────────────────────────────────────────────────

_EXTRACT_TOOL = {
    "name": "extract_recruiter_info",
    "description": "Extract structured info from a recruiter email.",
    "input_schema": {
        "type": "object",
        "properties": {
            "is_recruiter": {
                "type": "boolean",
                "description": "True if this is a recruiter/job outreach email.",
            },
            "company": {
                "type": "string",
                "description": "The hiring company (not the recruiter's agency). Empty string if unknown.",
            },
            "role": {
                "type": "string",
                "description": "Job title/role being offered. Empty string if unknown.",
            },
            "salary_range": {
                "type": "string",
                "description": "Compensation range mentioned (e.g. '$200k-$250k', '$180k base'). Empty string if not mentioned.",
            },
            "recruiter_name": {
                "type": "string",
                "description": "Full name of the recruiter from the email signature, if clearer than the From header.",
            },
        },
        "required": ["is_recruiter", "company", "role", "salary_range", "recruiter_name"],
    },
}


_APPLE_TOKEN_HELPER = Path.home() / ".claude/apple/get-apple-token.sh"


def _get_anthropic_client():
    # Standard API key takes priority
    if os.environ.get("ANTHROPIC_API_KEY"):
        return anthropic.Anthropic()

    # Try Claude Code's local proxy — works whenever Claude Code is running,
    # regardless of whether ANTHROPIC_BASE_URL is set in this shell
    proxy_url = os.environ.get("ANTHROPIC_BASE_URL", "http://localhost:3589")
    if "localhost" in proxy_url:
        try:
            with urllib.request.urlopen(f"{proxy_url}/api/token", timeout=2) as resp:
                token = json.loads(resp.read()).get("token", "")
            if token:
                return anthropic.Anthropic(api_key=token, base_url=proxy_url)
        except Exception:
            pass

    # Fall back: call Apple token helper and hit the real API as Bearer
    if _APPLE_TOKEN_HELPER.exists():
        result = subprocess.run(
            [str(_APPLE_TOKEN_HELPER)], capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0 and result.stdout.strip():
            return anthropic.Anthropic(auth_token=result.stdout.strip())

    return anthropic.Anthropic()  # will fail with a clear auth error


def llm_extract(subject, from_header, body, client=None):
    """Call Claude to extract structured recruiter info. Returns dict or None on failure."""
    if client is None:
        client = _get_anthropic_client()
    prompt = (
        f"From: {from_header}\n"
        f"Subject: {subject}\n\n"
        f"{body}\n\n"
        "Extract recruiter info using the tool."
    )
    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=512,
            tools=[_EXTRACT_TOOL],
            tool_choice={"type": "tool", "name": "extract_recruiter_info"},
            messages=[{"role": "user", "content": prompt}],
        )
        for block in response.content:
            if block.type == "tool_use" and block.name == "extract_recruiter_info":
                return block.input
    except Exception as e:
        print(f"  LLM error: {e}")
    return None


# ── Commands ───────────────────────────────────────────────────────────────────

def cmd_enrich(args):
    if getattr(args, "reauth_safe", False):
        print(_REAUTH_NOTE, flush=True)
    init_db()
    print("Connecting to Gmail...", flush=True)
    service = get_gmail_service()
    conn = get_db()

    where = "WHERE llm_processed = 0" if not args.all else ""
    rows = conn.execute(f"SELECT id, gmail_thread_id, subject, recruiter_name, recruiter_email FROM threads {where} ORDER BY last_activity DESC").fetchall()
    conn.close()

    if not rows:
        print("Nothing to enrich.")
        return

    if args.limit:
        rows = rows[:args.limit]

    print(f"Enriching {len(rows)} thread(s) with Claude {'(dry run)' if args.dry_run else ''}...\n", flush=True)

    _print_lock = threading.Lock()
    _gmail_sem = threading.Semaphore(4)  # httplib2 isn't safe with >4-6 concurrent SSL conns
    _claude = _get_anthropic_client()    # create once so the JWT doesn't expire mid-run

    def fetch_body(thread_id):
        for attempt in range(3):
            try:
                with _gmail_sem:
                    return get_email_body(service, thread_id)
            except Exception as e:
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))
        return ""

    def process_one(r):
        row_id = r["id"]
        subject = r["subject"]
        from_header = f"{r['recruiter_name']} <{r['recruiter_email']}>" if r["recruiter_name"] else r["recruiter_email"]

        body = fetch_body(r["gmail_thread_id"])
        if not body.strip():
            with _print_lock:
                print(f"  [{row_id}] {subject[:55]} → no body, skipping", flush=True)
            return "skipped"

        result = llm_extract(subject, from_header, body, client=_claude)
        if not result:
            with _print_lock:
                print(f"  [{row_id}] {subject[:55]} → LLM failed", flush=True)
            return "skipped"

        if not result.get("is_recruiter"):
            with _print_lock:
                print(f"  [{row_id}] {subject[:55]} → not recruiter", flush=True)
            if not args.dry_run:
                c = get_db()
                c.execute("UPDATE threads SET status='declined', llm_processed=1, updated_at=? WHERE id=?",
                          (int(time.time()), row_id))
                c.commit(); c.close()
            return "ok"

        company = result.get("company") or ""
        role    = result.get("role") or ""
        salary  = result.get("salary_range") or ""
        name    = result.get("recruiter_name") or r["recruiter_name"] or ""
        with _print_lock:
            print(f"  [{row_id}] {subject[:40]:<42} {company or '?':<20} {role or '?':<22} {salary or ''}", flush=True)

        if not args.dry_run:
            c = get_db()
            c.execute("""UPDATE threads SET company=?, role=?, salary_range=?, recruiter_name=?,
                         llm_processed=1, updated_at=? WHERE id=?""",
                      (company, role, salary, name, int(time.time()), row_id))
            c.commit(); c.close()
        return "ok"

    ok = skipped = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = {pool.submit(process_one, r): r for r in rows}
        for fut in as_completed(futures):
            try:
                outcome = fut.result()
            except Exception as e:
                outcome = "skipped"
                r = futures[fut]
                with _print_lock:
                    print(f"  [{r['id']}] error: {e}", flush=True)
            if outcome == "ok":
                ok += 1
            else:
                skipped += 1

    print(f"\nDone: {ok} enriched, {skipped} skipped")


def cmd_scan(args):
    if getattr(args, "reauth_safe", False):
        print(_REAUTH_NOTE, flush=True)
    init_db()
    service = get_gmail_service()
    query = build_query(days=args.days)
    print(f"Querying Gmail (max {args.max} threads)...")

    results = service.users().threads().list(
        userId="me", q=query, maxResults=args.max,
    ).execute()
    threads = results.get("threads", [])
    print(f"Found {len(threads)} raw threads from Gmail")

    seen_keys = {}
    rows = []
    for thread in threads:
        t = service.users().threads().get(
            userId="me", id=thread["id"], format="metadata",
            metadataHeaders=["From", "Subject", "Date"],
        ).execute()
        first_msg = t["messages"][0]
        last_msg = t["messages"][-1]
        first_h = {h["name"]: h["value"] for h in first_msg["payload"]["headers"]}
        last_h = {h["name"]: h["value"] for h in last_msg["payload"]["headers"]}

        subject = first_h.get("Subject", "(no subject)")
        from_header = first_h.get("From", "")
        recruiter_name, recruiter_email = parse_from(from_header)
        company, role = extract_company_role(subject, recruiter_email)

        dedup_key = (recruiter_email, normalize_subject(subject))
        ts = parse_timestamp(last_h.get("Date", ""))

        row = {
            "gmail_thread_id": thread["id"],
            "subject": subject,
            "recruiter_name": recruiter_name,
            "recruiter_email": recruiter_email,
            "company": company,
            "role": role,
            "first_contact": parse_timestamp(first_h.get("Date", "")),
            "last_activity": ts,
            "msg_count": len(t["messages"]),
        }

        if dedup_key not in seen_keys or ts > seen_keys[dedup_key]["last_activity"]:
            seen_keys[dedup_key] = row

    rows = list(seen_keys.values())
    print(f"After dedup: {len(rows)} threads")

    conn = get_db()
    inserted = updated = 0
    for row in rows:
        result = upsert_thread(conn, row)
        if result == "inserted":
            inserted += 1
        else:
            updated += 1
    conn.commit()
    conn.close()
    print(f"DB: {inserted} new, {updated} updated → {DB_PATH}")


# ── Ranking ────────────────────────────────────────────────────────────────────

_SCORE_TOOL = {
    "name": "score_opportunity",
    "description": "Score a recruiter outreach on how worth pursuing it is.",
    "input_schema": {
        "type": "object",
        "properties": {
            "score": {
                "type": "integer",
                "description": "1–10. 9-10: top-tier company + great role + competitive pay. 7-8: strong opportunity. 5-6: decent but generic. 3-4: low signal / agency spam. 1-2: irrelevant or fake.",
            },
            "reason": {
                "type": "string",
                "description": "One sentence: what drove the score (company, role quality, salary signal, message specificity).",
            },
        },
        "required": ["score", "reason"],
    },
}


def llm_score(company, role, salary_range, subject, recruiter_email, client=None):
    """Ask Claude to score an opportunity 1–10. Returns (score, reason) or (None, None)."""
    if client is None:
        client = _get_anthropic_client()
    prompt = (
        f"Company: {company or 'unknown'}\n"
        f"Role: {role or 'unknown'}\n"
        f"Salary: {salary_range or 'not mentioned'}\n"
        f"Subject: {subject}\n"
        f"Recruiter email domain: {recruiter_email.split('@')[-1] if '@' in recruiter_email else recruiter_email}\n\n"
        "Score this recruiter outreach for a senior ML/AI engineer (5+ yoe, based in SF, "
        "interested in founding/senior IC roles at high-quality companies, not staffing agencies)."
    )
    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=256,
            tools=[_SCORE_TOOL],
            tool_choice={"type": "tool", "name": "score_opportunity"},
            messages=[{"role": "user", "content": prompt}],
        )
        for block in response.content:
            if block.type == "tool_use" and block.name == "score_opportunity":
                return block.input.get("score"), block.input.get("reason", "")
    except Exception as e:
        print(f"  score error: {e}", flush=True)
    return None, None


def cmd_rank(args):
    init_db()
    conn = get_db()
    cutoff = int(time.time()) - args.days * 86400
    where_parts = ["llm_processed = 1", "status != 'declined'", f"last_activity >= {cutoff}"]
    if not args.all:
        where_parts.append("score IS NULL")
    where = "WHERE " + " AND ".join(where_parts)
    rows = conn.execute(
        f"SELECT id, subject, recruiter_email, company, role, salary_range FROM threads {where} ORDER BY last_activity DESC"
    ).fetchall()
    conn.close()

    if not rows:
        print("No enriched threads to rank (try --all to re-score).")
        return

    print(f"Scoring {len(rows)} thread(s) over last {args.days}d {'(dry run)' if args.dry_run else ''}...\n", flush=True)

    _print_lock = threading.Lock()
    _claude = _get_anthropic_client()

    def score_one(r):
        score, reason = llm_score(r["company"], r["role"], r["salary_range"], r["subject"], r["recruiter_email"] or "", client=_claude)
        if score is None:
            return None
        with _print_lock:
            bar = "█" * score + "░" * (10 - score)
            print(f"  {score:>2}/10 {bar}  {(r['company'] or '?'):<20} {(r['role'] or '?'):<28} {reason}", flush=True)
        if not args.dry_run:
            c = get_db()
            c.execute("UPDATE threads SET score=?, score_reason=?, updated_at=? WHERE id=?",
                      (score, reason, int(time.time()), r["id"]))
            c.commit(); c.close()
        return score

    scores = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(score_one, r): r for r in rows}
        for fut in as_completed(futures):
            try:
                s = fut.result()
                if s is not None:
                    scores.append(s)
            except Exception as e:
                r = futures[fut]
                with _print_lock:
                    print(f"  [{r['id']}] error: {e}", flush=True)

    if scores:
        print(f"\nScored {len(scores)} threads — avg {sum(scores)/len(scores):.1f}/10")


def cmd_list(args):
    init_db()
    conn = get_db()
    where_parts = []
    params = []
    if args.status:
        where_parts.append("status = ?")
        params.append(args.status)
    if args.days:
        cutoff = int(time.time()) - args.days * 86400
        where_parts.append(f"last_activity >= {cutoff}")
    where = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
    order = "ORDER BY score DESC, last_activity DESC" if args.by_score else "ORDER BY last_activity DESC"
    rows = conn.execute(f"SELECT * FROM threads {where} {order}", params).fetchall()
    conn.close()

    if not rows:
        print("No threads found.")
        return

    print(f"\n{'Sc':<4} {'ID':<4} {'Date':<12} {'Status':<12} {'Company':<20} {'Role':<28} {'Salary':<16} {'Reason'}")
    print("-" * 130)
    for r in rows:
        date_str = time.strftime("%Y-%m-%d", time.localtime(r["last_activity"])) if r["last_activity"] else "unknown"
        company  = (r["company"] or "")[:18]
        role     = (r["role"] or "")[:26]
        salary   = (r["salary_range"] or "")[:14]
        score    = f"{r['score']}/10" if r["score"] is not None else "  —  "
        reason   = (r["score_reason"] or "")[:50]
        llm      = "" if r["llm_processed"] else " *"
        msgs     = f"[{r['msg_count']}]" if r["msg_count"] > 1 else ""
        print(f"{score:<4} {r['id']:<4} {date_str:<12} {r['status']:<12} {company:<20} {role:<28} {salary:<16} {reason}{msgs}{llm}")
    print(f"\n{len(rows)} thread(s)")


def cmd_update(args):
    init_db()
    conn = get_db()
    row = conn.execute("SELECT id FROM threads WHERE id = ?", (args.id,)).fetchone()
    if not row:
        print(f"No thread with id={args.id}")
        conn.close()
        return

    updates = {"updated_at": int(time.time())}
    if args.status:
        if args.status not in STATUSES:
            print(f"Invalid status. Choose from: {', '.join(STATUSES)}")
            conn.close()
            return
        updates["status"] = args.status
    if args.notes is not None:
        updates["notes"] = args.notes
    if args.company is not None:
        updates["company"] = args.company
    if args.role is not None:
        updates["role"] = args.role

    set_clause = ", ".join(f"{k}=?" for k in updates)
    conn.execute(
        f"UPDATE threads SET {set_clause} WHERE id=?",
        list(updates.values()) + [args.id],
    )
    conn.commit()
    conn.close()
    print(f"Updated thread {args.id}")


def cmd_stats(args):
    init_db()
    conn = get_db()
    rows = conn.execute(
        "SELECT status, COUNT(*) as n FROM threads GROUP BY status ORDER BY n DESC"
    ).fetchall()
    total = conn.execute("SELECT COUNT(*) FROM threads").fetchone()[0]
    conn.close()

    print(f"\nTotal tracked: {total}\n")
    for r in rows:
        bar = "█" * r["n"]
        print(f"  {r['status']:<14} {r['n']:>3}  {bar}")
    print()


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Recruiter email tracker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="Fetch emails and upsert to DB")
    p_scan.add_argument("--days", type=int, default=None, help="Only fetch emails from last N days")
    p_scan.add_argument("--max", type=int, default=200, help="Max Gmail threads to fetch (default 200)")
    p_scan.add_argument("--reauth-safe", action="store_true", help="Print proxy/re-auth behavior + off-network fallback note")

    p_enrich = sub.add_parser("enrich", help="LLM-extract company/role/salary for unprocessed threads")
    p_enrich.add_argument("--all", action="store_true", help="Re-process already-enriched threads too")
    p_enrich.add_argument("--dry-run", action="store_true", help="Print results without writing to DB")
    p_enrich.add_argument("--limit", type=int, default=None, help="Process at most N threads")
    p_enrich.add_argument("--reauth-safe", action="store_true", help="Print proxy/re-auth behavior + off-network fallback note")

    p_list = sub.add_parser("list", help="List tracked threads")
    p_list.add_argument("--status", choices=STATUSES, help="Filter by status")
    p_list.add_argument("--days", type=int, default=None, help="Only show threads from last N days")
    p_list.add_argument("--by-score", action="store_true", help="Sort by score descending")

    p_rank = sub.add_parser("rank", help="AI-score enriched threads")
    p_rank.add_argument("--days", type=int, default=30, help="Only rank threads from last N days (default 30)")
    p_rank.add_argument("--all", action="store_true", help="Re-score already-scored threads")
    p_rank.add_argument("--dry-run", action="store_true", help="Print scores without writing to DB")

    p_upd = sub.add_parser("update", help="Update a thread")
    p_upd.add_argument("id", type=int)
    p_upd.add_argument("--status", choices=STATUSES)
    p_upd.add_argument("--notes", type=str)
    p_upd.add_argument("--company", type=str)
    p_upd.add_argument("--role", type=str)

    sub.add_parser("stats", help="Show status summary")

    args = parser.parse_args()
    {"scan": cmd_scan, "enrich": cmd_enrich, "list": cmd_list, "rank": cmd_rank, "update": cmd_update, "stats": cmd_stats}[args.cmd](args)


if __name__ == "__main__":
    main()

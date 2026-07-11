"""Build a multi-sheet .xlsx from recruiter.db: Open / Closed-Ended / Pending."""
import sqlite3
import time
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

DB = Path(__file__).parent / "recruiter.db"
OUT = Path(__file__).parent / "recruiter_opportunities.xlsx"

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(bold=True, color="FFFFFF")
WRAP = Alignment(vertical="top", wrap_text=True)


def fdate(ts):
    return time.strftime("%Y-%m-%d", time.localtime(ts)) if ts else ""


def categorize_ended(status, score, reason, subject):
    """Return (category, detail) explaining why a row is closed/ended."""
    r = (reason or "").lower()
    if status == "declined":
        return ("Not a real opportunity",
                "Auto-filtered as job alert / notification / verification / newsletter "
                "(not direct recruiter outreach)")
    # scored <= 5, status still 'new'
    if any(k in r for k in ("staffing agency", "agency", " w2", "w2 ", "contract", "artech",
                            "mindlance", "pro-unlimited", "insight global", "selby jennings",
                            "intermediary", "hourly", "$74", "$80/hr")):
        return ("Staffing agency / contract", reason)
    if any(k in r for k in ("mismatch", "not ml", "c++", "quant software", "full stack",
                            "erlang", "content onboarding", "embedded", "secret cleared",
                            "not ml/ai", "nyc", "location mismatch")):
        return ("Role / location mismatch", reason)
    if any(k in r for k in ("below-market", "below market", "low hourly", "below market rate")):
        return ("Below-market comp", reason)
    return ("Generic / low-signal outreach", reason)


def style_and_size(ws, widths):
    # header row styling
    for col, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col)].width = w
    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    # wrap body cells
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = WRAP


conn = sqlite3.connect(DB)
conn.row_factory = sqlite3.Row
rows = conn.execute("SELECT * FROM threads").fetchall()
conn.close()

open_rows, closed_rows, pending_rows = [], [], []
for r in rows:
    status, score = r["status"], r["score"]
    if status != "declined" and score is None:
        pending_rows.append(r)
    elif status != "declined" and score is not None and score >= 6:
        open_rows.append(r)
    else:
        closed_rows.append(r)

open_rows.sort(key=lambda r: (-(r["score"] or 0), -(r["last_activity"] or 0)))
closed_rows.sort(key=lambda r: (-(r["score"] or 0), -(r["last_activity"] or 0)))
pending_rows.sort(key=lambda r: -(r["last_activity"] or 0))

wb = Workbook()

# ── Sheet 1: Open Opportunities ──────────────────────────────────────────────
ws = wb.active
ws.title = "Open Opportunities"
ws.append(["Score", "Company", "Role", "Salary", "Last Activity", "Status",
           "Recruiter", "Recruiter Email", "Why It Scored", "Notes (yours)",
           "Subject", "Gmail Thread ID"])
for r in open_rows:
    ws.append([
        f"{r['score']}/10", r["company"] or "", r["role"] or "", r["salary_range"] or "",
        fdate(r["last_activity"]), r["status"], r["recruiter_name"] or "",
        r["recruiter_email"] or "", r["score_reason"] or "", "",
        r["subject"] or "", r["gmail_thread_id"],
    ])
style_and_size(ws, [7, 20, 28, 16, 13, 12, 20, 30, 60, 24, 40, 18])

# ── Sheet 2: Closed / Ended ──────────────────────────────────────────────────
ws2 = wb.create_sheet("Closed - Ended")
ws2.append(["Ended Reason", "Detail", "Score", "Company", "Role", "Salary",
            "Last Activity", "Original Status", "Subject", "Gmail Thread ID"])
for r in closed_rows:
    cat, detail = categorize_ended(r["status"], r["score"], r["score_reason"], r["subject"])
    ws2.append([
        cat, detail, f"{r['score']}/10" if r["score"] is not None else "—",
        r["company"] or "", r["role"] or "", r["salary_range"] or "",
        fdate(r["last_activity"]), r["status"], r["subject"] or "", r["gmail_thread_id"],
    ])
style_and_size(ws2, [28, 60, 7, 20, 26, 16, 13, 14, 40, 18])

# ── Sheet 3: Pending (needs re-enrich) ───────────────────────────────────────
ws3 = wb.create_sheet("Pending - Needs Enrich")
ws3.append(["Last Activity", "Subject", "Recruiter", "Recruiter Email",
            "Note", "Gmail Thread ID"])
for r in pending_rows:
    ws3.append([
        fdate(r["last_activity"]), r["subject"] or "", r["recruiter_name"] or "",
        r["recruiter_email"] or "",
        "Not yet processed — Gmail was unreachable; re-run enrich after re-auth",
        r["gmail_thread_id"],
    ])
style_and_size(ws3, [13, 45, 22, 30, 50, 18])

wb.save(OUT)
print(f"Wrote {OUT}")
print(f"  Open Opportunities:     {len(open_rows)}")
print(f"  Closed / Ended:         {len(closed_rows)}")
print(f"  Pending (needs enrich): {len(pending_rows)}")

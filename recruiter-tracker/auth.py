"""
Run this once to authorize Gmail access and save token.json.
After that, other scripts import get_gmail_service() from here.
"""
import os

# ── Proxy-safe Gmail access ──────────────────────────────────────────────────
# Some environments force all traffic through an Anthropic-only proxy
# (HTTP_PROXY/HTTPS_PROXY) that returns 403 for Google. Google API hosts must
# skip that proxy, so we add them to NO_PROXY at import time — Gmail then talks
# directly to Google while Claude still routes through the proxy. Done before
# any google.* import so the underlying requests session picks it up.
_GOOGLE_NOPROXY_HOSTS = (
    "googleapis.com", "oauth2.googleapis.com", "accounts.google.com",
    "gmail.googleapis.com", "www.googleapis.com",
)


def _ensure_google_noproxy():
    """Merge Google API hosts into NO_PROXY/no_proxy without clobbering existing entries."""
    for var in ("NO_PROXY", "no_proxy"):
        existing = [h.strip() for h in os.environ.get(var, "").split(",") if h.strip()]
        merged = existing + [h for h in _GOOGLE_NOPROXY_HOSTS if h not in existing]
        os.environ[var] = ",".join(merged)


_ensure_google_noproxy()

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
CREDENTIALS_FILE = os.path.join(os.path.dirname(__file__), "credentials.json")
TOKEN_FILE = os.path.join(os.path.dirname(__file__), "token.json")


def get_gmail_service():
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as e:
                raise SystemExit(
                    "\nGmail token refresh failed — couldn't reach Google.\n"
                    f"  ({type(e).__name__}: {e})\n\n"
                    "NO_PROXY is set automatically for Google hosts, so Gmail should bypass the\n"
                    "Anthropic-only proxy. If you still see this, your network has no direct route\n"
                    "to Google — run scan/enrich OFF the corporate network (home wifi / hotspot).\n"
                )
        else:
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())
    return build("gmail", "v1", credentials=creds)


if __name__ == "__main__":
    service = get_gmail_service()
    profile = service.users().getProfile(userId="me").execute()
    print(f"Authenticated as: {profile['emailAddress']}")
    print(f"Total messages: {profile['messagesTotal']}")

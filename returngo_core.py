"""
ReturnGO Core Library
=====================

This module contains the shared business logic, API clients, data models,
and utility functions used by both the single-store (Levi's) and multi-store
(Bounty Brands) Streamlit dashboards.

By centralizing this code, we adhere to the DRY (Don't Repeat Yourself)
principle, making the applications easier to maintain, debug, and extend.

Core Components:
  - Data Models: UserSettings, PerformanceMetrics.
  - API Clients: Functions for interacting with ReturnGO and ParcelNinja APIs.
  - Rate Limiting: A thread-safe rate limiter for API calls.
  - Session Management: Robust, retry-enabled HTTP session factories.
  - Utility Functions: Helpers for date parsing, safe data extraction, etc.
"""

import streamlit as st
import requests
import json
import time
import re
import logging
import html as html_lib
import base64
import threading
import pickle
from pathlib import Path
from datetime import datetime, timedelta, timezone
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Set, Any, Tuple, Mapping

# ─────────────────────────────────────────────
# CORE CONFIGURATION & CONSTANTS
# ─────────────────────────────────────────────

# Dashboard display timezone (explicit GMT+2 as requested)
DISPLAY_TZ = timezone(timedelta(hours=2))
DISPLAY_TZ_NAME = "GMT+2"

# API Base URLs
RG_BASE = "https://api.returngo.ai"
PN_BASE = "https://storeapi.parcelninja.com/api/v1"

# Shared Statuses
ACTIVE_RG_STATUSES = ["Pending", "Approved", "Received"]
COURIER_STATUS_OPTIONS = ["Submitted to Courier", "In Transit", "Delivered", "Courier Cancelled", "No tracking number"]

# Parcelninja Inbound Status metadata
PN_INBOUND_STATUS = {
    200: {"label": "Awaiting Arrival",      "color": "#f59e0b", "emoji": "🚚"},
    201: {"label": "Arrived at Warehouse",  "color": "#3b82f6", "emoji": "📦"},
    202: {"label": "Being Processed",       "color": "#8b5cf6", "emoji": "⚙️"},
    203: {"label": "Processing Complete",   "color": "#10b981", "emoji": "✅"},
    204: {"label": "Complete — Variance",   "color": "#ef4444", "emoji": "⚠️"},
}

# Efficiency Controls
MAX_WORKERS = 3
RG_RPS = 2

# Global Rate Limiting State (shared across threads)
RATE_LIMIT_HIT = threading.Event()
RATE_LIMIT_INFO: Dict[str, Any] = {"remaining": None, "limit": None, "reset": None, "updated_at": None}
RATE_LIMIT_LOCK = threading.Lock()

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# DATA MODELS (DATACLASSES)
# ─────────────────────────────────────────────

@dataclass
class UserSettings:
    """Stores user-specific UI preferences."""
    table_autosize: bool = False
    dark_mode: bool = True
    notifications_enabled: bool = True
    default_page_size: int = 100


@dataclass
class PerformanceMetrics:
    """Stores application performance metrics."""
    api_call_times: list = field(default_factory=list)
    avg_response_time: float = 0.0
    last_sync_duration: float = 0.0
    cache_hit_rate: float = 0.0

# ─────────────────────────────────────────────
# UTILITY & HELPER FUNCTIONS
# ─────────────────────────────────────────────

def api_url(path: str) -> str:
    """Constructs a full ReturnGO API URL from a path."""
    return f"{RG_BASE}{path}"


def safe_get(data: Any, path: str, default=None) -> Any:
    """
    Safely extracts a nested value from a dictionary or list using dot notation.
    Example: safe_get(my_dict, "a.b.0.c")
    """
    if data is None:
        return default
    keys = path.split(".")
    val = data
    for k in keys:
        if isinstance(val, dict):
            val = val.get(k, default)
        elif isinstance(val, (list, tuple)):
            try:
                idx = int(k)
                if 0 <= idx < len(val):
                    val = val[idx]
                else:
                    return default
            except (ValueError, TypeError):
                return default
        else:
            return default
        if val is None:
            return default
    return val


def safe_parse_date_iso(s: Optional[str]) -> Optional[datetime]:
    """Parses an ISO 8601 timestamp string into a timezone-aware datetime object."""
    if not s or not isinstance(s, str):
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def format_date(dt: Optional[datetime], fmt: str = "%Y-%m-%d %H:%M") -> str:
    """Formats a datetime object for display in the standard dashboard timezone (GMT+2)."""
    if not dt:
        return "-"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(DISPLAY_TZ).strftime(fmt)


def compute_days_since(from_date: Optional[datetime]) -> int:
    """Calculates the number of whole days that have passed since a given date."""
    if not from_date:
        return 0
    now_utc = datetime.now(timezone.utc)
    from_date_utc = from_date.astimezone(timezone.utc) if from_date.tzinfo else from_date.replace(tzinfo=timezone.utc)
    return (now_utc - from_date_utc).days


def get_event_date(rma_data: dict, event_name: str) -> Optional[datetime]:
    """Extracts the date for a specific event from the RMA events list."""
    events = rma_data.get("events", []) or safe_get(rma_data, "rmaSummary.events", [])
    for ev in (events or []):
        if ev.get("eventName") == event_name:
            return safe_parse_date_iso(ev.get("eventDate"))
    return None


def get_received_date(rma_data: dict) -> Optional[datetime]:
    """
    Gets the shipment received date, prioritizing the 'SHIPMENT_RECEIVED' event,
    but falling back to the earliest system comment containing 'RECEIVED'.
    """
    event_date = get_event_date(rma_data, "SHIPMENT_RECEIVED")
    if event_date:
        return event_date

    received_comment_dates = []
    for comment in (safe_get(rma_data, "comments", []) or []):
        if "RECEIVED" in str(comment.get("htmlText", "")).upper():
            comment_date = safe_parse_date_iso(comment.get("datetime"))
            if comment_date:
                received_comment_dates.append(comment_date)
    return min(received_comment_dates) if received_comment_dates else None


def get_credit_date(rma_data: dict) -> Optional[datetime]:
    """Extracts the date of the most recent successful credit/refund transaction."""
    credit_dates = []
    for t in (safe_get(rma_data, "transactions", []) or []):
        tt = str(t.get("type", "")).lower()
        ts = str(t.get("status", "")).lower()
        if any(x in tt for x in ("refund", "credit", "reimbursement")) and ts in ("success", "completed", "succeeded"):
            d = safe_parse_date_iso(t.get("createdAt"))
            if d:
                credit_dates.append(d)
    return max(credit_dates) if credit_dates else None


def get_resolution_types(rma_data: dict) -> Set[str]:
    """Gets a set of all unique resolution types from the RMA items."""
    return {i.get("resolutionType") for i in (safe_get(rma_data, "items", []) or []) if i.get("resolutionType")}


def has_tracking_update_comment(rma_data: dict) -> bool:
    """Checks if a comment indicating a tracking update exists."""
    return any("was updated" in str(c.get("htmlText", "")).lower() for c in (safe_get(rma_data, "comments", []) or []))


def get_tracking_number_with_indicator(json_data: dict) -> str:
    """Returns tracking number, adding a '↻' indicator if it has been updated via a comment."""
    shipments = safe_get(json_data, "shipments", [])
    tn = safe_get(shipments[0], "trackingNumber") if shipments else ""
    if tn and has_tracking_update_comment(json_data):
        return f"{tn} ↻"
    return tn or ""


def get_last_rma_update(rma_data: dict) -> str:
    """Retrieves and formats the most recent comment from the RMA timeline."""
    comments = safe_get(rma_data, "comments", []) or []
    if not comments:
        return ""
    latest = max(comments, key=lambda c: safe_parse_date_iso(c.get("datetime")) or datetime.min)
    dt = safe_parse_date_iso(latest.get("datetime"))
    raw = re.sub(r"<[^>]+>", "", latest.get("htmlText", ""))
    plain = html_lib.unescape(raw).strip()[:100]
    prefix = format_date(dt, "%d-%m-%y %H:%M") if dt else ""
    return f"{prefix} - {plain}" if prefix else plain


def is_resolution_actioned(json_data: dict) -> str:
    """Checks for successful transactions or released exchange orders."""
    for t in (safe_get(json_data, "transactions", []) or []):
        if str(t.get("status", "")).lower() in ("success", "completed", "succeeded"):
            return "Yes"
    for eo in (safe_get(json_data, "exchangeOrders", []) or []):
        if eo.get("orderName") and not str(eo.get("orderName")).startswith("#"):
            return "Yes"
    return "No"


def extract_order_name(json_data: dict) -> str:
    """Extracts the order name from multiple possible locations in the RMA JSON."""
    for path in ("rmaSummary.order_name", "orderDetails.order_name"):
        v = safe_get(json_data, path)
        if v:
            return v
    return json_data.get("order_name", "-") or "-"


def extract_customer_name(json_data: dict) -> str:
    """Extracts customer name from shipments, with a fallback to orderDetails."""
    shipments = safe_get(json_data, "shipments", [])
    if shipments:
        name = safe_get(shipments[0], "customerAddress.name")
        if name:
            return name.strip()
    fn = safe_get(json_data, "orderDetails.customer.firstName", "")
    ln = safe_get(json_data, "orderDetails.customer.lastName", "")
    return f"{fn} {ln}".strip() or "-"


def check_for_flagged_comment(json_data: dict) -> bool:
    """Checks if any comment contains the word 'flag'."""
    return any("flag" in str(c.get("htmlText", "")).lower() for c in (safe_get(json_data, "comments", []) or []))


def hex_to_rgb_str(hex_color: str) -> str:
    """Converts a hex color string like #RRGGBB to an 'R,G,B' string."""
    if not hex_color or not hex_color.startswith("#"):
        return "0,0,0"
    hex_color = hex_color.lstrip("#")
    if len(hex_color) != 6:
        return "0,0,0"
    try:
        return ",".join(str(int(hex_color[i:i + 2], 16)) for i in (0, 2, 4))
    except ValueError:
        return "0,0,0"


def _parse_pn_ts(ts: Optional[str]) -> Optional[datetime]:
    """Parses various ParcelNinja timestamp formats."""
    if not ts:
        return None
    try:
        s = str(ts)
        if len(s) == 14:  # YYYYMMDDHHMMSS
            return datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        if len(s) == 8:  # YYYYMMDD
            return datetime.strptime(s, "%Y%m%d").replace(tzinfo=timezone.utc)
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def _fmt_pn_ts(ts: Optional[str]) -> str:
    """Formats a ParcelNinja timestamp string for display."""
    dt = _parse_pn_ts(ts)
    return format_date(dt, "%d %b %Y %H:%M") if dt else "-"

# ─────────────────────────────────────────────
# PERSISTENCE & PERFORMANCE
# ─────────────────────────────────────────────

def _load_file(path: Path, cls):
    """Loads a pickled object from a file, returning a new instance of `cls` on failure."""
    if path.exists():
        try:
            with open(path, "rb") as f:
                loaded = pickle.load(f)
                if isinstance(loaded, cls):
                    return loaded
        except Exception as e:
            logger.warning(f"Failed to load {path}: {e}")
    return cls()


def _save_file(path: Path, obj):
    """Saves an object to a file using pickle."""
    try:
        with open(path, "wb") as f:
            pickle.dump(obj, f)
    except Exception as e:
        logger.error(f"Failed to save {path}: {e}")


def update_perf_metric(perf_file: Path, api_time: float, last_sync_duration: Optional[float] = None):
    """Updates and saves performance metrics."""
    metrics = _load_file(perf_file, PerformanceMetrics)
    metrics.api_call_times.append(api_time)
    metrics.api_call_times = metrics.api_call_times[-100:]
    if metrics.api_call_times:
        metrics.avg_response_time = sum(metrics.api_call_times) / len(metrics.api_call_times)
    if last_sync_duration is not None:
        metrics.last_sync_duration = last_sync_duration
    _save_file(perf_file, metrics)

# ─────────────────────────────────────────────
# RATE LIMITING & SESSION MANAGEMENT
# ─────────────────────────────────────────────

class RateLimiter:
    """A simple thread-safe rate limiter."""
    def __init__(self, calls_per_second: float):
        self.interval = 1.0 / calls_per_second if calls_per_second > 0 else 0
        self.last_call = 0.0
        self.lock = threading.Lock()

    def wait_if_needed(self):
        with self.lock:
            elapsed = time.time() - self.last_call
            sleep_time = self.interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            self.last_call = time.time()


returngo_limiter = RateLimiter(RG_RPS)
scraper_limiter = RateLimiter(5) # Add a new limiter for scraping, e.g., 5 calls/sec


def update_rate_limit_info(headers: Mapping[str, str]):
    """Updates the global rate limit state from response headers."""
    with RATE_LIMIT_LOCK:
        if "X-RateLimit-Remaining" in headers:
            RATE_LIMIT_INFO["remaining"] = headers["X-RateLimit-Remaining"]
        if "X-RateLimit-Limit" in headers:
            RATE_LIMIT_INFO["limit"] = headers["X-RateLimit-Limit"]
        if "X-RateLimit-Reset" in headers:
            try:
                RATE_LIMIT_INFO["reset"] = datetime.fromtimestamp(int(headers["X-RateLimit-Reset"]), tz=timezone.utc)
            except (ValueError, TypeError):
                pass
        RATE_LIMIT_INFO["updated_at"] = datetime.now(timezone.utc)


def get_requests_session() -> requests.Session:
    """Creates a robust requests.Session with retry logic."""
    s = requests.Session()
    retry = Retry(total=3, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET", "POST", "PUT"], backoff_factor=2)
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def get_pn_session() -> requests.Session:
    """Creates a robust requests.Session specifically for ParcelNinja."""
    s = requests.Session()
    retry = Retry(total=3, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], backoff_factor=1, respect_retry_after_header=True)
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s

# ─────────────────────────────────────────────
# RETURNGO API CLIENT
# ─────────────────────────────────────────────

def fetch_returngo_rmas(
    api_key: str,
    store_url: str,
    perf_file: Path,
    status: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    updated_since: Optional[str] = None,
    max_pages: int = 99999,
    pagesize: int = 100,
) -> List[dict]:
    """
    Fetches RMA pages from ReturnGO API using the correct endpoint structure.
    """
    all_rmas = []
    session = get_requests_session()
    page = 1
    cursor = None

    while page <= max_pages:
        returngo_limiter.wait_if_needed()
        
        params = {"pagesize": str(pagesize)}
        if cursor:
            params["cursor"] = cursor
        if status:
            params["status"] = status
        
        created_at_filters = []
        if start_date:
            created_at_filters.append(f"gte:{start_date}")
        if end_date:
            created_at_filters.append(f"lte:{end_date}")
        if created_at_filters:
            params["rma_created_at"] = ",".join(created_at_filters)

        if updated_since:
            params["rma_updated_at"] = f"gte:{updated_since}"

        try:
            start_time = time.time()
            resp = session.get(
                "https://api.returngo.ai/rmas",
                headers={"x-api-key": api_key, "x-shop-name": store_url, "Content-Type": "application/json"},
                params=params,
                timeout=60,
            )
            update_perf_metric(perf_file, time.time() - start_time)
            update_rate_limit_info(resp.headers)

            if resp.status_code == 429:
                logger.warning(f"Rate limit hit on page {page}. Sleeping 60s.")
                RATE_LIMIT_HIT.set()
                time.sleep(60)
                RATE_LIMIT_HIT.clear()
                continue

            resp.raise_for_status()
            data = resp.json()
            rmas = data.get("rmas", [])
            if not rmas: break
            all_rmas.extend(rmas)
            cursor = data.get("next_cursor")
            if not cursor: break
            page += 1
        except Exception as e:
            logger.error(f"Error fetching page {page} for {store_url}: {e}", exc_info=True)
            break
    return all_rmas

def get_rma_by_id(
    session: requests.Session,
    headers: dict,
    rma_id: str,
    perf_file: Path
) -> Optional[dict]:
    """Fetches a single RMA by its ID."""
    returngo_limiter.wait_if_needed()
    try:
        t0 = time.time()
        resp = session.get(api_url(f"/rma/{rma_id}"), headers=headers, timeout=60)
        update_perf_metric(perf_file, time.time() - t0)
        update_rate_limit_info(resp.headers)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.RequestException as e:
        logger.error(f"[ReturnGO] Network error getting RMA {rma_id}: {e}")
    except json.JSONDecodeError as e:
        logger.error(f"[ReturnGO] Failed to decode JSON for RMA {rma_id}: {e}")
    except Exception as e:
        logger.error(f"[ReturnGO] Unexpected error getting RMA {rma_id}: {e}")
    return None


def post_rma_comment(
    session: requests.Session,
    headers: dict,
    rma_id: str,
    comment_text: str,
    perf_file: Path
) -> bool:
    """Posts a comment to an RMA's timeline."""
    returngo_limiter.wait_if_needed()
    try:
        t0 = time.time()
        resp = session.post(
            api_url(f"/rma/{rma_id}/comment"),
            headers=headers,
            json={"comment": comment_text},
            timeout=60,
        )
        update_perf_metric(perf_file, time.time() - t0)
        update_rate_limit_info(resp.headers)
        resp.raise_for_status()
        return True
    except requests.exceptions.RequestException as e:
        logger.error(f"[ReturnGO] Network error posting comment to RMA {rma_id}: {e}")
    except Exception as e:
        logger.error(f"[ReturnGO] Unexpected error posting comment to RMA {rma_id}: {e}")
    return False


def push_tracking_update(
    headers: dict,
    shipment_id: str,
    tracking_number: str
) -> Tuple[bool, str]:
    """Pushes a tracking number update to a specific shipment."""
    payload = {
        "status": "LabelCreated",
        "carrierName": "CourierGuy",
        "trackingNumber": tracking_number,
        "trackingURL": f"https://optimise.parcelninja.com/shipment/track?WaybillNo={tracking_number}",
    }
    try:
        resp = requests.put(
            api_url(f"/shipment/{shipment_id}"),
            headers=headers,
            json=payload,
            timeout=15,
        )
        if resp.status_code in (200, 201):
            return True, "Success"
        return False, f"API Error {resp.status_code}: {resp.text}"
    except Exception as e:
        return False, str(e)

# ─────────────────────────────────────────────
# PARCELNINJA API CLIENT
# ─────────────────────────────────────────────

def _fetch_pn_inbound_events(
    session: requests.Session,
    headers: dict,
    inbound_id: Any
) -> Optional[dict]:
    """Fetches the event history for a single ParcelNinja inbound."""
    try:
        resp = session.get(
            f"{PN_BASE}/inbounds/{inbound_id}/events",
            headers=headers,
            timeout=20,
        )
        return resp.json() if resp.status_code == 200 else None
    except Exception as e:
        logger.warning(f"[PN Events] for inbound {inbound_id}: {e}")
        return None


def scrape_parcel_ninja_status(tracking_number: str) -> str:
    """Scrapes the ParcelNinja website to get the latest human-readable tracking status."""
    if not tracking_number:
        return "No tracking number"
    clean = tracking_number.replace(" ↻", "").strip()
    scraper_limiter.wait_if_needed() # Use the new scraper-specific rate limiter
    url = f"https://optimise.parcelninja.com/shipment/track?WaybillNo={clean}"
    try:
        resp = requests.get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
            timeout=10,
        )
        if resp.status_code == 404:
            return "Tracking not found (404)"
        if resp.status_code in (401, 403):
            return f"Scraping blocked ({resp.status_code})"
        if resp.status_code == 429:
            return "Scraping rate limited"
        resp.raise_for_status()
        content = resp.text

        patterns = [
            re.compile(r"((?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+\d{1,2}\s+[A-Za-z]{3}\s+\d{2}:\d{2})\s+(?:<[^>]+>)*\s*([^<]+)", re.MULTILINE),
            re.compile(r"((?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+\d{1,2}\s+[A-Za-z]{3}\s+\d{2}:\d{2})\s+(.+?)(?=\n|$)", re.MULTILINE),
        ]
        for pattern in patterns:
            matches = [(m[0].strip(), re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", "", m[1]))).strip())
                       for m in pattern.findall(content) if len(m) == 2 and m[0] and m[1]]
            if matches:
                return f"{matches[0][0]} | {matches[0][1]}"

        for kw in ["Courier Cancelled", "Delivered", "In Transit", "Out for Delivery", "Submitted to Courier"]:
            if re.search(kw, content, re.IGNORECASE):
                return kw

        return "Status not found on page"

    except requests.exceptions.RequestException as e:
        return f"Scraping request failed: {type(e).__name__}"
    except Exception as e:
        logger.error(f"[Scraper] for {clean}: {e}")
        return "Scraping check failed"


def get_shipment_status(rma_data: dict) -> Optional[str]:
    """Extracts tracking number from RMA data and scrapes its status."""
    tn = safe_get(rma_data, "shipments.0.trackingNumber")
    if not tn:
        return None
    status = scrape_parcel_ninja_status(tn)
    return status if status and status != "N/A" else "N/A"
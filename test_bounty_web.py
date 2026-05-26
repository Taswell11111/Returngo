"""
Bounty Brands — Multi-Store ReturnGO Ops Dashboard
====================================================
Stores: Diesel · Hurley · Jeep Apparel · Reebok · Superdry

Architecture mirrors levis22nd.py:
  BASE  → ReturnGO API (RMAs, tracking, comments, resolution)
  ADD-ON → Parcelninja (inbound cross-ref for clientId + courier tracking scrape)

Key differences from single-store Levi's build:
  • Store selector in sidebar drives all API calls (same RG key, different x-shop-name)
  • Per-store Parcelninja credentials (storesenv2.txt)
  • Two tabs: RMA Command Centre | Inbound Control Centre
  • Brand-accent colour per store applied throughout UI
"""

import streamlit as st
import streamlit.components.v1 as components
import requests
import json
import pandas as pd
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
from typing import Optional, Dict, List, Set, Any, Tuple, Union, Mapping
import warnings
import concurrent.futures
import altair as alt

# Dashboard display timezone (explicit GMT+2 as requested)
DISPLAY_TZ = timezone(timedelta(hours=2))
DISPLAY_TZ_NAME = "GMT+2"


# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("watchdog.observers.inotify_buffer").setLevel(logging.WARNING)


class _NoScriptCtxFilter(logging.Filter):
    def filter(self, record):
        return "missing ScriptRunContext" not in record.getMessage()


# Suppress the specific pandas FutureWarning from pd.concat
warnings.filterwarnings(
    "ignore",
    message="The behavior of DataFrame concatenation with empty or all-NA entries is deprecated.*",
    category=FutureWarning,
)

logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").addFilter(_NoScriptCtxFilter())

# ─────────────────────────────────────────────
# INLINED DATACLASSES (replaces app_classes.py)
# ─────────────────────────────────────────────
@dataclass
class UserSettings:
    table_autosize: bool = False
    dark_mode: bool = True
    notifications_enabled: bool = True
    default_page_size: int = 100


@dataclass
class PerformanceMetrics:
    api_call_times: list = field(default_factory=list)
    avg_response_time: float = 0.0
    last_sync_duration: float = 0.0
    cache_hit_rate: float = 0.0


# ─────────────────────────────────────────────
# RETURNGO API HELPERS (replaces returngo_api.py)
# ─────────────────────────────────────────────
RG_BASE = "https://api.returngo.ai"


def api_url(path: str) -> str:
    return f"{RG_BASE}{path}"


# ─────────────────────────────────────────────
# ① STORE CONFIGURATION
# ─────────────────────────────────────────────
RETURNGO_API_KEY = "G0dxSEprxa5iOAIsK5X6g7fCDdPl09q2882osmWD"

STORE_CONFIG: Dict[str, dict] = {
    "diesel": {
        "display_name":  "Diesel",
        "shopify_url":   "diesel-dev-south-africa.myshopify.com",
        "accent":        "#e8c800",
        "accent_dark":   "#b39700",
        "pn_username":   "ENgsxyMbeqVGvGzTCpVdkZmsjz/VCDeF+NWHlRk3Hk0=",
        "pn_password":   "EuoTNvCvp5imhOR2TZDe/fnKDxfoPK+EORSqfGvafZk=",
        "pn_store_id":   "7b0fb2ac-51bd-47ea-847e-cfb1584b4aa2",
    },
    "hurley": {
        "display_name":  "Hurley",
        "shopify_url":   "hurley-dev-south-africa.myshopify.com",
        "accent":        "#0057a8",
        "accent_dark":   "#003d7a",
        "pn_username":   "CtAAy94MhKTJClgAwEfQL9LfkM14CegkeUbpBfhwt68=",
        "pn_password":   "AmlbcKtg1WQsLuivLpjyOTVizNrijZiXY6vVJoT5a1U=",
        "pn_store_id":   "a504304c-ad27-4b9b-8625-92a314498e64",
    },
    "jeep": {
        "display_name":  "Jeep Apparel",
        "shopify_url":   "jeep-apparel-dev-south-africa.myshopify.com",
        "accent":        "#4a7c59",
        "accent_dark":   "#30503a",
        "pn_username":   "+w3K5hLq56MQ4ijqFH78lV0xQCTTzP9mNAqToCUL9Cw=",
        "pn_password":   "l2+ozGqsA6PX7MSHrl4OMwZRTieKzUpJVWv/WYye8iA=",
        "pn_store_id":   "80f123d6-f9de-45b9-938c-61c0a358f205",
    },
    "reebok": {
        "display_name":  "Reebok",
        "shopify_url":   "reebok-dev-south-africa.myshopify.com",
        "accent":        "#cc0000",
        "accent_dark":   "#990000",
        "pn_username":   "9oZ10dMWlyQpEmS0Kw6xhIcKYXw8lB2az3Q0Zb+KBAw=",
        "pn_password":   "Cq/Zn86P7FT3EN0C5qzOewAQssyvrDSbkzmQBSAOrMY=",
        "pn_store_id":   "963f57af-6f46-4d6d-b07c-dc4aa684cdfa",
    },
    "superdry": {
        "display_name":  "Superdry",
        "shopify_url":   "superdry-dev-south-africa.myshopify.com",
        "accent":        "#ff6600",
        "accent_dark":   "#cc5200",
        "pn_username":   "zcUrzwFh2QwtH1yEJixFXtUA4XGQyx2wbNVLpYTzZ8M=",
        "pn_password":   "92Av8tHsbq2XLEZZeRwYNsPFSkca+dD1cwRQs79rooM=",
        "pn_store_id":   "b112948b-0390-4833-8f41-47f997c5382c",
    },
}

PN_BASE = "https://storeapi.parcelninja.com/api/v1"
PN_INBOUND_STATUS = {
    200: {"label": "Awaiting Arrival",      "color": "#f59e0b", "emoji": "🚚"},
    201: {"label": "Arrived at Warehouse",  "color": "#3b82f6", "emoji": "📦"},
    202: {"label": "Being Processed",       "color": "#8b5cf6", "emoji": "⚙️"},
    203: {"label": "Processing Complete",   "color": "#10b981", "emoji": "✅"},
    204: {"label": "Complete — Variance",   "color": "#ef4444", "emoji": "⚠️"},
}

ACTIVE_RG_STATUSES = ["Pending", "Approved", "Received"]
COURIER_STATUS_OPTIONS = ["Submitted to Courier", "In Transit", "Delivered", "Courier Cancelled", "No tracking number"]

# Efficiency controls
MAX_WORKERS       = 3
RG_RPS            = 2
CACHE_EXPIRY_SECS = 43200   # 12 h
USER_SETTINGS_FILE  = Path("bounty_user_settings.pkl")
PERFORMANCE_FILE    = Path("bounty_perf_metrics.pkl")
SYNC_TIMESTAMPS_FILE = Path("bounty_sync_timestamps.pkl")
SYNC_HISTORY_FILE = Path("bounty_sync_history.pkl")
SYNC_HISTORY_LIMIT = 12

RATE_LIMIT_HIT  = threading.Event()
RATE_LIMIT_INFO: Dict[str, Any] = {"remaining": None, "limit": None, "reset": None, "updated_at": None}
RATE_LIMIT_LOCK = threading.Lock()

# ─────────────────────────────────────────────
# ②.A TIMESTAMP HELPERS
# ─────────────────────────────────────────────
def load_sync_timestamps() -> Dict[str, datetime]:
    """Loads the store-to-sync-timestamp mapping from a file."""
    if SYNC_TIMESTAMPS_FILE.exists():
        try:
            with open(SYNC_TIMESTAMPS_FILE, "rb") as f:
                return pickle.load(f)
        except (pickle.UnpicklingError, EOFError, FileNotFoundError):
            return {}
    return {}


def save_sync_timestamp(store_key: str):
    """Updates the sync timestamp for a given store and saves it to a file."""
    timestamps = load_sync_timestamps()
    timestamps[store_key] = datetime.now(timezone.utc)
    try:
        with open(SYNC_TIMESTAMPS_FILE, "wb") as f:
            pickle.dump(timestamps, f)
    except IOError as e:
        logger.error(f"Failed to save sync timestamp for {store_key}: {e}")



# ─────────────────────────────────────────────
# ② UTILITY FUNCTIONS
# ─────────────────────────────────────────────
def safe_get(data: Any, path: str, default=None) -> Any:
    if not isinstance(data, dict):
        return default
    keys = path.split(".")
    val = data
    for k in keys:
        if not isinstance(val, dict):
            return default
        val = val.get(k, default)
        if val is None:
            return default
    return val


def safe_parse_date_iso(s: Optional[str]) -> Optional[datetime]:
    if not s or not isinstance(s, str):
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def format_date(dt: Optional[datetime], fmt: str = "%Y-%m-%d %H:%M") -> str:
    if not dt:
        return "-"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(DISPLAY_TZ).strftime(fmt)


def compute_days_since(from_date: Optional[datetime]) -> int:
    if not from_date:
        return 0
    now_utc = datetime.now(timezone.utc)
    d = from_date.astimezone(timezone.utc) if from_date.tzinfo else from_date.replace(tzinfo=timezone.utc)
    return (now_utc - d).days


def get_event_date(rma_data: dict, event_name: str) -> Optional[datetime]:
    events = rma_data.get("events", []) or safe_get(rma_data, "rmaSummary.events", [])
    for ev in (events or []):
        if ev.get("eventName") == event_name:
            return safe_parse_date_iso(ev.get("eventDate"))
    return None


def get_received_date(rma_data: dict) -> Optional[datetime]:
    ev = get_event_date(rma_data, "SHIPMENT_RECEIVED")
    if ev:
        return ev
    for c in (safe_get(rma_data, "comments", []) or []):
        if "RECEIVED" in str(c.get("htmlText", "")).upper():
            d = safe_parse_date_iso(c.get("datetime"))
            if d:
                return d
    return None


def get_credit_date(rma_data: dict) -> Optional[datetime]:
    for t in (safe_get(rma_data, "transactions", []) or []):
        tt = str(t.get("type", "")).lower()
        ts = str(t.get("status", "")).lower()
        if any(x in tt for x in ("refund", "credit", "reimbursement")) and ts in ("success", "completed", "succeeded"):
            d = safe_parse_date_iso(t.get("createdAt"))
            if d:
                return d
    return None


def get_resolution_types(rma_data: dict) -> Set[str]:
    return {i.get("resolutionType") for i in (safe_get(rma_data, "items", []) or []) if i.get("resolutionType")}


def has_tracking_update_comment(rma_data: dict) -> bool:
    return any("was updated" in str(c.get("htmlText", "")).lower() for c in (safe_get(rma_data, "comments", []) or []))


def get_tracking_number_with_indicator(json_data: dict) -> str:
    shipments = safe_get(json_data, "shipments", [])
    tn = safe_get(shipments[0], "trackingNumber") if shipments else ""
    if tn and has_tracking_update_comment(json_data):
        return f"{tn} ↻"
    return tn or ""


def get_last_rma_update(rma_data: dict) -> str:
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
    for t in (safe_get(json_data, "transactions", []) or []):
        if str(t.get("status", "")).lower() in ("success", "completed", "succeeded"):
            return "Yes"
    for eo in (safe_get(json_data, "exchangeOrders", []) or []):
        if eo.get("orderName") and not str(eo.get("orderName")).startswith("#"):
            return "Yes"
    return "No"


def extract_order_name(json_data: dict) -> str:
    for path in ("rmaSummary.order_name", "orderDetails.order_name"):
        v = safe_get(json_data, path)
        if v:
            return v
    return json_data.get("order_name", "-") or "-"


def extract_customer_name(json_data: dict) -> str:
    shipments = safe_get(json_data, "shipments", [])
    if shipments:
        name = safe_get(shipments[0], "customerAddress.name")
        if name:
            return name.strip()
    fn = safe_get(json_data, "orderDetails.customer.firstName", "")
    ln = safe_get(json_data, "orderDetails.customer.lastName", "")
    return f"{fn} {ln}".strip() or "-"


def check_for_flagged_comment(json_data: dict) -> bool:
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


# ─────────────────────────────────────────────
# ③ RATE LIMITER
# ─────────────────────────────────────────────
class RateLimiter:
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

# ─────────────────────────────────────────────
# ④ RATE LIMIT TRACKING
# ─────────────────────────────────────────────
def update_rate_limit_info(headers: Mapping[str, str]):
    with RATE_LIMIT_LOCK:
        if "X-RateLimit-Remaining" in headers:
            RATE_LIMIT_INFO["remaining"] = headers["X-RateLimit-Remaining"]
        if "X-RateLimit-Limit" in headers:
            RATE_LIMIT_INFO["limit"] = headers["X-RateLimit-Limit"]
        if "X-RateLimit-Reset" in headers:
            try:
                RATE_LIMIT_INFO["reset"] = datetime.fromtimestamp(int(headers["X-RateLimit-Reset"]), tz=timezone.utc)
            except Exception:
                pass
        RATE_LIMIT_INFO["updated_at"] = datetime.now(timezone.utc)

# ─────────────────────────────────────────────
# ⑤ HTTP SESSION FACTORIES
# ─────────────────────────────────────────────
def get_requests_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET", "POST", "PUT"], backoff_factor=2)
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def get_pn_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], backoff_factor=1, respect_retry_after_header=True)
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s

# ─────────────────────────────────────────────
# ⑥ RETURNGO API CALLS
# ─────────────────────────────────────────────
def rg_headers(store_key: str) -> dict:
    return {
        "x-api-key":    RETURNGO_API_KEY,
        "x-shop-name":  STORE_CONFIG[store_key]["shopify_url"],
        "Content-Type": "application/json",
    }


def fetch_returngo_rmas(store_key: str, status: Optional[str] = None, since_dt: Optional[datetime] = None, max_pages: int = 9999) -> List[dict]:
    all_rmas: List[dict] = []
    session = get_requests_session()
    page, cursor = 1, None

    while page <= max_pages:
        returngo_limiter.wait_if_needed()
        params: dict = {"pagesize": "100"}
        if cursor:
            params["cursor"] = cursor
        if status:
            params["status"] = status
        if since_dt:
            # Overlap to prevent missing records at the boundary
            since_dt_overlap = since_dt - timedelta(minutes=15)
            params["rma_updated_at"] = f"gte:{since_dt_overlap.isoformat()}"

        try:
            t0 = time.time()
            resp = session.get(api_url("/rmas"), headers=rg_headers(store_key), params=params, timeout=60)
            _update_perf(time.time() - t0)
            update_rate_limit_info(resp.headers)

            if resp.status_code == 429:
                logger.warning(f"Rate limit hit page {page} for {store_key}. Sleeping 60s.")
                RATE_LIMIT_HIT.set()
                time.sleep(60)
                RATE_LIMIT_HIT.clear()
                continue

            resp.raise_for_status()
            data = resp.json()
            rmas = data.get("rmas", [])
            if not rmas:
                break
            all_rmas.extend(rmas)
            cursor = data.get("next_cursor")
            if not cursor:
                break
            page += 1

        except requests.exceptions.RequestException as e:
            logger.error(f"[ReturnGO] Network error for {store_key} on page {page}: {e}")
            break
        except json.JSONDecodeError as e:
            logger.error(f"[ReturnGO] Failed to decode JSON for {store_key} on page {page}: {e}")
            break
        except Exception as e:
            logger.error(f"[ReturnGO] Unexpected error for {store_key} on page {page}: {e}")
            break

    logger.info(f"[ReturnGO] {store_key}: fetched {len(all_rmas)} RMAs.")
    return all_rmas


def get_rma_by_id(store_key: str, rma_id: str) -> Optional[dict]:
    returngo_limiter.wait_if_needed()
    session = get_requests_session()
    try:
        t0 = time.time()
        resp = session.get(api_url(f"/rma/{rma_id}"), headers=rg_headers(store_key), timeout=60)
        _update_perf(time.time() - t0)
        update_rate_limit_info(resp.headers)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.RequestException as e:
        logger.error(f"[ReturnGO] Network error getting RMA {rma_id} for {store_key}: {e}")
        return None
    except json.JSONDecodeError as e:
        logger.error(f"[ReturnGO] Failed to decode JSON for RMA {rma_id} for {store_key}: {e}")
        return None
    except Exception as e:
        logger.error(f"[ReturnGO] Unexpected error getting RMA {rma_id} for {store_key}: {e}")
        return None


def post_rma_comment(store_key: str, rma_id: str, comment_text: str) -> bool:
    returngo_limiter.wait_if_needed()
    session = get_requests_session()
    try:
        t0 = time.time()
        resp = session.post(
            api_url(f"/rma/{rma_id}/comment"),
            headers=rg_headers(store_key),
            json={"comment": comment_text},
            timeout=60,
        )
        _update_perf(time.time() - t0)
        update_rate_limit_info(resp.headers)
        resp.raise_for_status()
        return True
    except requests.exceptions.RequestException as e:
        logger.error(f"[ReturnGO] Network error posting comment to RMA {rma_id}: {e}")
        return False
    except Exception as e:
        logger.error(f"[ReturnGO] Unexpected error posting comment to RMA {rma_id}: {e}")
        return False


def push_tracking_update(store_key: str, rma_id: str, shipment_id: str, tracking_number: str) -> Tuple[bool, str]:
    payload = {
        "status":       "LabelCreated",
        "carrierName":  "CourierGuy",
        "trackingNumber": tracking_number,
        "trackingURL":  f"https://optimise.parcelninja.com/shipment/track?WaybillNo={tracking_number}",
    }
    try:
        resp = requests.put(
            api_url(f"/shipment/{shipment_id}"),
            headers=rg_headers(store_key),
            json=payload,
            timeout=15,
        )
        if resp.status_code in (200, 201):
            return True, "Success"
        return False, f"API Error {resp.status_code}: {resp.text}"
    except Exception as e:
        return False, str(e)


def run_update_sequence(store_key: str, rma_id: str, new_tracking_number: str):
    """
    Runs the full sequence for a tracking update:
    1. Fetches the RMA to get shipment ID and old tracking.
    2. Pushes the tracking number update.
    3. Posts a comment to the RMA timeline.
    """
    try:
        # --- STEP 1: FETCH ---
        append_ops_log(f"Starting update for RMA {rma_id}...")
        append_ops_log(f"API Call: GET /rma/{rma_id}")

        rma_data = get_rma_by_id(store_key, rma_id)
        if not rma_data:
            raise Exception(f"Fetch failed: RMA {rma_id} not found or API error.")

        shipments = rma_data.get("shipments", [])
        if not shipments:
            raise Exception("No shipments found on this RMA.")

        shipment = shipments[0]
        shipment_id = shipment.get("shipmentId")
        if not shipment_id:
            raise Exception("Shipment found, but it has no shipmentId.")
            
        old_tracking = shipment.get("trackingNumber", "N/A")

        append_ops_log(f"Shipment identified: {shipment_id}")
        append_ops_log(f"Current tracking: {old_tracking}")

        # --- STEP 2: UPDATE ---
        append_ops_log(f"API Call: PUT /shipment/{shipment_id}")
        
        success, message = push_tracking_update(store_key, rma_id, shipment_id, new_tracking_number)
        if not success:
            raise Exception(f"Update failed: {message}")

        append_ops_log(f"Tracking updated successfully to {new_tracking_number}")

        # --- STEP 3: COMMENT ---
        append_ops_log(f"API Call: POST /rma/{rma_id}/comment")
        ts_comment = datetime.now(timezone.utc).astimezone(DISPLAY_TZ).strftime("%Y-%m-%d %H:%M") + f" {DISPLAY_TZ_NAME}"
        comment_html = f"<b>Tracking Updated — {ts_comment}</b><br>Prev: {old_tracking}<br>New: {new_tracking_number}<br>Carrier: CourierGuy"
        
        comment_success = post_rma_comment(store_key, rma_id, comment_html)
        
        if comment_success:
            append_ops_log("Timeline comment added to RMA record")
        else:
            append_ops_log("Warning: Could not post timeline comment.")
        
        append_ops_log("Job completed successfully.")
        st.success(f"Successfully updated RMA {rma_id}")
        return True

    except Exception as e:
        append_ops_log(f"Error: {e}")
        st.error(f"Failed: {str(e)}")
        return False

# ─────────────────────────────────────────────
# ⑦ PARCELNINJA API CALLS
# ─────────────────────────────────────────────
def _pn_auth_header(store_key: str) -> str:
    cfg = STORE_CONFIG[store_key]
    raw = f"{cfg['pn_username']}:{cfg['pn_password']}"
    return base64.b64encode(raw.encode()).decode()


def _pn_headers(store_key: str) -> dict:
    return {
        "Accept":          "application/json",
        "Authorization":   f"Basic {_pn_auth_header(store_key)}",
        "X-Store-Id":      STORE_CONFIG[store_key]["pn_store_id"],
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_parcelninja_inbounds(store_key: str, start_date: datetime, end_date: datetime) -> List[dict]:
    """Fetch inbound list from Parcelninja for cross-referencing with RMAs."""
    headers = _pn_headers(store_key)
    params = {
        "pageSize": 500,
        "page":     1,
        "startDate": start_date.strftime("%Y%m%d"),
        "endDate":   end_date.strftime("%Y%m%d"),
        "col":       4,
        "colOrder":  "desc",
    }
    all_inbounds: List[dict] = []
    try:
        while True:
            resp = requests.get(f"{PN_BASE}/inbounds", headers=headers, params=params, timeout=20)
            if resp.status_code != 200:
                logger.warning(f"[PN Inbounds] {store_key}: HTTP {resp.status_code}")
                break
            data = resp.json()
            batch = data.get("inbounds", [])
            if not batch:
                break
            all_inbounds.extend(batch)
            if not data.get("next"):
                break
            params["page"] += 1
    except Exception as e:
        logger.error(f"[PN Inbounds] {store_key}: {e}")
    return all_inbounds


def _fetch_pn_inbound_events(store_key: str, inbound_id: Any, session: Optional[requests.Session] = None) -> Optional[dict]:
    """Rule 1: Always use /events endpoint for true status."""
    sess = session or get_pn_session()
    try:
        resp = sess.get(
            f"{PN_BASE}/inbounds/{inbound_id}/events",
            headers=_pn_headers(store_key),
            timeout=20,
        )
        return resp.json() if resp.status_code == 200 else None
    except Exception as e:
        logger.warning(f"[PN Events] {store_key}/{inbound_id}: {e}")
        return None


def _parse_pn_ts(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        s = str(ts)
        if len(s) == 14:
            return datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        if len(s) == 8:
            return datetime.strptime(s, "%Y%m%d").replace(tzinfo=timezone.utc)
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def _fmt_pn_ts(ts: Optional[str]) -> str:
    dt = _parse_pn_ts(ts)
    return dt.strftime("%d %b %Y %H:%M") if dt else "-"


def fetch_pn_inbounds_enriched(store_key: str, days: int = 14) -> List[dict]:
    """Fetch + event-enrich all inbounds for a store. Used by Inbound Control Centre tab."""
    end_dt   = datetime.now()
    start_dt = end_dt - timedelta(days=days)
    start_s  = start_dt.strftime("%Y%m%d")  # Rule 2
    end_s    = end_dt.strftime("%Y%m%d")    # Rule 2

    headers = _pn_headers(store_key)
    params = {
        "pageSize": 100,
        "page":     1,
        "startDate": start_s,
        "endDate":   end_s,
        "col":       4,
        "colOrder":  "desc",
    }
    summaries: List[dict] = []
    try:
        resp = get_pn_session().get(f"{PN_BASE}/inbounds", headers=headers, params=params, timeout=20)
        if resp.status_code == 200:
            summaries = resp.json().get("inbounds", [])
    except Exception as e:
        logger.error(f"[PN Enriched List] {store_key}: {e}")
        return []

    cfg = STORE_CONFIG[store_key]
    records: List[dict] = []
    session = get_pn_session()

    def enrich(summary: dict) -> Optional[dict]:
        ib_id = summary.get("id")
        detail = _fetch_pn_inbound_events(store_key, ib_id, session) or summary
        events = detail.get("events", [])
        # Rule 1: derive status from events, newest first
        latest_ev    = events[0] if events else {}
        status_code  = latest_ev.get("code", 0)
        status_desc  = latest_ev.get("description", "Unknown")
        last_ev_ts   = _parse_pn_ts(latest_ev.get("timeStamp"))
        status_meta  = PN_INBOUND_STATUS.get(status_code, {"label": status_desc, "color": "#6b7280"})

        items          = detail.get("items", []) or []
        expected_units = sum(int(i.get("qty") or 0) for i in items)
        d_info         = detail.get("deliveryInfo", {}) or {}
        p_info         = detail.get("pickupInfo", {}) or {}

        def _est_arrival():
            raw = d_info.get("estimatedArrivalDate")
            if raw:
                dt = _parse_pn_ts(str(int(raw)) if isinstance(raw, float) else str(raw))
                if dt:
                    return dt.strftime("%d %b %Y")
            return "—"

        return {
            "store_key":      store_key,
            "brand":          cfg["display_name"],
            "pn_id":          detail.get("id", ib_id),
            "client_ref":     detail.get("clientId", "—") or "—",
            "supplier_ref":   detail.get("supplierReference", "—") or "—",
            "inbound_type":   (detail.get("type") or {}).get("description", "—"),
            "status_code":    status_code,
            "status_label":   status_meta["label"],
            "status_color":   status_meta["color"],
            "is_complete":    status_code in (203, 204),
            "is_variance":    status_code == 204,
            "is_in_progress": status_code not in (203, 204, 0),
            "expected_units": expected_units,
            "item_count":     len(items),
            "est_arrival":    _est_arrival(),
            "waybill":        d_info.get("trackingNo", "—") or "—",
            "courier":        d_info.get("courierName", "—") or "—",
            "last_event_ts":  last_ev_ts,
            "last_event_str": last_ev_ts.strftime("%d %b %Y %H:%M") if last_ev_ts else "—",
            "create_date":    _fmt_pn_ts(str(detail.get("createDate", ""))),
            "raw_items":      items,
            "raw_events":     events,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for rec in ex.map(enrich, summaries):
            if rec:
                records.append(rec)

    records.sort(
        key=lambda r: r["last_event_ts"] or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    return records


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_pn_latest_status_by_client(store_key: str, start_date: datetime, end_date: datetime) -> Dict[str, Dict[str, str]]:
    """Return latest inbound event status per Parcelninja clientId for a date window."""
    inbounds = fetch_parcelninja_inbounds(store_key, start_date, end_date)
    if not inbounds:
        return {}

    latest_inbound_by_client: Dict[str, dict] = {}
    for ib in inbounds:
        client_id = str(ib.get("clientId", "")).strip()
        if not client_id:
            continue
        create_dt = _parse_pn_ts(str(ib.get("createDate", "")))
        current = latest_inbound_by_client.get(client_id)
        current_dt = _parse_pn_ts(str(current.get("createDate", ""))) if current else None
        if create_dt and (current_dt is None or create_dt > current_dt):
            latest_inbound_by_client[client_id] = ib

    client_status_map: Dict[str, Dict[str, str]] = {}
    session = get_pn_session()

    def fetch_status_for_client(item):
        client_id, summary = item
        inbound_id = summary.get("id")
        if not inbound_id:
            return None
        
        detail = _fetch_pn_inbound_events(store_key, inbound_id, session)
        events = (detail or {}).get("events", [])
        latest_ev = events[0] if events else {}
        
        return client_id, {
            "inbound_status": latest_ev.get("description") or "-",
            "inbound_update_date": _fmt_pn_ts(latest_ev.get("timeStamp")) if latest_ev else "-",
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = executor.map(fetch_status_for_client, latest_inbound_by_client.items())
        for result in results:
            if result:
                client_id, status_data = result
                client_status_map[client_id] = status_data

    return client_status_map


# ─────────────────────────────────────────────
# ⑧ PARCELNINJA TRACKING SCRAPER (mirrors Levi's)
# ─────────────────────────────────────────────
def scrape_parcel_ninja_status(tracking_number: str) -> str:
    if not tracking_number:
        return "No tracking number"
    clean = tracking_number.replace(" ↻", "").strip()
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
        logger.error(f"[Scraper] {clean}: {e}")
        return "Scraping check failed"


def get_shipment_status(rma_data: dict) -> Optional[str]:
    shipments = safe_get(rma_data, "shipments", [])
    if not shipments or not isinstance(shipments, list):
        return None
    tn = safe_get(shipments[0], "trackingNumber") if shipments else None
    if not tn:
        return None
    status = scrape_parcel_ninja_status(tn)
    return status if status and status != "N/A" else "N/A"

# ─────────────────────────────────────────────
# ⑨ PERFORMANCE HELPERS
# ─────────────────────────────────────────────
def _load_file(path: Path, cls):
    if path.exists():
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    return cls()


def _save_file(path: Path, obj):
    try:
        with open(path, "wb") as f:
            pickle.dump(obj, f)
    except Exception as e:
        logger.error(f"Save failed: {e}")


def _update_perf(api_time: float):
    metrics = _load_file(PERFORMANCE_FILE, PerformanceMetrics)
    metrics.api_call_times.append(api_time)
    metrics.api_call_times = metrics.api_call_times[-100:]
    if metrics.api_call_times:
        metrics.avg_response_time = sum(metrics.api_call_times) / len(metrics.api_call_times)
    _save_file(PERFORMANCE_FILE, metrics)

# ─────────────────────────────────────────────
# ⑩ DATA FETCHING, CACHING & SYNCING
# ─────────────────────────────────────────────
def _process_rma_for_df(rma_summary: dict, store_key: str) -> Optional[dict]:
    """Helper to fetch details for a single RMA and structure it for the DataFrame."""
    rma_id = rma_summary.get("rmaId")
    if not rma_id:
        return None
    detail = get_rma_by_id(store_key, rma_id) or rma_summary
    status  = safe_get(detail, "rmaSummary.status") or detail.get("status", "")
    courier_status = None
    if status.lower() in ("approved", "received"):
        courier_status = get_shipment_status(detail)
    return {
        "rma_id":        rma_id,
        "store_key":     store_key,
        "status":        status,
        "created_at":    safe_parse_date_iso(detail.get("createdAt")),
        "json_data":     detail,
        "courier_status": courier_status,
    }


@st.cache_data(ttl=CACHE_EXPIRY_SECS, show_spinner=False)
def fetch_and_cache_store_data(store_key: str) -> pd.DataFrame:
    """
    Performs a FULL data fetch for a store. Fetches all active RMAs, enriches them,
    and returns a DataFrame. This function is cached for 12 hours.
    """
    sync_start = time.time()
    all_rmas: List[dict] = []
    store_name = STORE_CONFIG[store_key]['display_name']
    progress = st.progress(0, text=f"Syncing {store_name}…")

    for i, status in enumerate(ACTIVE_RG_STATUSES):
        progress_text = f"{store_name}...fetching {status.lower()} RMAs..."
        progress.progress((i + 1) / (len(ACTIVE_RG_STATUSES) + 1), text=progress_text)
        batch = fetch_returngo_rmas(store_key, status=status)
        all_rmas.extend(batch)
        progress_text = f"{store_name}...fetching {status.lower()} RMAs [{len(batch)}]."
        progress.progress((i + 1) / (len(ACTIVE_RG_STATUSES) + 1), text=progress_text)
        time.sleep(0.5)

    progress.progress(0.5, text=f"Processing {len(all_rmas)} RMA details…")
    results: List[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(_process_rma_for_df, r, store_key): r for r in all_rmas}
        for idx, fut in enumerate(concurrent.futures.as_completed(futures)):
            result = fut.result()
            if result:
                results.append(result)
            progress.progress(0.5 + (idx + 1) / max(len(all_rmas), 1) * 0.5,
                               text=f"Processing… ({idx+1}/{len(all_rmas)})")

    progress.progress(1.0, text="Sync complete!")

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    metrics = _load_file(PERFORMANCE_FILE, PerformanceMetrics)
    metrics.last_sync_duration = time.time() - sync_start
    _save_file(PERFORMANCE_FILE, metrics)
    save_sync_timestamp(store_key)
    time.sleep(1)
    progress.empty()
    return df


def update_single_rma(rma_id: str, store_key: str) -> bool:
    """Fetches a single RMA's details and updates the in-memory dataframe."""
    if not rma_id or not store_key:
        return False

    append_ops_log(f"Fetching latest data for RMA {rma_id} from {STORE_CONFIG[store_key]['display_name']}...")

    # Mock a summary object to reuse the existing processing function
    rma_summary_mock = {"rmaId": rma_id}
    updated_data = _process_rma_for_df(rma_summary_mock, store_key)

    if not updated_data:
        append_ops_log(f"Failed to fetch details for RMA {rma_id}.")
        st.error(f"Failed to fetch details for RMA {rma_id}.")
        return False

    df_key = f"rma_df_{store_key}"
    existing_df = st.session_state.get(df_key)

    if existing_df is None:
        append_ops_log(f"Cannot update RMA {rma_id}: main dataframe for {store_key} not loaded.")
        st.warning(f"Data for {STORE_CONFIG[store_key]['display_name']} is not loaded. Cannot perform update.")
        return False
    
    update_df = pd.DataFrame([updated_data])

    # Find and replace the old row
    df_without_rma = existing_df[existing_df["rma_id"] != rma_id]
    merged_df = pd.concat([df_without_rma, update_df], ignore_index=True)

    st.session_state[df_key] = merged_df
    st.session_state[f"rma_df_enriched_{store_key}"] = None # Invalidate enriched cache
    
    append_ops_log(f"RMA {rma_id} updated successfully.")
    return True


def perform_incremental_sync(store_key: str):
    """Fetches only updated RMAs and merges them into the existing dataframe."""
    df_key = f"rma_df_{store_key}"

    # 1. Check for existing data and last sync time
    existing_df = st.session_state.get(df_key)
    last_sync = load_sync_timestamps().get(store_key)

    if existing_df is None or last_sync is None:
        append_ops_log("Cannot perform incremental sync. Please do a Full Refresh first.")
        st.warning("No base data to update. Please perform a 'Full Refresh' first.")
        return

    sync_start = time.time()
    append_ops_log(f"Starting incremental sync for {STORE_CONFIG[store_key]['display_name']} since {last_sync.strftime('%H:%M:%S')}...")
    progress = st.progress(0, text=f"Fetching updates for {STORE_CONFIG[store_key]['display_name']}...")

    # 2. Fetch updated RMA summaries
    updated_rmas_list = []
    for i, status in enumerate(ACTIVE_RG_STATUSES):
        progress.progress((i + 1) / (len(ACTIVE_RG_STATUSES) + 1), text=f"Checking for {status} updates…")
        batch = fetch_returngo_rmas(store_key, status=status, since_dt=last_sync)
        updated_rmas_list.extend(batch)

    if not updated_rmas_list:
        progress.progress(1.0, text="No updates found.")
        append_ops_log("No new updates found.")
        save_sync_timestamp(store_key) # Still update timestamp to show we checked
        time.sleep(1)
        progress.empty()
        return

    # 3. Process updated RMAs to get full details
    progress.progress(0.5, text=f"Processing {len(updated_rmas_list)} updated RMA details…")
    updated_results: List[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(_process_rma_for_df, r, store_key): r for r in updated_rmas_list}
        for idx, fut in enumerate(concurrent.futures.as_completed(futures)):
            result = fut.result()
            if result:
                updated_results.append(result)
            progress.progress(0.5 + (idx + 1) / max(len(updated_rmas_list), 1) * 0.5,
                               text=f"Processing updates… ({idx+1}/{len(updated_rmas_list)})")

    if not updated_results:
        progress.progress(1.0, text="Processing complete. No changes.")
        append_ops_log("Finished incremental sync. No data changed after detail fetch.")
        save_sync_timestamp(store_key)
        return

    # 4. Merge with existing dataframe
    update_df = pd.DataFrame(updated_results)
    updated_rma_ids = update_df["rma_id"].tolist()
    df_without_updates = existing_df[~existing_df["rma_id"].isin(updated_rma_ids)]
    merged_df = pd.concat([df_without_updates, update_df], ignore_index=True)

    # 5. Update session state
    st.session_state[df_key] = merged_df
    st.session_state[f"rma_df_enriched_{store_key}"] = None # Invalidate enriched version
    save_sync_timestamp(store_key)

    duration = time.time() - sync_start
    metrics = _load_file(PERFORMANCE_FILE, PerformanceMetrics)
    metrics.last_sync_duration = duration
    _save_file(PERFORMANCE_FILE, metrics)

    progress.progress(1.0, text="Sync complete!")
    append_ops_log(f"Incremental sync complete. Merged {len(update_df)} updates. Duration: {duration:.2f}s")
    time.sleep(1)
    progress.empty()

def force_courier_refresh(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df2 = df.copy()
    mask = (
        df2["status"].str.lower().isin(["approved", "received"]) &
        df2["tracking_number"].notna() &
        (df2["tracking_number"] != "") &
        (df2["tracking_number"] != "-")
    )
    to_scrape = df2[mask]["tracking_number"].unique().tolist()
    if not to_scrape:
        return df2
    bar = st.progress(0, text=f"Refreshing {len(to_scrape)} tracking statuses…")
    new_statuses: Dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(scrape_parcel_ninja_status, tn): tn for tn in to_scrape}
        for idx, fut in enumerate(concurrent.futures.as_completed(futures)):
            tn = futures[fut]
            new_statuses[tn] = fut.result()
            bar.progress((idx + 1) / len(to_scrape))
    df2["courier_status"] = df2["tracking_number"].map(new_statuses).fillna(df2["courier_status"])
    bar.progress(1.0, text="Refresh complete!")
    return df2

# ─────────────────────────────────────────────
# ⑪ DATAFRAME ENRICHMENT (mirrors Levi's)
# ─────────────────────────────────────────────
def enrich_rma_dataframe(df: pd.DataFrame, store_key: str) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()

    df["order_name"]       = df["json_data"].apply(extract_order_name)
    df["customer_name"]    = df["json_data"].apply(extract_customer_name)
    df["tracking_number"]  = df["json_data"].apply(get_tracking_number_with_indicator)
    df["tracking_was_updated"] = df["json_data"].apply(has_tracking_update_comment)
    df["requested_date"]   = df["json_data"].apply(lambda x: get_event_date(x, "RMA_CREATED"))
    df["approved_date"]    = df["json_data"].apply(lambda x: get_event_date(x, "RMA_APPROVED"))
    df["received_date"]    = df["json_data"].apply(get_received_date)
    df["credit_date"]      = df["json_data"].apply(get_credit_date)
    df["days_since_credit"] = df["credit_date"].apply(lambda x: compute_days_since(x) if x else None)
    df["last_rma_update"]  = df["json_data"].apply(get_last_rma_update)
    df["resolution_type"]  = df["json_data"].apply(lambda x: ", ".join(get_resolution_types(x)) or "-")
    df["resolution_actioned"] = df["json_data"].apply(is_resolution_actioned)
    df["days_since_requested"] = df["requested_date"].apply(compute_days_since)
    df["is_flagged"]       = df["json_data"].apply(check_for_flagged_comment)

    # Parcelninja inbound cross-reference → client_id
    min_approved = df["approved_date"].min()
    max_approved = df["approved_date"].max()
    # Fallback to requested_date or created_at when approved_date is missing
    if not (pd.notna(min_approved) and pd.notna(max_approved)):
        alt_min = df.get("requested_date", pd.Series([pd.NaT])).min() if "requested_date" in df.columns else pd.NaT
        alt_max = df.get("requested_date", pd.Series([pd.NaT])).max() if "requested_date" in df.columns else pd.NaT
        created_min = df.get("created_at", pd.Series([pd.NaT])).min() if "created_at" in df.columns else pd.NaT
        created_max = df.get("created_at", pd.Series([pd.NaT])).max() if "created_at" in df.columns else pd.NaT
        # choose the broadest available window
        candidates = [d for d in (min_approved, alt_min, created_min) if pd.notna(d)]
        min_window = min(candidates) if candidates else None
        candidates_max = [d for d in (max_approved, alt_max, created_max) if pd.notna(d)]
        max_window = max(candidates_max) if candidates_max else None
    else:
        min_window = min_approved
        max_window = max_approved

    if min_window is not None and max_window is not None:
        pn_search_start = min_window - timedelta(days=1)
        pn_search_end = max_window + timedelta(days=1)
        inbounds = fetch_parcelninja_inbounds(store_key, pn_search_start, pn_search_end)
        lookup: Dict[tuple, str] = {}
        for ib in inbounds:
            try:
                cds = str(ib.get("createDate", ""))
                if len(cds) >= 8:
                    cd = datetime.strptime(cds[:8], "%Y%m%d").date()
                    recipient = (ib.get("pickupInfo") or {}).get("recipient") or ""
                    client_id = ib.get("clientId", "")
                    key = (cd, recipient.lower().strip())
                    if key not in lookup:
                        lookup[key] = client_id
                    # also store a first-name/token keyed entry to allow looser matching
                    recipient_first = recipient.lower().strip().split(" ")[0] if recipient else ""
                    if recipient_first:
                        key2 = (cd, recipient_first)
                        if key2 not in lookup:
                            lookup[key2] = client_id
            except Exception:
                continue

        def find_client_id(row):
            # Use approved_date where available, otherwise fallback to requested_date or created_at
            date_to_use = None
            if pd.notna(row.get("approved_date")):
                date_to_use = row.get("approved_date")
            elif pd.notna(row.get("requested_date")):
                date_to_use = row.get("requested_date")
            elif pd.notna(row.get("created_at")):
                date_to_use = row.get("created_at")
            if date_to_use is not None and pd.notna(date_to_use) and pd.notna(row.get("customer_name")):
                try:
                    cd = date_to_use.date()
                except Exception:
                    return "-"
                customer_name = str(row.get("customer_name") or "").lower().strip()
                norm = customer_name.split(" ")[0] if customer_name else ""
                full_name = customer_name
                # Try exact token match on the same date
                val = lookup.get((cd, norm)) or lookup.get((cd, full_name))
                if val:
                    return val
                # Also try neighboring dates (±1 day) to tolerate timezone/create-date differences
                for delta in (timedelta(days=-1), timedelta(days=1)):
                    try:
                        kdate = (date_to_use + delta).date()
                    except Exception:
                        continue
                    val = lookup.get((kdate, norm)) or lookup.get((kdate, full_name))
                    if val:
                        return val
                # Finally, fall back to looser substring matching against stored recipients for the same date and neighbors
                for d_offset in (0, -1, 1):
                    try:
                        kdate = (date_to_use + timedelta(days=d_offset)).date()
                    except Exception:
                        continue
                    for (lk_date, lk_rec), cid in lookup.items():
                        if lk_date == kdate and norm and norm in (lk_rec or ""):
                            return cid
                return "-"
            return "-"

        df["client_id"] = df.apply(find_client_id, axis=1)
    else:
        df["client_id"] = "-"

    df["inbound_status"] = "-"
    df["inbound_update_date"] = "-"
    try:
        non_blank_client = df["client_id"].astype(str).str.strip().replace("", "-")
        has_client = non_blank_client.ne("-")
        if has_client.any() and (min_window is not None and max_window is not None):
            status_map = fetch_pn_latest_status_by_client(
                store_key,
                (min_window - timedelta(days=7)) if hasattr(min_window, 'date') else (min_window - timedelta(days=7)),
                (max_window + timedelta(days=7)) if hasattr(max_window, 'date') else (max_window + timedelta(days=7)),
            )
            if status_map:
                df.loc[has_client, "inbound_status"] = non_blank_client[has_client].map(
                    lambda c: (status_map.get(str(c)) or {}).get("inbound_status", "-") if pd.notna(c) else "-"
                )
                df.loc[has_client, "inbound_update_date"] = non_blank_client[has_client].map(
                    lambda c: (status_map.get(str(c)) or {}).get("inbound_update_date", "-") if pd.notna(c) else "-"
                )
    except Exception as e:
        logger.warning(f"[PN Inbound Status Map] {store_key}: {e}")

    # Tracking status from scrape
    def fmt_tracking_status(row):
        tn  = str(row.get("tracking_number", "")).strip()
        cs  = row.get("courier_status")
        cs_str = str(cs).strip() if cs is not None else ""
        if not tn or tn == "-":
            return "No tracking number"
        if cs_str and cs_str not in ("None", ""):
            return cs_str
        return "Status not scraped"

    df["tracking_status"] = df.apply(fmt_tracking_status, axis=1)
    df["is_cc"] = df["tracking_status"].str.lower().str.contains("cancelled", na=False)

    def detect_failures(row):
        failures = []
        if "cancelled" in str(row.get("tracking_status", "")).lower():
            failures.append("COURIER_CANCELLED")
        if row.get("status", "").lower() in ("approved", "received") and not str(row.get("tracking_number", "")).strip():
            failures.append("COURIER_CANCELLED")
        if row.get("status", "").lower() == "received" and row.get("resolution_actioned", "").lower() != "yes":
            failures.append("NO_RESOLUTION")
        return ", ".join(failures)

    df["failures"] = df.apply(detect_failures, axis=1)
    return df


def get_enriched_store_df(store_key: str) -> pd.DataFrame:
    raw_key = f"rma_df_{store_key}"
    enr_key = f"rma_df_enriched_{store_key}"
    raw_df = st.session_state.get(raw_key)
    if raw_df is None:
        return pd.DataFrame()
    if st.session_state.get(enr_key) is None:
        st.session_state[enr_key] = enrich_rma_dataframe(raw_df, store_key) if not raw_df.empty else raw_df
    return st.session_state[enr_key]


def compute_counts(df: pd.DataFrame) -> Dict[str, int]:
    if df.empty:
        return {}
    c: Dict[str, int] = {}
    sl = df["status"].str.lower()
    c["Total Open"]            = len(df[sl.isin(["pending", "approved", "received"])])
    c["Pending"]               = len(df[sl == "pending"])
    c["Approved"]              = len(df[sl == "approved"])
    c["Received"]              = len(df[sl == "received"])
    c["In Transit"]            = len(df[df["tracking_status"].str.lower().str.contains("routing delivery|out for delivery", na=False)])
    c["Submitted"]             = len(df[(sl == "approved") & df["tracking_status"].str.lower().str.contains("submitted to courier", na=False)])
    c["Delivered"]             = len(df[(sl == "approved") & df["tracking_status"].str.lower().str.contains("delivered", na=False)])
    c["Courier Cancelled"]     = len(df[df["is_cc"]])
    c["No Tracking"]           = len(df[(sl.isin(["approved", "received"])) & ((df["tracking_number"] == "") | (df["tracking_number"] == "-"))])
    c["Resolution Actioned"]   = len(df[df["resolution_actioned"].str.lower() == "yes"])
    c["No Resolution Actioned"] = len(df[(sl == "received") & (df["resolution_actioned"].str.lower() != "yes")])
    c["Flagged"]               = int(df["is_flagged"].sum())
    c["Issues"]                = c["No Tracking"] + c["Courier Cancelled"] + c.get("Flagged", 0)
    return c

# ─────────────────────────────────────────────
# ⑫ FILTER LOGIC
# ─────────────────────────────────────────────
FILTER_MAP = {
    "Pending Requests":    lambda d: d["status"].str.lower() == "pending",
    "Received":            lambda d: d["status"].str.lower() == "received",
    "Courier Cancelled":   lambda d: d["tracking_status"].str.lower().str.contains("courier cancelled", na=False),
    "Approved > Submitted":lambda d: (d["status"].str.lower() == "approved") & d["tracking_status"].str.lower().str.contains("submitted to courier", na=False),
    "Approved > Delivered":lambda d: (d["status"].str.lower() == "approved") & d["tracking_status"].str.lower().str.contains("delivered", na=False),
    "No Tracking":         lambda d: (d["status"].str.lower().isin(["approved","received"])) & ((d["tracking_number"] == "") | (d["tracking_number"] == "-")),
    "Resolution Actioned": lambda d: d["resolution_actioned"].str.lower() == "yes",
    "No Resolution Actioned": lambda d: (d["status"].str.lower() == "received") & (d["resolution_actioned"].str.lower() != "yes"),
    "In Transit":          lambda d: d["tracking_status"].str.lower().str.contains("routing delivery|out for delivery", na=False),
    "Issues":              lambda d: (
        ((d["status"].str.lower().isin(["approved","received"])) & ((d["tracking_number"]=="") | (d["tracking_number"]=="-"))) |
        d["tracking_status"].str.lower().str.contains("courier cancelled", na=False) |
        d["is_flagged"]
    ),
    "Flagged": lambda d: d["is_flagged"],
}


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or not st.session_state.get("active_filters"):
        return df
    mask = pd.Series(False, index=df.index)
    for f in st.session_state.active_filters:
        if f in FILTER_MAP:
            mask |= FILTER_MAP[f](df)
    return df[mask]


def apply_additional_filters(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    d = df.copy()
    if st.session_state.get("status_multi"):
        d = d[d["status"].isin(st.session_state.status_multi)]
    if st.session_state.get("res_multi"):
        d = d[d["resolution_type"].isin(st.session_state.res_multi)]
    actioned = st.session_state.get("actioned_multi", [])
    if set(actioned) == {"Yes"}:
        d = d[d["resolution_actioned"].str.lower() == "yes"]
    elif set(actioned) == {"No"}:
        d = d[d["resolution_actioned"].str.lower() != "yes"]
    if st.session_state.get("tracking_multi"):
        d = d[d["tracking_status"].isin(st.session_state.tracking_multi)]
    q = st.session_state.get("search_query_input", "").strip().lower()
    if q:
        mask = (
            d["rma_id"].astype(str).str.lower().str.contains(q, na=False) |
            d["order_name"].astype(str).str.lower().str.contains(q, na=False) |
            d["tracking_number"].astype(str).str.lower().str.contains(q, na=False) |
            d["customer_name"].astype(str).str.lower().str.contains(q, na=False)
        )
        d = d[mask]
    return d


def normalize_order_search_value(value: Any) -> str:
    text = "" if value is None else str(value)
    return re.sub(r"\s+", " ", text).strip().lower()


def parse_search_terms(query: str) -> List[str]:
    if not query:
        return []
    terms: List[str] = []
    for raw_term in re.split(r"[,\r\n]+", str(query)):
        term = normalize_order_search_value(raw_term)
        if term:
            terms.append(term)
    return terms


def _normalized_search_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series("", index=df.index)
    return df[column].astype(str).map(normalize_order_search_value)


def build_consolidated_search_mask(df: pd.DataFrame, query: str) -> pd.Series:
    normalized_query = normalize_order_search_value(query)
    if not normalized_query:
        return pd.Series(True, index=df.index)

    rma_values = _normalized_search_series(df, "rma_id")
    order_values = _normalized_search_series(df, "order_name")
    tracking_values = _normalized_search_series(df, "tracking_number")
    customer_values = _normalized_search_series(df, "customer_name")
    terms = parse_search_terms(query)

    if len(terms) <= 1:
        return (
            rma_values.str.contains(normalized_query, na=False, regex=False) |
            order_values.str.contains(normalized_query, na=False, regex=False) |
            tracking_values.str.contains(normalized_query, na=False, regex=False) |
            customer_values.str.contains(normalized_query, na=False, regex=False)
        )

    term_set = set(terms)
    hashless_terms = {term.lstrip("#") for term in terms}
    order_hashless = order_values.str.lstrip("#")

    order_mask = order_values.isin(term_set) | order_hashless.isin(hashless_terms)
    fallback_mask = pd.Series(False, index=df.index)
    for term in terms:
        fallback_mask |= (
            rma_values.str.contains(term, na=False, regex=False) |
            tracking_values.str.contains(term, na=False, regex=False) |
            customer_values.str.contains(term, na=False, regex=False)
        )
    return order_mask | fallback_mask


def toggle_filter(f: str):
    if "active_filters" not in st.session_state:
        st.session_state.active_filters = set()
    if f in st.session_state.active_filters:
        st.session_state.active_filters.discard(f)
    else:
        st.session_state.active_filters.add(f)


def clear_all_filters():
    st.session_state.status_multi = []
    st.session_state.res_multi    = []
    st.session_state.actioned_multi = []
    st.session_state.tracking_multi = []
    st.session_state.search_query_input = ""
    st.session_state.active_filters = set()

# ─────────────────────────────────────────────
# ⑬ OPS LOG
# ─────────────────────────────────────────────
def append_ops_log(msg: str):
    if "ops_log" not in st.session_state:
        st.session_state.ops_log = []
    st.session_state.ops_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def show_ops_log():
    log = st.session_state.get("ops_log", [])
    if not log:
        st.info("No activity logged.")
        return
    st.markdown(
        f'<div style="background:#0a0a0a;color:#00ff00;padding:12px;border-radius:6px;'
        f'font-family:monospace;font-size:12px;max-height:350px;overflow-y:auto;border:1px solid #00ff00;">'
        f'<pre style="margin:0;white-space:pre-wrap;">{html_lib.escape(chr(10).join(log[-50:]))}</pre>'
        f'</div>',
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
# ⑭ CSS INJECTION
# ─────────────────────────────────────────────
def inject_css(accent: str, accent_dark: str, dark_mode: bool = True):
    rgb_accent = hex_to_rgb_str(accent)

    if dark_mode:
        root_vars = f""":root {{
    /* Crisp but lighter dark palette */
    --bg:        #1b3150;   /* calmer page background */
    --bg2:       #243f63;   /* sidebar / panels */
    --bg3:       #2f567c;   /* cards and surfaces */
    --border:    #3f5f86;   /* softer border */
    --border2:   #5280a4;   /* secondary border */
    --text:      #e9f1fb;   /* softer white */
    --muted:     #9bb1cc;   /* calmer muted */
    --dim:       #96aebc;   /* dim text */
    --accent:    {accent};
    --accent-dk: {accent_dark};
    --green:     #4dc37b;
    --amber:     #f3c75a;
    --red:       #f28c8b;
    --purple:    #8a7eff;
    --blue:      #5b97ff;
    --font:      'Barlow', sans-serif;
    --font-cond: 'Barlow Condensed', sans-serif;
    --mono:      'IBM Plex Mono', monospace;
}}"""
    else:
        root_vars = f""":root {{
    /* Light / soft palette */
    --bg:        #f7fafc;
    --bg2:       #f3f4f6;
    --bg3:       #ffffff;
    --border:    #e6e9ef;
    --border2:   #e1e5ec;
    --text:      #0f1724;
    --muted:     #64748b;
    --dim:       #475569;
    --accent:    {accent};
    --accent-dk: {accent_dark};
    --green:     #16a34a;
    --amber:     #f59e0b;
    --red:       #ef4444;
    --purple:    #7c3aed;
    --blue:      #2563eb;
    --font:      'Barlow', sans-serif;
    --font-cond: 'Barlow Condensed', sans-serif;
    --mono:      'IBM Plex Mono', monospace;
}}"""

    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&family=Barlow:wght@300;400;500;600&display=swap');

{root_vars}

html, body, [class*="css"] {{
    font-family: var(--font) !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}}

#MainMenu, footer {{ visibility: hidden; }}
.stDeployButton {{ display: none !important; }}
.block-container {{ padding: 3rem 1.5rem 4rem !important; max-width: 100% !important; }}

/* MASTHEAD */
.masthead {{
    background: linear-gradient(135deg, {accent_dark}22 0%, {accent}11 50%, transparent 100%);
    border-bottom: 2px solid {accent}44;
    padding: 1rem 1.5rem;
    margin: -1rem -1.5rem 1.5rem -1.5rem;
    display: flex; align-items: center; gap: 1rem;
}}
.masthead-brand {{
    font-family: var(--font-cond);
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: {accent};
    line-height: 1;
}}
.masthead-sub {{
    font-family: var(--mono);
    font-size: 0.68rem;
    color: var(--muted);
    letter-spacing: 0.1em;
    margin-top: 0.15rem;
}}
.masthead-divider {{
    width: 1px; height: 50px;
    background: var(--border2);
    margin: 0 0.5rem;
}}
.masthead-hub {{
    font-family: var(--font-cond);
    font-size: 1rem; font-weight: 700;
    color: var(--text);
    text-transform: uppercase;
    letter-spacing: 0.06em;
}}

/* METRIC CARDS (clickable, same pattern as Levi's) */
.metric-card {{
    background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(0,0,0,0.02));
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1rem 0.6rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    cursor: pointer;
    transition: border-color 0.18s, background 0.18s, box-shadow 0.18s, transform 0.12s;
    box-shadow: 0 6px 18px rgba(2,6,23,0.08);
}}
.metric-card::before {{
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, rgba({rgb_accent},0.9), rgba({rgb_accent},0.4));
    transition: opacity 0.18s;
    opacity: 0.18;
}}
.metric-card:hover {{ 
    border-color: var(--accent); 
    background: rgba({rgb_accent},0.06); 
    box-shadow: 0 10px 30px rgba(2,6,23,0.12);
    transform: translateY(-3px);
}}
.metric-card.selected {{
    border-color: var(--accent);
    background: rgba({rgb_accent},0.12);
}}
.metric-card.selected::before {{ opacity: 1; }}
.metric-card .count {{
    font-family: var(--font-cond);
    font-size: 2.2rem; font-weight: 800;
    color: var(--text); line-height: 1;
    transition: color 0.15s;
}}
.metric-card .label {{
    font-size: 0.78rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--muted); margin-top: 0.35rem;
}}
.metric-card.selected .count {{ color: var(--accent); }}

/* Responsive grid for metric cards */
.metric-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    align-items: stretch;
    margin-bottom: 0.6rem;
}}
.metric-card .sub-metrics {{
    display:flex; justify-content:space-between; gap:8px; margin-top:0.6rem; font-size:0.9rem; color:var(--muted);
}}
.metric-card .sub-metrics .item {{ display:flex; flex-direction:column; align-items:center; gap:2px; }}
.metric-card .history {{ font-size:0.72rem; color:var(--dim); margin-top:0.4rem; text-align:center; }}

/* Filter button (invisible underneath metric card) */
.filter-button-wrapper .stButton button {{
    opacity: 0 !important;
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    width: 100%; height: 100%;
    cursor: pointer !important;
}}

/* CONNECTION STATUS */
.connection-status {{
    font-family: var(--mono);
    font-size: 0.72rem;
    color: var(--muted);
    padding: 0.4rem 0;
    margin-bottom: 0.5rem;
}}

/* SECTION DIVIDER */
.section-label {{
    font-family: var(--mono);
    font-size: 0.62rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: var(--dim);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.4rem;
    margin: 1.2rem 0 0.8rem;
}}

/* INBOUND CARDS */
.ib-card {{ 
    background: var(--bg3); 
    border: 1px solid var(--border); 
    border-radius: 7px; 
    padding: 0.9rem 1.1rem; 
    margin-bottom: 0.5rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.12), 0 1px 2px rgba(0,0,0,0.24);
}}
.ib-card.variance  {{ border-left: 3px solid var(--red); }}
.ib-card.in-progress {{ border-left: 3px solid var(--amber); }}
.ib-card.complete  {{ border-left: 3px solid var(--green); }}

/* PN ALERT */
.alert-variance {{
    background: rgba(220, 53, 69, 0.1);
    border: 1px solid rgba(220, 53, 69, 0.4);
    border-radius: 7px; padding: 0.8rem 1rem;
    font-size: 0.82rem; color: #f8d7da;
    margin-bottom: 0.75rem;
}}

/* ITEMS TABLE */
.items-table {{ width:100%; border-collapse:collapse; font-family:var(--mono); font-size:0.72rem; margin-top:0.6rem; }}
.items-table th {{ padding:0.35rem 0.5rem; background:rgba(255,255,255,0.03); color:var(--muted); font-weight:500; text-transform:uppercase; letter-spacing:0.07em; font-size:0.62rem; text-align:left; }}
.items-table td {{ padding:0.35rem 0.5rem; border-top:1px solid var(--border); color:var(--text); }}
.items-table .var-row {{ background:rgba(220, 53, 69, 0.1); }}
.var-flag {{ color:#f8d7da; font-weight:700; }}

/* SYNC BAR */
.sync-bar {{
    position: fixed; bottom: 0; left: 0; right: 0;
    background: var(--bg2); border-top: 1px solid var(--border);
    padding: 0.3rem 1.5rem;
    font-family: var(--mono); font-size: 0.62rem; color: var(--dim);
    display: flex; justify-content: space-between; z-index: 9999;
}}

/* Streamlit overrides */
.stButton button {{
    background: var(--bg3) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: var(--font) !important;
    font-size: 0.82rem !important;
    border-radius: 6px !important;
    transition: background 0.15s, border-color 0.15s;
}}
.stButton button:hover {{
    border-color: var(--accent) !important;
    background: rgba({rgb_accent},0.1) !important;
}}
button[kind="primary"] {{
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #000 !important;
    font-weight: 700 !important;
}}

[data-testid="stSidebar"] {{
    background: var(--bg2) !important;
    border-right: 1px solid var(--border) !important;
}}
[data-testid="stSidebar"] .stButton button {{
    width: 100%;
}}

div[data-testid="stExpander"] {{
    background: var(--bg3) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.12), 0 1px 2px rgba(0,0,0,0.24);
}}

.stDataFrame {{ border: 1px solid var(--border) !important; border-radius: 6px !important; }}
.stAlert {{ border-radius: 6px !important; }}

.api-panel {{ background:var(--bg3); border:1px solid var(--border); border-radius:8px; padding:12px; margin-bottom:10px; }}
.api-panel h3 {{ color:var(--accent); font-family:var(--mono); font-size:0.82rem; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:8px; }}
.api-setting {{ margin-bottom:8px; padding:7px 9px; background:rgba(0,0,0,0.2); border-radius:5px; }}
.api-setting-label {{ color:var(--muted); font-family:var(--mono); font-size:0.65rem; text-transform:uppercase; letter-spacing:0.08em; }}
.api-setting-value {{ color:var(--accent); font-family:var(--mono); font-weight:600; font-size:0.78rem; }}

.perf-metrics {{ display:flex; justify-content:space-around; background:var(--bg3); border:1px solid var(--border); border-radius:7px; padding:9px; margin-top:8px; }}
.perf-metric {{ text-align:center; padding:0 10px; }}
.perf-metric .value {{ font-family:var(--mono); font-size:1rem; font-weight:700; color:var(--blue); }}
.perf-metric .label {{ font-family:var(--mono); font-size:0.6rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.07em; }}

.rows-count {{ font-family:var(--mono); font-size:0.75rem; color:var(--muted); margin-bottom:8px; }}
.rows-count .value {{ font-weight:700; color:var(--green); }}
.sync-time-bar {{ font-family:var(--mono); font-size:0.65rem; color:var(--dim); text-align:center; margin-top:8px; }}

.table-actions-left {{ display:flex; gap:8px; margin-bottom:8px; }}

/* Global run overlay while Streamlit spinner is visible */
body:has(div[data-testid="stSpinner"])::before {{
    content: "";
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.5);
    z-index: 999;
    pointer-events: none;
}}

</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ⑮ DIALOGS
# ─────────────────────────────────────────────
@st.dialog("RMA Actions", width="large")
def show_rma_actions_dialog(row_data: pd.Series, store_key: str):
    raw_rma_id = row_data.get("RMA ID", "")
    rma_id = raw_rma_id.split("rmaid=")[-1] if "rmaid=" in str(raw_rma_id) else str(raw_rma_id)
    shipment_id = safe_get(row_data.get("json_data", {}), "shipments.0.shipmentId")
    existing_tracking = row_data.get("tracking_number", "")
    cfg = STORE_CONFIG[store_key]

    st.markdown(f"**{cfg['display_name']} — RMA:** `{rma_id}`")
    tab_comments, tab_tracking, tab_details = st.tabs(["Comment Timeline", "Update Tracking", "RMA Details"])

    with tab_comments:
        comments = safe_get(row_data.get("json_data", {}), "comments", []) or []
        with st.container(height=350):
            if not comments:
                st.info("No comments for this RMA.")
            else:
                for c in sorted(comments, key=lambda x: x.get("datetime", ""), reverse=True):
                    dt_str = format_date(safe_parse_date_iso(c.get("datetime")))
                    author = c.get("triggeredBy", "System")
                    st.markdown(f"**{dt_str}** · *{author}*")
                    st.markdown(f"> {c.get('htmlText','')}", unsafe_allow_html=True)
                    st.markdown("---")
        with st.form(f"comment_form_{rma_id}"):
            new_comment = st.text_area("Add comment", height=80)
            if st.form_submit_button("Post Comment"):
                if new_comment.strip():
                    ok = post_rma_comment(store_key, rma_id, new_comment)
                    if ok:
                        st.success("Posted!")
                        append_ops_log(f"Comment posted to RMA {rma_id} [{cfg['display_name']}]")
                        st.cache_data.clear()
                        st.rerun()
                    else:
                        st.error("Failed to post comment.")

    with tab_tracking:
        new_tn = st.text_input("New Tracking Number (OPT-)", value=existing_tracking)
        if st.button("Run Full Update Sequence"):
            if new_tn and new_tn.strip():
                if run_update_sequence(store_key, rma_id, new_tn):
                    # Invalidate caches and rerun to see the changes
                    st.cache_data.clear()
                    st.rerun()
            else:
                st.warning("New Tracking Number cannot be empty.")

    with tab_details:
        st.json(row_data.get("json_data", {}))


@st.dialog("System Logs & Metrics", width="large")
def show_data_table_log():
    st.subheader("Activity Log")
    show_ops_log()

    st.subheader("Performance Metrics")
    metrics = _load_file(PERFORMANCE_FILE, PerformanceMetrics)
    if not metrics.api_call_times:
        st.info("No performance metrics recorded yet. Run a sync to gather data.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg API Response Time", f"{metrics.avg_response_time:.3f}s", help="Average time for a single ReturnGO API call.")
        c2.metric("Last Sync Duration", f"{metrics.last_sync_duration:.2f}s", help="Duration of the last full or incremental data sync.")
        c3.metric("Recent API Calls", str(len(metrics.api_call_times)), help="Count of recent API calls (up to 100).")

        if len(metrics.api_call_times) > 1:
            st.write("##### Recent API Call Durations (seconds)")
            chart_data = pd.DataFrame({"Duration (s)": metrics.api_call_times})
            st.area_chart(chart_data)

    if st.button("Clear Activity Log"):
        st.session_state.ops_log = []
        st.rerun()

@st.dialog("RMAs Requested on Selected Date")
def show_rmas_for_date_dialog(df, selected_date):
    st.write(f"Displaying RMAs requested on {selected_date.strftime('%Y-%m-%d')}")
    rmas_on_date = df[df['requested_date'].dt.date == selected_date].copy()
    
    # Consistent column naming with other tables
    rmas_on_date = rmas_on_date.rename(columns={
        "rma_id": "RMA ID", "order_name": "Order", "customer_name": "Customer Name", "status": "Current Status"
    })
    
    display_cols = ['Store', 'RMA ID', 'Order', 'Customer Name', 'Current Status']
    # Ensure all columns exist
    for col in display_cols:
        if col not in rmas_on_date.columns:
            rmas_on_date[col] = "-"
            
    st.dataframe(rmas_on_date[display_cols], hide_index=True, width='stretch')


# ─────────────────────────────────────────────
# ⑯ METRIC CARD RENDER
# ─────────────────────────────────────────────
def render_metric_card(col, label: str, count_key: str, filter_name: str, counts: dict):
    count = counts.get(count_key, 0)
    is_selected = filter_name in st.session_state.get("active_filters", set())
    cls = "metric-card selected" if is_selected else "metric-card"
    with col:
        st.markdown(f'<div class="{cls}"><div class="count">{count}</div><div class="label">{label}</div></div>',
                    unsafe_allow_html=True)
        st.markdown("<div class='filter-button-wrapper'>", unsafe_allow_html=True)
        if st.button("⬛", key=f"btn_fc_{filter_name}_{st.session_state.get('active_store','')}", use_container_width=True):
            toggle_filter(filter_name)
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ⑰ DATA TABLE
# ─────────────────────────────────────────────
def create_tracking_url(tn: str) -> str:
    if not tn or tn == "-":
        return "-"
    clean = tn.replace(" ↻", "").strip()
    return f"https://portal.thecourierguy.co.za/track?ref={clean}"


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Excel-friendly UTF-8 CSV bytes with BOM for safer delimiter parsing."""
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")


def render_data_table(display_df: pd.DataFrame, display_cols: list, store_key: str):
    total_rows = len(display_df)
    st.markdown(f'<div class="rows-count">Rows: <span class="value">{total_rows}</span></div>',
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1, 6])
    with col1:
        st.download_button("CSV", dataframe_to_csv_bytes(display_df[display_cols]),
                           f"{store_key}_rmas_{datetime.now().strftime('%Y%m%d_%H%M')}.csv", "text/csv",
                           key=f"dl_{store_key}")
    with col2:
        if st.button("Autosize", key=f"autosize_{store_key}"):
            st.session_state.table_autosize = not st.session_state.get("table_autosize", False)
            st.rerun()

    base_cfg = {
        "No":               st.column_config.TextColumn("No", width="small"),
        "RMA ID":           st.column_config.LinkColumn("RMA ID", display_text=r"rmaid=([^&]*)"),
        "Order":            st.column_config.TextColumn("Order"),
        "Customer Name":    st.column_config.TextColumn("Customer Name"),
        "Client ID":        st.column_config.TextColumn("Client ID"),
        "Inbound Status":   st.column_config.TextColumn("Inbound Status"),
        "Inbound update Date": st.column_config.TextColumn("Inbound update Date"),
        "Current Status":   st.column_config.TextColumn("Current Status"),
        "Tracking Number":  st.column_config.LinkColumn("Tracking Number", display_text=r"(OPT-[^↻\s]*)"),
        "Tracking Status":  st.column_config.TextColumn("Tracking Status"),
        "Requested date":   st.column_config.TextColumn("Requested date"),
        "Approved date":    st.column_config.TextColumn("Approved date"),
        "Received date":    st.column_config.TextColumn("Received date"),
        "Days since requested": st.column_config.NumberColumn("Days since requested", format="%d"),
        "Days since credit":    st.column_config.NumberColumn("Days since credit", format="%d"),
        "Last RMA Update":  st.column_config.TextColumn("Last RMA Update"),
        "resolutionType":   st.column_config.TextColumn("resolutionType"),
        "Resolution actioned": st.column_config.TextColumn("Resolution actioned"),
        "Is Tracking Updated": st.column_config.TextColumn("Is Tracking Updated"),
        "failures":         st.column_config.TextColumn("failures"),
    }

    def _style(df: pd.DataFrame):
        """Apply enhanced conditional styling consistent with Levi's dashboard."""
        s = pd.DataFrame("", index=df.index, columns=df.columns)

        # Green highlight for RefundToStoreCredit, actioned, credited < 30 days
        if "resolutionType" in df.columns and "Resolution actioned" in df.columns and "Days since credit" in df.columns:
            mask_green = (df['resolutionType'].astype(str).str.contains("RefundToStoreCredit", na=False)) & \
                         (df['Resolution actioned'] == 'Yes') & \
                         (pd.to_numeric(df['Days since credit'], errors='coerce') < 30)
            s.loc[mask_green, :] = 'background-color: rgba(74, 222, 128, 0.4);'

            # Neon blue for >= 30 days
            mask_blue = (df['resolutionType'].astype(str).str.contains("RefundToStoreCredit", na=False)) & \
                        (df['Resolution actioned'] == 'Yes') & \
                        (pd.to_numeric(df['Days since credit'], errors='coerce') >= 30)
            s.loc[mask_blue, :] = 'background-color: rgba(96, 165, 250, 0.4);'

        # Pending rows -> light orange
        if 'RMA Status' in df.columns:
            pending_mask = df['RMA Status'].astype(str).str.lower() == 'pending'
            s.loc[pending_mask, :] = 'background-color: rgba(255, 224, 178, 0.8);'

        # Orange for tracking-updated indicator when present in last update
        if 'Last RMA Update' in df.columns and 'Is Tracking Updated' in df.columns:
            orange_mask = df['Last RMA Update'].astype(str).str.contains("OPT", na=False)
            s.loc[orange_mask, 'Is Tracking Updated'] = 'background-color: rgba(251, 146, 60, 0.5);'

        # Yellow for NO_RESOLUTION
        if 'failures' in df.columns:
            no_resolution_mask = df['failures'].astype(str).str.contains('NO_RESOLUTION', na=False)
            s.loc[no_resolution_mask, :] = 'background-color: rgba(253, 224, 71, 0.4);'

            # Red for courier cancelled / missing tracking
            other_failures_mask = df['failures'].astype(str).str.contains('COURIER_CANCELLED|MISSING_TRACKING', na=False) \
                                  | (df.get('Tracking Status', pd.Series()).astype(str) == 'No tracking number')
            s.loc[other_failures_mask, :] = 'background-color: rgba(220, 38, 38, 0.35); color: #fee2e2;'

        # Highlight resolution action cell
        if 'Resolution actioned' in df.columns and 'Current Status' in df.columns:
            res_actioned_mask = (df['Resolution actioned'] == 'Yes') & (df['Current Status'] == 'Approved')
            s.loc[res_actioned_mask, 'Resolution actioned'] = 'background-color: rgba(253, 224, 71, 0.4);'

        return s

    table_df = display_df[display_cols].copy()
    df_style = display_df.copy()
    if "json_data" in df_style.columns:
        df_style = df_style.drop(columns=["json_data"])

    sel = st.dataframe(
        df_style.style.apply(_style, axis=None),
        height=680,
        hide_index=True,
        column_config=base_cfg,
        on_select="rerun",
        selection_mode="single-row",
        column_order=display_cols,
        key=f"rma_table_{store_key}",
    )

    sel_rows = sel.get("selection", {}).get("rows", []) if isinstance(sel, dict) else []
    if sel_rows and not st.session_state.pop("suppress_row_dialog", False):
        show_rma_actions_dialog(display_df.iloc[int(sel_rows[0])], store_key)

    remain = RATE_LIMIT_INFO.get("remaining")
    limit  = RATE_LIMIT_INFO.get("limit")
    if isinstance(remain, (int, str)) and isinstance(limit, (int, str)):
        try:
            if int(remain) < int(limit) * 0.2:
                st.warning(f"⚠️ API quota low: {remain}/{limit}")
        except (ValueError, TypeError):
            pass

    last = st.session_state.get("last_sync_time")
    if last:
        try:
            last_local = last.astimezone(DISPLAY_TZ)
            last_display = last_local.strftime("%Y-%m-%d %H:%M:%S") + f" {DISPLAY_TZ_NAME}"
        except Exception:
            last_display = last.strftime("%Y-%m-%d %H:%M:%S UTC")
    else:
        last_display = "Never"
    st.markdown(
        f'<div class="sync-time-bar">Last sync: {last_display}</div>',
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
# ⑱ INBOUND CONTROL CENTRE TAB
# ─────────────────────────────────────────────
def _ib_status_badge(rec: dict) -> str:
    c = rec["status_color"]
    return (f'<span style="display:inline-flex;align-items:center;gap:4px;padding:2px 8px;'
            f'border-radius:4px;background:{c}22;color:{c};border:1px solid {c}44;'
            f'font-family:var(--mono);font-size:0.68rem;font-weight:700;">'
            f'{rec["status_label"]}</span>')


def render_inbound_card(rec: dict):
    with st.expander(
        f'{rec["client_ref"]}  ·  {rec["status_label"]}  ·  {rec["item_count"]} SKU  ·  {rec["expected_units"]} units',
        expanded=False,
    ):
        c1, c2, c3, c4 = st.columns(4)
        for col, lbl, val in [
            (c1, "CLIENT REF",       rec["client_ref"]),
            (c2, "SUPPLIER REF",     rec["supplier_ref"]),
            (c3, "EST. ARRIVAL",     rec["est_arrival"]),
            (c4, "LAST EVENT",       rec["last_event_str"]),
        ]:
            with col:
                st.markdown(
                    f'<div style="font-family:var(--mono);font-size:0.62rem;color:var(--muted);text-transform:uppercase;">{lbl}</div>'
                    f'<div style="font-family:var(--mono);font-size:0.85rem;color:var(--text);">{val}</div>',
                    unsafe_allow_html=True,
                )
        if rec["status_code"] == 200:
            st.markdown(
                f'<div style="background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.3);border-radius:6px;'
                f'padding:0.5rem 0.9rem;font-family:var(--mono);font-size:0.76rem;color:#fbbf24;margin:0.6rem 0;">'
                f'🚚 Awaiting — Supplier Ref: <b>{rec["supplier_ref"]}</b> · Courier: <b>{rec["courier"]}</b> · Waybill: <b>{rec["waybill"]}</b>'
                f'</div>',
                unsafe_allow_html=True,
            )
        if rec["is_variance"]:
            st.markdown(
                f'<div style="background:rgba(239,68,68,0.07);border:1px solid rgba(239,68,68,0.3);border-radius:6px;'
                f'padding:0.5rem 0.9rem;font-family:var(--mono);font-size:0.76rem;color:#f87171;margin:0.6rem 0;">'
                f'⚠️ VARIANCE — Quantities received do not match manifest. Executive review required.'
                f'</div>',
                unsafe_allow_html=True,
            )
        items = rec.get("raw_items", [])
        if items:
            rows_html = ""
            for item in items:
                exp  = item.get("qty", 0) or 0
                rcvd = item.get("receivedQty", 0) or 0
                var  = rcvd != 0 and rcvd != exp
                row_cls = ' class="var-row"' if var else ""
                rcvd_txt = f"<span class=var-flag>⚠️ {rcvd}</span>" if var else (rcvd or "—")
                rows_html += (
                    f'<tr{row_cls}>'
                    f'<td>{item.get("itemNo","—")}</td>'
                    f'<td>{item.get("name","—") or "—"}</td>'
                    f'<td style="text-align:right">{exp}</td>'
                    f'<td style="text-align:right">{rcvd_txt}</td>'
                    f'</tr>'
                )
            st.markdown(
                f'<table class="items-table"><thead><tr>'
                f'<th>SKU</th><th>Name</th><th style="text-align:right">Expected</th><th style="text-align:right">Received</th>'
                f'</tr></thead><tbody>{rows_html}</tbody></table>',
                unsafe_allow_html=True,
            )
        events = rec.get("raw_events", [])
        if events:
            with st.expander("📋 Event Timeline", expanded=False):
                tl = ""
                for ev in events:
                    code  = ev.get("code", "")
                    meta  = PN_INBOUND_STATUS.get(code, {"color": "#6b7280", "emoji": "•"})
                    tl += (
                        f'<div style="padding:3px 0;border-bottom:1px solid rgba(255,255,255,0.04);'
                        f'font-family:var(--mono);font-size:0.7rem;">'
                        f'<span style="color:{meta["color"]}">{meta["emoji"]} {ev.get("description","")}</span>'
                        f'<span style="color:var(--muted);float:right">{_fmt_pn_ts(ev.get("timeStamp",""))}</span>'
                        f'</div>'
                    )
                st.markdown(f'<div>{tl}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div style="font-family:var(--mono);font-size:0.62rem;color:var(--dim);margin-top:0.6rem;">'
            f'PN ID: {rec["pn_id"]} · Type: {rec["inbound_type"]} · Created: {rec["create_date"]}'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_inbound_tab(store_key: str):
    """Parcelninja Inbound Control Centre — integrated as a tab."""
    cfg = STORE_CONFIG[store_key]

    col_days, col_refresh, col_info = st.columns([1, 1, 4])
    with col_days:
        days = st.selectbox("Window", [7, 14, 30, 60], index=1,
                            format_func=lambda d: f"Last {d} days",
                            key=f"ib_days_{store_key}", label_visibility="collapsed")
    with col_refresh:
        do_fetch = st.button("Fetch Inbounds", key=f"ib_refresh_{store_key}", type="primary")

    cache_key = f"pn_records_{store_key}"

    if do_fetch or cache_key not in st.session_state:
        with st.spinner(f"Fetching Parcelninja inbounds for {cfg['display_name']}…"):
            st.session_state[cache_key] = fetch_pn_inbounds_enriched(store_key, days)
        append_ops_log(f"Parcelninja inbounds fetched for {cfg['display_name']}: {len(st.session_state[cache_key])} records")

    records: List[dict] = st.session_state.get(cache_key, [])

    if not records:
        st.info("No inbounds found. Click Fetch Inbounds to load data.")
        return

    # KPI row
    total_units  = sum(r["expected_units"] for r in records)
    in_progress  = [r for r in records if r["is_in_progress"]]
    variances    = [r for r in records if r["is_variance"]]
    awaiting     = [r for r in records if r["status_code"] == 200]
    complete     = [r for r in records if r["is_complete"] and not r["is_variance"]]

    kc = st.columns(5)
    for col, cls, lbl, val, sub in [
        (kc[0], "#3b82f6", "Total Inbounds",  str(len(records)),      f"Last {days} days"),
        (kc[1], "#8b5cf6", "Expected Units",  f"{total_units:,}",     "All inbounds"),
        (kc[2], "#f59e0b", "In Progress",     str(len(in_progress)),  "Status < 203"),
        (kc[3], "#ef4444", "Variances",       str(len(variances)),    "Code 204"),
        (kc[4], "#10b981", "Complete",        str(len(complete)),     "Code 203"),
    ]:
        with col:
            st.markdown(
                f'<div style="background:var(--bg3);border:1px solid var(--border2);border-top:2px solid {cls};'
                f'border-radius:7px;padding:0.8rem 1rem;">'
                f'<div style="font-family:var(--mono);font-size:0.6rem;color:var(--muted);text-transform:uppercase;'
                f'letter-spacing:0.09em;">{lbl}</div>'
                f'<div style="font-family:var(--mono);font-size:1.7rem;font-weight:700;color:{cls};">{val}</div>'
                f'<div style="font-family:var(--mono);font-size:0.62rem;color:var(--dim);">{sub}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Variance alert
    if variances:
        refs = ", ".join(r["client_ref"] for r in variances[:5])
        st.markdown(
            f'<div class="alert-variance">⚠️ <b>{len(variances)} VARIANCE(S) — EXECUTIVE REVIEW REQUIRED</b><br>'
            f'References: {refs}{"…" if len(variances) > 5 else ""}</div>',
            unsafe_allow_html=True,
        )

    # In Progress section
    if in_progress:
        st.markdown('<div class="section-label" style="color:#f59e0b;border-color:rgba(245,158,11,0.2);">⏳ In Progress</div>',
                    unsafe_allow_html=True)
        for r in in_progress:
            render_inbound_card(r)

    # All inbounds
    st.markdown('<div class="section-label">📋 All Inbounds</div>', unsafe_allow_html=True)
    sf_col, sort_col, count_col = st.columns([2, 2, 2])
    with sf_col:
        sf = st.selectbox("Filter", ["All", "Awaiting Arrival", "Arrived at Warehouse",
                                     "Being Processed", "Processing Complete",
                                     "Complete — Variance", "In Progress Only"],
                          key=f"ib_sf_{store_key}", label_visibility="collapsed")
    with sort_col:
        sort = st.selectbox("Sort", ["Most Recent", "Awaiting First", "Variance First", "Units ↓"],
                            key=f"ib_sort_{store_key}", label_visibility="collapsed")

    filtered = records[:]
    if sf == "In Progress Only":
        filtered = [r for r in filtered if r["is_in_progress"]]
    elif sf != "All":
        filtered = [r for r in filtered if r["status_label"] == sf]
    if sort == "Awaiting First":
        filtered.sort(key=lambda r: (0 if r["status_code"] == 200 else 1))
    elif sort == "Variance First":
        filtered.sort(key=lambda r: (0 if r["is_variance"] else 1))
    elif sort == "Units ↓":
        filtered.sort(key=lambda r: r["expected_units"], reverse=True)

    with count_col:
        st.markdown(
            f'<div style="font-family:var(--mono);font-size:0.7rem;color:var(--muted);padding-top:0.45rem;">'
            f'{len(filtered)} of {len(records)}</div>',
            unsafe_allow_html=True,
        )

    for r in filtered:
        render_inbound_card(r)

    # Export
    with st.expander("📊 Export as Table"):
        df_exp = pd.DataFrame([{
            "Client Ref": r["client_ref"], "Supplier Ref": r["supplier_ref"],
            "Status": r["status_label"], "Expected Units": r["expected_units"],
            "SKU Count": r["item_count"], "Est. Arrival": r["est_arrival"],
            "Waybill": r["waybill"], "Courier": r["courier"],
            "Last Event": r["last_event_str"],
        } for r in filtered])
        st.dataframe(df_exp, width='stretch', hide_index=True)
        st.download_button("Export CSV", dataframe_to_csv_bytes(df_exp),
                           f"{store_key}_inbounds_{datetime.now().strftime('%Y%m%d_%H%M')}.csv", "text/csv",
                           key=f"ib_csv_{store_key}")



def render_consolidated_tab():
    st.markdown('<div class="section-label">Consolidated RMA Primary Statuses (All Stores)</div>', unsafe_allow_html=True)

    c1, c2, c_spacer = st.columns([2, 2, 6])
    with c1:
        if st.button("Load / Refresh All Stores", key="refresh_all_stores", type="primary", use_container_width=True):
            with st.spinner("Refreshing all stores for consolidated view…"):
                for sk in STORE_CONFIG:
                    st.cache_data.clear()
                    st.session_state[f"rma_df_{sk}"] = fetch_and_cache_store_data(sk)
                    st.session_state[f"rma_df_enriched_{sk}"] = None
            st.session_state["last_sync_time"] = datetime.now(timezone.utc)
            append_ops_log("Consolidated refresh completed for all stores")
            st.rerun()
    with c2:
        if st.button("Sync All Updates", key="sync_all_updates", use_container_width=True):
            with st.spinner("Incrementally syncing all stores..."):
                for sk in STORE_CONFIG:
                    perform_incremental_sync(sk)
                # Clear the cached full-fetch function so any subsequent full reload uses fresh data
                fetch_and_cache_store_data.clear()
                # Update a global last-sync timestamp so the UI shows the latest activity
                st.session_state["last_sync_time"] = datetime.now(timezone.utc)

                # Invalidate and precompute enriched frames so consolidated view refreshes immediately
                for sk in STORE_CONFIG:
                    try:
                        enr_key = f"rma_df_enriched_{sk}"
                        st.session_state[enr_key] = None
                        # Precompute enriched dataframe (may be cached) to ensure counts update
                        st.session_state[enr_key] = get_enriched_store_df(sk)
                    except Exception as e:
                        logger.warning(f"Precompute enriched for {sk} failed: {e}")

                # Build a compact per-store summary of key counts to show to the user
                try:
                    summary_rows: List[dict] = []
                    for sk, scfg in STORE_CONFIG.items():
                        enr = get_enriched_store_df(sk)
                        counts = compute_counts(enr) if enr is not None else {}
                        summary_rows.append({
                            "store_key": sk,
                            "Store": scfg.get("display_name", sk),
                            "Pending": counts.get("Pending", 0),
                            "Approved": counts.get("Approved", 0),
                            "Received": counts.get("Received", 0),
                            "Total Open": counts.get("Total Open", 0),
                        })

                    # Load persistent history map and previous summary
                    history_map = _load_file(SYNC_HISTORY_FILE, dict) or {}
                    prev_list = st.session_state.get("last_sync_summary") or []
                    prev_map = {r.get("store_key") or r.get("Store"): r for r in prev_list}

                    def _safe_int(x, default=0):
                        try:
                            if x is None:
                                return default
                            return int(x)
                        except Exception:
                            try:
                                return int(float(x))
                            except Exception:
                                return default

                    def _maybe_int(x):
                        try:
                            if x is None:
                                return None
                            return int(x)
                        except Exception:
                            try:
                                return int(float(x))
                            except Exception:
                                return None

                    st.markdown("**Sync Summary (per store)**")
                    cards_html = ['<div class="metric-grid">']
                    for row in summary_rows:
                        sk = row["store_key"]
                        store_name = row.get("Store", "?")
                        prev = prev_map.get(sk) or {}

                        p_cur = _safe_int(row.get("Pending", 0), 0)
                        p_prev = _maybe_int(prev.get("Pending")) if prev else None
                        p_delta = None if p_prev is None else (p_cur - p_prev)

                        a_cur = _safe_int(row.get("Approved", 0), 0)
                        a_prev = _maybe_int(prev.get("Approved")) if prev else None
                        a_delta = None if a_prev is None else (a_cur - a_prev)

                        r_cur = _safe_int(row.get("Received", 0), 0)
                        r_prev = _maybe_int(prev.get("Received")) if prev else None
                        r_delta = None if r_prev is None else (r_cur - r_prev)

                        # Build recent history deltas for Pending (last N entries + current)
                        hist = history_map.get(sk, []) or []
                        pending_series = [_safe_int(h.get("Pending", 0), 0) for h in hist[-(SYNC_HISTORY_LIMIT-1):]] + [p_cur]
                        pending_deltas = [f"{pending_series[i] - pending_series[i-1]:+d}" for i in range(1, len(pending_series))] if len(pending_series) > 1 else []
                        pending_history_str = ", ".join(pending_deltas)

                        def _delta_color(d):
                            if d is None:
                                return "var(--dim)"
                            return "var(--red)" if d > 0 else ("var(--green)" if d < 0 else "var(--dim)")

                        p_color = _delta_color(p_delta)
                        a_color = _delta_color(a_delta)
                        r_color = _delta_color(r_delta)

                        cards_html.append(
                            f'<div class="metric-card">'
                            f'<div class="label">{store_name}</div>'
                            f'<div class="count">{row.get("Total Open", 0)}</div>'
                            f'<div class="sub-metrics">'
                            f'<div class="item">Pending<br><b>{p_cur}</b><span style="color:{p_color};">{(f"{p_delta:+d}" if p_delta is not None else "")}</span></div>'
                            f'<div class="item">Approved<br><b>{a_cur}</b><span style="color:{a_color};">{(f"{a_delta:+d}" if a_delta is not None else "")}</span></div>'
                            f'<div class="item">Received<br><b>{r_cur}</b><span style="color:{r_color};">{(f"{r_delta:+d}" if r_delta is not None else "")}</span></div>'
                            f'</div>'
                            f'<div class="history">Δ: {pending_history_str}</div>'
                            f'</div>'
                        )

                    cards_html.append('</div>')
                    st.markdown("".join(cards_html), unsafe_allow_html=True)

                    # Persist last summary and update persistent history
                    for row in summary_rows:
                        sk = row["store_key"]
                        history_map.setdefault(sk, [])
                        history_map[sk].append({
                            "timestamp": datetime.now(timezone.utc),
                            "Pending": row.get("Pending", 0),
                            "Approved": row.get("Approved", 0),
                            "Received": row.get("Received", 0),
                            "Total Open": row.get("Total Open", 0),
                        })
                        if len(history_map[sk]) > SYNC_HISTORY_LIMIT:
                            history_map[sk] = history_map[sk][-SYNC_HISTORY_LIMIT:]
                    _save_file(SYNC_HISTORY_FILE, history_map)

                    st.session_state["last_sync_summary"] = summary_rows

                    # Append compact ops log line summarising totals
                    try:
                        totals_text = ", ".join([f"{r['Store']}: O={r.get('Total Open',0)} P={r.get('Pending',0)} A={r.get('Approved',0)} R={r.get('Received',0)}" for r in summary_rows])
                        append_ops_log(f"Sync summary: {totals_text}")
                    except Exception:
                        pass
                except Exception as e:
                    logger.warning(f"Failed to build sync summary: {e}")

                append_ops_log("Incremental sync for all stores completed. Main cache cleared and consolidated view refreshed.")
                st.success("Incremental sync complete — consolidated view refreshed.")
            st.rerun()

    # Ensure raw data is loaded for all stores sequentially first, as fetch_and_cache_store_data uses st.progress
    for sk, scfg in STORE_CONFIG.items():
        if f"rma_df_{sk}" not in st.session_state or st.session_state[f"rma_df_{sk}"] is None:
            st.session_state[f"rma_df_{sk}"] = fetch_and_cache_store_data(sk)
            st.session_state[f"rma_df_enriched_{sk}"] = None
            append_ops_log(f"Loaded {scfg['display_name']} data for consolidated view")

    all_frames: List[pd.DataFrame] = []
    
    def enrich_store_data(store_key_config_tuple):
        """Fetches enriched data for a store; designed for use with ThreadPoolExecutor."""
        store_key, store_config = store_key_config_tuple
        enriched_df = get_enriched_store_df(store_key)
        if enriched_df is not None and not enriched_df.empty:
            df = enriched_df.copy()
            df["Store"] = store_config["display_name"]
            return df
        return None

    total_stores = len(STORE_CONFIG)
    with st.status(f"Analyzing data for {total_stores} stores...", expanded=True) as status:
        for i, store_key_config_tuple in enumerate(STORE_CONFIG.items()):
            store_key, store_config = store_key_config_tuple
            status.update(label=f"({i+1}/{total_stores}) Analyzing data for {store_config['display_name']}...")
            df = enrich_store_data(store_key_config_tuple)
            if df is not None:
                all_frames.append(df)
        status.update(label="All stores analyzed!", state="complete")

    all_frames = [df for df in all_frames if not df.empty]
    if not all_frames:
        st.info("No consolidated data loaded yet. Click **Load / Refresh All Stores**.")
        return

    df_all = pd.concat(all_frames, ignore_index=True)

    st.metric("Total Active RMAs", len(df_all))

    # RMA Request Date Chart
    rma_requests = df_all[df_all['requested_date'].notna()].copy()
    if not rma_requests.empty:
        rma_requests['request_date_only'] = rma_requests['requested_date'].dt.date
        
        # Group by date and store
        chart_data = rma_requests.groupby(['request_date_only', 'Store']).size().reset_index(name='count')
        chart_data['request_date_only'] = pd.to_datetime(chart_data['request_date_only'])

        # Create color scale
        store_display_names = [cfg["display_name"] for cfg in STORE_CONFIG.values()]
        store_colors = [cfg["accent"] for cfg in STORE_CONFIG.values()]
        color_scale = alt.Scale(domain=store_display_names, range=store_colors)

        # Add selection
        selection = alt.selection_point(fields=['request_date_only'], on='click', empty=True, name="date_selection")

        chart = alt.Chart(chart_data).mark_bar(
            stroke='white',
            strokeWidth=0.5
        ).encode(
            x=alt.X('request_date_only:T', axis=alt.Axis(title='Date', format='%d %b')),
            y=alt.Y('sum(count):Q', axis=alt.Axis(title='Number of RMAs'), stack='zero'),
            color=alt.Color('Store:N', scale=color_scale, legend=alt.Legend(title="Store")),
            tooltip=[
                alt.Tooltip('request_date_only:T', title='Date', format='%Y-%m-%d'),
                alt.Tooltip('Store:N', title='Store'),
                alt.Tooltip('sum(count):Q', title='RMAs')
            ]
        ).add_params(
            selection
        ).properties(
            height=250
        ).interactive()

        st.markdown("#### RMA Requests by Date (All Stores)")
        st.altair_chart(chart, use_container_width=True, on_select='rerun', key='rma_requests_chart')

        # Show dialog on selection
        if st.session_state.get('rma_requests_chart'):
            date_selection = st.session_state.rma_requests_chart.get('date_selection')
            if isinstance(date_selection, dict):
                selection_value = date_selection.get('request_date_only')
                if selection_value:
                    # The value is a timestamp in milliseconds. Convert it.
                    selected_date = pd.to_datetime(selection_value[0], unit='ms').date()
                    if 'Store' not in df_all.columns:
                        df_all['Store'] = df_all['store_key'].map(
                            lambda x: STORE_CONFIG.get(str(x), {}).get('display_name', str(x))
                        )
                    show_rmas_for_date_dialog(df_all, selected_date)

    # Re-introduce summary table with timestamps
    st.markdown('<div class="section-label">🏢 Store Sync Status</div>', unsafe_allow_html=True)
    status_order = ["Pending", "Approved", "Received"]
    summary = (
        df_all[df_all["status"].isin(status_order)]
        .groupby(["Store", "status"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=status_order, fill_value=0)
        .reset_index()
    )
    summary["Total Open"] = summary[status_order].sum(axis=1)

    timestamps = load_sync_timestamps()
    store_name_to_key = {v['display_name']: k for k, v in STORE_CONFIG.items()}
    
    def get_formatted_timestamp(store_name: str) -> str:
        store_key = store_name_to_key.get(store_name)
        if store_key:
            ts = timestamps.get(store_key)
            if ts:
                try:
                    return ts.astimezone(DISPLAY_TZ).strftime("%Y-%m-%d %H:%M") + f" {DISPLAY_TZ_NAME}"
                except Exception:
                    return ts.strftime("%Y-%m-%d %H:%M")
        return "Never"

    summary["Last Synced"] = summary["Store"].apply(get_formatted_timestamp)
    
    # Reorder columns to have Last Synced after Store
    cols = summary.columns.tolist()
    summary = summary[[cols[0], cols[-1]] + cols[1:-1]]

    st.dataframe(summary, width='stretch', hide_index=True)

    status_views = [
        ("Pending", lambda d: d["status"].str.lower() == "pending"),
        ("Approved", lambda d: d["status"].str.lower() == "approved"),
        ("Received", lambda d: d["status"].str.lower() == "received"),
        ("No Tracking", lambda d: (
            d["status"].str.lower().isin(["approved", "received"]) &
            ((d["tracking_number"] == "") | (d["tracking_number"] == "-"))
        )),
        ("Courier Cancelled", lambda d: d["tracking_status"].str.lower().str.contains("courier cancelled", na=False)),
        ("Submitted to Courier", lambda d: (
            (d["status"].str.lower() == "approved") &
            d["tracking_status"].str.lower().str.contains("submitted to courier", na=False)
        )),
        ("In Transit", lambda d: d["tracking_status"].str.lower().str.contains("routing delivery|out for delivery", na=False)),
        ("Delivered", lambda d: (
            (d["status"].str.lower() == "approved") &
            d["tracking_status"].str.lower().str.contains("delivered", na=False)
        )),
    ]

    st.markdown('<div class="section-label">Consolidated Status Blocks</div>', unsafe_allow_html=True)
    if "consolidated_table_scope" not in st.session_state:
        st.session_state["consolidated_table_scope"] = {"status": None, "store": None}

    for row_start in range(0, len(status_views), 4):
        row_statuses = status_views[row_start:row_start + 4]
        row_cols = st.columns(4)
        for idx, (status_name, status_mask) in enumerate(row_statuses):
            scope = df_all[status_mask(df_all)].copy()
            total_count = len(scope)
            by_store = (
                scope.groupby("Store").size().reindex(
                    [cfg["display_name"] for cfg in STORE_CONFIG.values()],
                    fill_value=0,
                )
            )
            with row_cols[idx]:
                st.metric(status_name, f"{total_count:,}")
                with st.expander(f"Per store breakdown — {status_name}", expanded=True):
                    breakdown_df = by_store.reset_index()
                    breakdown_df.columns = ["Store", "RMA Count"]

                    # Add 'All' row
                    all_row = pd.DataFrame([{"Store": "All", "RMA Count": total_count}])
                    breakdown_df = pd.concat([all_row, breakdown_df], ignore_index=True)
                    
                    clickable_df = breakdown_df[breakdown_df["RMA Count"] > 0].reset_index(drop=True)

                    if not clickable_df.empty:
                        selection = st.dataframe(
                            clickable_df,
                            width='stretch',
                            hide_index=True,
                            on_select="rerun",
                            selection_mode="single-row",
                            key=f"breakdown_table_{status_name}"
                        )

                        if isinstance(selection, dict):
                            sel_content = selection.get("selection", {})
                            sel_rows = sel_content.get("rows")

                            if sel_rows:
                                selected_row_index = sel_rows[0]
                                selected_store = clickable_df.iloc[selected_row_index]["Store"]

                                # Toggle filter
                                current_scope = st.session_state["consolidated_table_scope"]

                                new_scope_store = None
                                if selected_store != "All":
                                    new_scope_store = selected_store

                                if current_scope.get("status") == status_name and current_scope.get("store") == new_scope_store:
                                    st.session_state["consolidated_table_scope"] = {"status": None, "store": None}
                                else:
                                    st.session_state["consolidated_table_scope"] = {
                                        "status": status_name,
                                        "store": new_scope_store
                                    }
                    else:
                        # Display non-clickable version if no items with that status
                        st.dataframe(breakdown_df, width='stretch', hide_index=True)

    st.markdown('<div class="section-label">Consolidated Data Table</div>', unsafe_allow_html=True)
    
    st.text_input(
        "Search Consolidated Data",
        key="search_query_input",
        placeholder="Order # list, RMA ID, Customer, or Tracking...",
        label_visibility="collapsed"
    )

    disp = df_all.copy()

    q = st.session_state.get("search_query_input", "")
    if q.strip():
        disp = disp[build_consolidated_search_mask(disp, q)]

    active_scope = st.session_state.get("consolidated_table_scope", {"status": None, "store": None})
    scoped_status = active_scope.get("status")
    scoped_store = active_scope.get("store")
    if scoped_status:
        status_view_map = {name: mask for name, mask in status_views}
        mask_fn = status_view_map.get(scoped_status)
        if mask_fn is not None:
            mask = mask_fn(disp)
            if scoped_store:
                mask = mask & (disp["Store"] == scoped_store)
            disp = disp[mask].copy()

            top_col, _, _ = st.columns([4, 1, 1])
            with top_col:
                filter_text = f"Filtered view: **{scoped_status}**"
                if scoped_store:
                    filter_text += f" · **{scoped_store}**"
                else:
                    filter_text += " · **All Stores**"
                st.info(filter_text)
            if st.button("Clear consolidated filter", key="clear_consolidated_scope"):
                st.session_state["consolidated_table_scope"] = {"status": None, "store": None}
                st.rerun()

    disp.insert(0, "No", range(1, len(disp) + 1))
    disp = disp.rename(columns={
        "rma_id": "RMA ID", "order_name": "Order", "customer_name": "Customer Name",
        "client_id": "Client ID", "inbound_status": "Inbound Status", "inbound_update_date": "Inbound update Date", "status": "Current Status",
        "tracking_number": "Tracking Number", "tracking_status": "Tracking Status",
        "requested_date": "Requested date", "approved_date": "Approved date", "received_date": "Received date",
        "days_since_requested": "Days since requested", "days_since_credit": "Days since credit",
        "last_rma_update": "Last RMA Update", "resolution_type": "resolutionType",
        "resolution_actioned": "Resolution actioned",
    })
    for col in ("Requested date", "Approved date", "Received date"):
        if col in disp.columns:
            disp[col] = disp[col].apply(lambda x: format_date(x) if pd.notna(x) else "-")

    display_cols = [
        "No", "Store", "RMA ID", "Order", "Customer Name", "Client ID", "Inbound Status", "Inbound update Date",
        "Current Status", "Tracking Number", "Tracking Status", "Requested date", "Approved date", "Received date",
        "Days since requested", "Days since credit", "Last RMA Update", "resolutionType", "Resolution actioned", "failures",
    ]
    for c in display_cols:
        if c not in disp.columns:
            disp[c] = "-"

    def normalize_rma_id_value(value: Any) -> str:
        if value is None:
            return "-"
        text = str(value)
        if "rmaid=" in text:
            return text.split("rmaid=")[-1]
        return text if text != "" else "-"

    disp["RMA ID"] = disp["RMA ID"].apply(normalize_rma_id_value)
    disp["Tracking Number"] = disp["Tracking Number"].apply(lambda x: str(x) if x not in (None, "") else "-")

    selection = st.dataframe(
        disp[display_cols],
        width='stretch',
        hide_index=True,
        height=600,
        on_select="rerun",
        selection_mode="single-row",
        key="consolidated_table"
    )

    # Action panel for selected row
    sel_dict = selection.get("selection", {})
    sel_rows = sel_dict.get("rows", [])

    if sel_rows:
        selected_row_index = sel_rows[0]
        selected_rma_row = disp.iloc[selected_row_index]
        rma_id = str(selected_rma_row["RMA ID"])
        store_name = selected_rma_row["Store"]

        store_name_to_key = {v['display_name']: k for k, v in STORE_CONFIG.items()}
        store_key = store_name_to_key.get(store_name)

        if store_key:
            st.markdown("---")
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**Selected:** RMA `{rma_id}` from **{store_name}**")
            with col2:
                if st.button(f"🔄 Refresh this RMA", key=f"refresh_rma_{rma_id}", use_container_width=True):
                    with st.spinner(f"Refreshing RMA {rma_id}..."):
                        success = update_single_rma(rma_id, store_key)
                    if success:
                        st.success(f"RMA {rma_id} has been updated.")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error(f"Could not update RMA {rma_id}.")
            st.markdown("---")

    st.download_button(
        "Download consolidated CSV",
        dataframe_to_csv_bytes(disp[display_cols]),
        f"bounty_consolidated_rmas_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        "text/csv",
        key="dl_consolidated",
    )

# ─────────────────────────────────────────────
# ⑲ SESSION STATE INIT
# ─────────────────────────────────────────────
def init_state():
    defaults = {
        "active_store":     "diesel",
        "active_workspace": "consolidated",
        "active_filters":   set(),
        "ops_log":          [],
        "last_sync_time":   None,
        "table_autosize":   False,
        "status_multi":     [],
        "res_multi":        [],
        "actioned_multi":   [],
        "tracking_multi":   [],
        "search_query_input": "",
        "user_settings":    _load_file(USER_SETTINGS_FILE, UserSettings),
        "sync_history":     _load_file(SYNC_HISTORY_FILE, dict),
        "performance_metrics": _load_file(PERFORMANCE_FILE, PerformanceMetrics),
        "disconnected":     False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    # Per-store RMA df cache
    for sk in STORE_CONFIG:
        if f"rma_df_{sk}" not in st.session_state:
            st.session_state[f"rma_df_{sk}"] = None
        if f"rma_df_enriched_{sk}" not in st.session_state:
            st.session_state[f"rma_df_enriched_{sk}"] = None

# ─────────────────────────────────────────────
# ⑳ MAIN
# ─────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Bounty Brands — Ops Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_state()

    if st.session_state.get("disconnected"):
        st.markdown(
            '<div style="position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,0.95);'
            'z-index:9998;display:flex;align-items:center;justify-content:center;text-align:center;">'
            '<div><h2 style="color:#ef4444">Session Disconnected</h2>'
            '<p style="color:#94a3b8">All processing stopped. Close the browser tab.</p></div></div>',
            unsafe_allow_html=True,
        )
        st.stop()

    store_key = st.session_state["active_store"]
    cfg = STORE_CONFIG.get(store_key, STORE_CONFIG["diesel"]) # Default to diesel if key is bad
    us = st.session_state.get("user_settings")
    if isinstance(us, dict):
        dark_mode_setting = us.get("dark_mode", True)
    else:
        dark_mode_setting = getattr(us, "dark_mode", True)
    inject_css(cfg["accent"], cfg["accent_dark"], dark_mode_setting)

    # ── SIDEBAR ──────────────────────────────────
    with st.sidebar:
        st.markdown("### 🏢 Bounty Brands")

        is_consolidated = st.session_state.get("active_workspace", "consolidated") == "consolidated"
        if st.button("Consolidated View", key="nav_consolidated", width='stretch', type="primary" if is_consolidated else "secondary"):
            if st.session_state.get("active_workspace") != "consolidated":
                st.session_state["active_workspace"] = "consolidated"
                st.session_state["active_filters"] = set()
                st.rerun()

        st.markdown("---")

        for sk, scfg in STORE_CONFIG.items():
            is_active = sk == store_key and st.session_state.get("active_workspace") == "store"
            btn_label = f'{scfg["display_name"]}'
            btn_type  = "primary" if is_active else "secondary"
            if st.button(btn_label, key=f"nav_{sk}", width='stretch', type=btn_type):
                if sk != st.session_state.get("active_store") or st.session_state.get("active_workspace") != "store":
                    st.session_state["active_store"] = sk
                    st.session_state["active_workspace"] = "store"
                    st.session_state["active_filters"] = set()
                    st.rerun()
        
        st.markdown("---")

        # Appearance
        st.markdown("**Appearance**")
        us = st.session_state.get("user_settings")
        if isinstance(us, dict):
            old_dark = us.get("dark_mode", True)
        else:
            old_dark = getattr(us, "dark_mode", True)
        theme_choice = st.radio("Theme", ("Dark", "Light"), index=0 if old_dark else 1, key="ui_theme_choice")
        new_dark = True if theme_choice == "Dark" else False
        if new_dark != old_dark:
            if us is None:
                us = {"dark_mode": new_dark}
            elif isinstance(us, dict):
                us["dark_mode"] = new_dark
            else:
                setattr(us, "dark_mode", new_dark)
            st.session_state["user_settings"] = us
            _save_file(USER_SETTINGS_FILE, us)
            append_ops_log(f"Theme changed to {'Dark' if new_dark else 'Light'}")
            st.rerun()

        # Sync controls
        st.markdown("**Cache & Sync**")
        active_workspace = st.session_state.get("active_workspace", "store")

        if active_workspace == 'store':
            if st.button("Full Refresh", width='stretch', help="Clear cache and re-fetch all data for this store."):
                append_ops_log(f"Starting full refresh for {cfg['display_name']}...")
                st.cache_data.clear()
                st.session_state[f"rma_df_{store_key}"] = None
                st.session_state[f"rma_df_enriched_{store_key}"] = None
                append_ops_log(f"Cache cleared for {cfg['display_name']}.")
                st.rerun()
            
            if st.button("Sync Updates", width='stretch', help="Fetch only data updated since the last sync for this store."):
                append_ops_log(f"Starting incremental sync for {cfg['display_name']}...")
                with st.spinner(f"Fetching updates for {cfg['display_name']}..."):
                    perform_incremental_sync(store_key)
                st.rerun()

            if st.button("Refresh Courier Status", width='stretch'):
                df_current = st.session_state.get(f"rma_df_{store_key}")
                if df_current is not None and not df_current.empty:
                    enriched = enrich_rma_dataframe(df_current, store_key)
                    updated  = force_courier_refresh(enriched)
                    st.session_state[f"rma_df_{store_key}"] = updated
                    st.session_state[f"rma_df_enriched_{store_key}"] = updated
                    append_ops_log(f"Courier status refreshed for {cfg['display_name']}.")
                    st.rerun()
                else:
                    st.warning("No data loaded. Do a full refresh first.")

        st.markdown("---")
        st.markdown("##### Sync Integrity Check")

        if active_workspace == "store":
            store_name = STORE_CONFIG[store_key]['display_name']

            sync_check_status = st.selectbox(
                "Status to Check",
                ["Pending", "Approved", "Received"],
                key="sync_check_status",
                help="Select a status to check for discrepancies between the dashboard and ReturnGO."
            )

            if st.button(f"Check '{sync_check_status}' for {store_name}", key="run_sync_check"):
                df_key = f"rma_df_{store_key}"
                is_data_loaded = df_key in st.session_state and st.session_state.get(df_key) is not None

                with st.spinner(f"Checking {sync_check_status} count for {store_name}..."):
                    api_rmas = fetch_returngo_rmas(store_key, status=sync_check_status)
                    api_count = len(api_rmas)
                    local_count = 0
                    if is_data_loaded:
                        store_df = get_enriched_store_df(store_key)
                        if not store_df.empty:
                            local_count = len(store_df[store_df["status"].str.lower() == sync_check_status.lower()])
                
                st.info(f"Count for '{sync_check_status}':\n- ReturnGO API: **{api_count}**\n- Dashboard: **{local_count}**")

                if api_count != local_count:
                    st.warning("Discrepancy detected. Resolving...")
                    if not is_data_loaded:
                        append_ops_log(f"Discrepancy check on {store_name}: No local data found. Performing full sync.")
                        with st.spinner(f"Performing FULL sync for {store_name}..."):
                            fetch_and_cache_store_data.clear()
                            st.session_state[df_key] = fetch_and_cache_store_data(store_key)
                            st.session_state[f"rma_df_enriched_{store_key}"] = None
                    else:
                        append_ops_log(f"Discrepancy check on {store_name}: Mismatch found. Performing incremental sync.")
                        with st.spinner(f"Performing incremental sync for {store_name}..."):
                            perform_incremental_sync(store_key)
                    
                    append_ops_log("Sync complete. Rerunning.")
                    st.success("Sync complete. Data should now be consistent.")
                    time.sleep(2)
                    st.rerun()
                else:
                    st.success("Counts match. Data is in sync.")
        else:
            st.info("Select an individual store to run this check.")

        st.markdown("---")
        st.markdown("**📋 System & Performance**")
        if st.button("Show Logs & Metrics", key="show_log_dialog", width='stretch'):
            show_data_table_log()
        
        st.markdown("---")
        if st.button("Shutdown", type="primary", width='stretch'):
            st.session_state.disconnected = True
            st.rerun()

    # ... (rest of main function)
    active_workspace = st.session_state.get("active_workspace", "store")

    # ── MASTHEAD ─────────────────────────────────
    now_str = datetime.now(timezone.utc).astimezone(DISPLAY_TZ).strftime("%d %b %Y  %H:%M")
    masthead_title = "Consolidated View — All Five Brands" if active_workspace == "consolidated" else f'{cfg["display_name"]}'
    st.markdown(
        f'<div class="masthead">'
        f'<div><div class="masthead-brand">{masthead_title}</div>'
        f'<div class="masthead-sub">Bounty Brands · ReturnGO Ops Dashboard · {now_str} {DISPLAY_TZ_NAME}</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    connection_text = (
        "🟢 Connected · Consolidated scope across all stores"
        if active_workspace == "consolidated"
        else f'🟢 Connected · {cfg["shopify_url"]} · Parcelninja Store: {cfg["pn_store_id"][:8]}…'
    )
    st.markdown(f'<div class="connection-status">{connection_text}</div>', unsafe_allow_html=True)

    if active_workspace == "consolidated":
        render_consolidated_tab()
        return

    # ── LOAD DATA ────────────────────────────────
    df_key = f"rma_df_{store_key}"
    if st.session_state.get(df_key) is None:
        st.session_state[df_key] = fetch_and_cache_store_data(store_key)
        st.session_state[f"rma_df_enriched_{store_key}"] = None
        st.session_state["last_sync_time"] = datetime.now(timezone.utc)
        append_ops_log(f"Data loaded for {cfg['display_name']}: {len(st.session_state[df_key])} records")

    df_raw = st.session_state[df_key]
    with st.spinner(f"Analyzing data for {cfg['display_name']}... This may take a moment."):
        df_enriched = get_enriched_store_df(store_key)
        counts = compute_counts(df_enriched)

    # ── MAIN TABS ─────────────────────────────────
    tab_rma, tab_inbound = st.tabs(["RMA Command Centre", "Inbound Control Centre"])

    with tab_rma:
        st.markdown('<div class="section-label">📅 Requested Timeline</div>', unsafe_allow_html=True)
        if not df_enriched.empty and "requested_date" in df_enriched.columns:
            tl_df = df_enriched[df_enriched["status"].isin(ACTIVE_RG_STATUSES)].copy()
            tl_df["_dt"] = pd.to_datetime(tl_df["requested_date"], errors="coerce")
            tl_df = tl_df.dropna(subset=["_dt"])
            if not tl_df.empty:
                chart_df = tl_df.groupby(tl_df["_dt"].dt.date).size().reset_index(name="RMAs")
                chart_df.columns = ["Date", "RMAs"]
                
                chart = alt.Chart(chart_df).mark_bar(color=cfg["accent"]).encode(
                    x=alt.X('Date:T', title='Date'),
                    y=alt.Y('RMAs:Q', title='Number of RMAs'),
                    tooltip=['Date:T', 'RMAs:Q']
                ).properties(
                    height=220
                ).interactive()
                st.altair_chart(chart, use_container_width=True)
        else:
            st.info("No timeline data available.")

        st.markdown('<div class="section-label">RMA Status Overview</div>', unsafe_allow_html=True)

        status_filters = [
            ("Total Open", "Total Open", "All"),
            ("Pending", "Pending", "Pending Requests"),
            ("In Transit", "In Transit", "In Transit"),
            ("Received", "Received", "Received"),
            ("Issues", "Issues", "Issues"),
            ("Flagged", "Flagged", "Flagged"),
            ("Approved→Submitted", "Submitted", "Approved > Submitted"),
            ("Approved→Delivered", "Delivered", "Approved > Delivered"),
            ("Courier Cancelled", "Courier Cancelled", "Courier Cancelled"),
            ("No Tracking", "No Tracking", "No Tracking"),
            ("Resolution Done", "Resolution Actioned", "Resolution Actioned"),
            ("No Resolution", "No Resolution Actioned", "No Resolution Actioned"),
        ]

        for i in range(0, len(status_filters), 4):
            cols = st.columns(4)
            for j in range(4):
                if i + j < len(status_filters):
                    label, count_key, filter_name = status_filters[i+j]
                    with cols[j]:
                        is_selected = filter_name in st.session_state.get("active_filters", set())
                        st.metric(label, counts.get(count_key, 0))
                        with st.expander(f"Filter by {label}", expanded=is_selected):
                            if st.button(f"Toggle '{label}' Filter", key=f"filter_btn_{filter_name}", use_container_width=True, type="primary" if is_selected else "secondary"):
                                toggle_filter(filter_name)
                                st.rerun()

        st.markdown("---")
        
        # Search and filter UI
        filter_cols = st.columns([4, 2, 2])
        
        with filter_cols[0]:
             st.text_input("Search Table", key="search_query_input", placeholder="RMA, Order, Customer, Tracking...", label_visibility="collapsed")
        
        with filter_cols[2]:
            if st.button("Clear All Filters", use_container_width=True):
                clear_all_filters()
                st.rerun()

        if st.session_state.get("active_filters"):
            active_filters_str = ", ".join(f"`{f}`" for f in st.session_state.active_filters)
            st.info(f"**Active Filters:** {active_filters_str}")
        
        df_filtered = apply_filters(df_enriched)
        df_filtered = apply_additional_filters(df_filtered)
        
        # Data table rendering...
        if not df_filtered.empty:
            display_df = df_filtered.copy()
            display_df.insert(0, "No", range(1, len(display_df) + 1))
            display_df = display_df.rename(columns={
                "rma_id": "RMA ID",
                "order_name": "Order",
                "customer_name": "Customer Name",
                "client_id": "Client ID",
                "inbound_status": "Inbound Status",
                "inbound_update_date": "Inbound update Date",
                "status": "Current Status",
                "tracking_number": "Tracking Number",
                "tracking_status": "Tracking Status",
                "requested_date": "Requested date",
                "approved_date": "Approved date",
                "received_date": "Received date",
                "days_since_requested": "Days since requested",
                "days_since_credit": "Days since credit",
                "last_rma_update": "Last RMA Update",
                "resolution_type": "resolutionType",
                "is_tracking_updated": "Is Tracking Updated",
                "resolution_actioned": "Resolution actioned",
            })

            for col in ("Requested date", "Approved date", "Received date"):
                if col in display_df.columns:
                    display_df[col] = display_df[col].apply(lambda x: format_date(x) if pd.notna(x) else "-")

            display_cols = [
                "No", "RMA ID", "Order", "Customer Name", "Client ID", "Inbound Status", "Inbound update Date",
                "Current Status", "Tracking Number", "Tracking Status", "Requested date", "Approved date", "Received date",
                "Days since requested", "Days since credit", "Last RMA Update", "resolutionType", "Resolution actioned",
                "Is Tracking Updated", "failures",
            ]

            for c in display_cols:
                if c not in display_df.columns:
                    display_df[c] = "-"

            render_data_table(display_df, display_cols, store_key)
        else:
            st.warning("No RMAs match the current filters.")

    with tab_inbound:
        render_inbound_tab(store_key)

    last = st.session_state.get("last_sync_time")
    if last:
        try:
            last_local = last.astimezone(DISPLAY_TZ)
            last_str = last_local.strftime("%Y-%m-%d %H:%M:%S") + f" {DISPLAY_TZ_NAME}"
        except Exception:
            last_str = last.strftime("%Y-%m-%d %H:%M:%S UTC")
    else:
        last_str = "Never"
    st.markdown(
        f'<div class="sync-bar">'
        f'<span>🏢 Bounty Brands · ReturnGO + Parcelninja · {cfg["shopify_url"]}</span>'
        f'<span>Last sync: {last_str}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

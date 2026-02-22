"""
Parcelninja Inbound Control Centre
===================================
Multi-store inbound stock monitoring dashboard.
Hubs: Levi's SA | Bounty Brands (Diesel · Hurley · Jeep · Reebok · Superdry)

Architecture:
  - Fetch /inbounds summary list
  - ALWAYS drill to /inbounds/{id}/events for true current status (Rule 1)
  - Concurrent per-store fetching via ThreadPoolExecutor
  - Status derived from the most-recent event in the events array

Rules enforced:
  Rule 1: Always use /events sub-endpoint for current status
  Rule 2: startDate/endDate always in YYYYMMDD format
  Rule 3: Bounty Brands unified list sorted by most recent activity
"""

import streamlit as st
import requests
import json
import pandas as pd
import concurrent.futures
import logging
import time
from datetime import datetime, timedelta, timezone
from requests.auth import HTTPBasicAuth
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from typing import Optional, Dict, List, Any, Tuple

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# STORE CONFIGURATION
# ─────────────────────────────────────────────
BASE_URL = "https://storeapi.parcelninja.com/api/v1"

# Inbound status code definitions (from Parcelninja API docs)
INBOUND_STATUS_CODES = {
    200: {"label": "Awaiting Arrival",                "color": "#f59e0b",  "emoji": "🚚", "complete": False},
    201: {"label": "Arrived at Warehouse",            "color": "#3b82f6",  "emoji": "📦", "complete": False},
    202: {"label": "Being Processed",                 "color": "#8b5cf6",  "emoji": "⚙️", "complete": False},
    203: {"label": "Processing Complete",             "color": "#10b981",  "emoji": "✅", "complete": True},
    204: {"label": "Complete — Variance Detected",    "color": "#ef4444",  "emoji": "⚠️", "complete": True},
}

STORE_CONFIG = {
    "levis": {
        "display_name": "Levi's SA",
        "hub": "levis",
        "username": "4lQbm0CgLBZQkzIiPnwWnjCQqgEdXsP6mVQ6q7nX24Y=",
        "password": "70JK3u4z/IxrGdpdSUE4csPfzlg/wgGTcuAgUgbd+j4=",
        "store_id":  "ea344f50-5af3-4de1-814c-0c45171a2353",
        "accent":    "#c8102e",   # Levi's red
        "shopify_url": "levis-sa.myshopify.com",
    },
    "diesel": {
        "display_name": "Diesel",
        "hub": "bounty",
        "username": "ENgsxyMbeqVGvGzTCpVdkZmsjz/VCDeF+NWHlRk3Hk0=",
        "password": "EuoTNvCvp5imhOR2TZDe/fnKDxfoPK+EORSqfGvafZk=",
        "store_id":  "7b0fb2ac-51bd-47ea-847e-cfb1584b4aa2",
        "accent":    "#e8c800",   # Diesel yellow
        "shopify_url": "diesel-dev-south-africa.myshopify.com",
    },
    "hurley": {
        "display_name": "Hurley",
        "hub": "bounty",
        "username": "CtAAy94MhKTJClgAwEfQL9LfkM14CegkeUbpBfhwt68=",
        "password": "AmlbcKtg1WQsLuivLpjyOTVizNrijZiXY6vVJoT5a1U=",
        "store_id":  "a504304c-ad27-4b9b-8625-92a314498e64",
        "accent":    "#0057a8",   # Hurley blue
        "shopify_url": "hurley-dev-south-africa.myshopify.com",
    },
    "jeep": {
        "display_name": "Jeep Apparel",
        "hub": "bounty",
        "username": "+w3K5hLq56MQ4ijqFH78lV0xQCTTzP9mNAqToCUL9Cw=",
        "password": "l2+ozGqsA6PX7MSHrl4OMwZRTieKzUpJVWv/WYye8iA=",
        "store_id":  "80f123d6-f9de-45b9-938c-61c0a358f205",
        "accent":    "#4a7c59",   # Jeep green
        "shopify_url": "jeep-apparel-dev-south-africa.myshopify.com",
    },
    "reebok": {
        "display_name": "Reebok",
        "hub": "bounty",
        "username": "9oZ10dMWlyQpEmS0Kw6xhIcKYXw8lB2az3Q0Zb+KBAw=",
        "password": "Cq/Zn86P7FT3EN0C5qzOewAQssyvrDSbkzmQBSAOrMY=",
        "store_id":  "963f57af-6f46-4d6d-b07c-dc4aa684cdfa",
        "accent":    "#cc0000",   # Reebok red
        "shopify_url": "reebok-dev-south-africa.myshopify.com",
    },
    "superdry": {
        "display_name": "Superdry",
        "hub": "bounty",
        "username": "zcUrzwFh2QwtH1yEJixFXtUA4XGQyx2wbNVLpYTzZ8M=",
        "password": "92Av8tHsbq2XLEZZeRwYNsPFSkca+dD1cwRQs79rooM=",
        "store_id":  "b112948b-0390-4833-8f41-47f997c5382c",
        "accent":    "#ff6600",   # Superdry orange
        "shopify_url": "superdry-dev-south-africa.myshopify.com",
    },
}

BOUNTY_STORE_KEYS = ["diesel", "hurley", "jeep", "reebok", "superdry"]

# ─────────────────────────────────────────────
# HTTP SESSION FACTORY
# ─────────────────────────────────────────────
def make_session() -> requests.Session:
    """Create a session with retry logic and timeouts."""
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

# ─────────────────────────────────────────────
# PARCELNINJA API LAYER
# ─────────────────────────────────────────────
def _headers(store_id: str) -> dict:
    return {"Accept": "application/json", "X-Store-Id": store_id}


def _auth(store_key: str) -> HTTPBasicAuth:
    cfg = STORE_CONFIG[store_key]
    return HTTPBasicAuth(cfg["username"], cfg["password"])


def fetch_inbounds_list(
    store_key: str,
    start_date: str,
    end_date: str,
    page_size: int = 100,
    session: Optional[requests.Session] = None,
) -> Tuple[List[dict], Optional[str]]:
    """
    Step A: List inbounds in the date window.
    Returns (inbounds_list, error_message).
    Date format: YYYYMMDD (Rule 2).
    """
    cfg = STORE_CONFIG[store_key]
    sess = session or make_session()
    url = f"{BASE_URL}/inbounds"
    params = {
        "pageSize": page_size,
        "page": 1,
        "startDate": start_date,
        "endDate": end_date,
        "col": 4,          # Sort by Date Created
        "colOrder": "desc",
    }
    try:
        res = sess.get(
            url,
            auth=_auth(store_key),
            headers=_headers(cfg["store_id"]),
            params=params,
            timeout=20,
        )
        if res.status_code == 429:
            return [], "Rate limit hit (429). Please wait and retry."
        if res.status_code != 200:
            return [], f"HTTP {res.status_code}: {res.text[:200]}"
        data = res.json()
        return data.get("inbounds", []), None
    except Exception as e:
        return [], str(e)


def fetch_inbound_events(
    store_key: str,
    inbound_id: Any,
    session: Optional[requests.Session] = None,
) -> Tuple[Optional[dict], Optional[str]]:
    """
    Rule 1: ALWAYS use /events endpoint for true current status.
    Returns (event_detail_dict, error_message).
    """
    cfg = STORE_CONFIG[store_key]
    sess = session or make_session()
    url = f"{BASE_URL}/inbounds/{inbound_id}/events"
    try:
        res = sess.get(
            url,
            auth=_auth(store_key),
            headers=_headers(cfg["store_id"]),
            timeout=20,
        )
        if res.status_code != 200:
            return None, f"HTTP {res.status_code}"
        return res.json(), None
    except Exception as e:
        return None, str(e)


def _parse_pn_ts(ts: Optional[str]) -> Optional[datetime]:
    """Parse Parcelninja UTC timestamp: YYYYMMDDHHmmSS."""
    if not ts:
        return None
    try:
        if len(ts) >= 8:
            # Try full format first
            if len(ts) == 14:
                return datetime.strptime(ts, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            if len(ts) == 8:
                return datetime.strptime(ts, "%Y%m%d").replace(tzinfo=timezone.utc)
            # ISO fallback (some fields may return ISO)
            return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        pass
    return None


def _latest_event_from_list(events: List[dict]) -> Tuple[int, str, Optional[datetime]]:
    """
    Extract the most recent event code, description, and timestamp.
    Events are returned newest-first (index 0 = latest) per API docs.
    """
    if not events:
        return 0, "Unknown", None
    latest = events[0]
    code = latest.get("code", 0)
    desc = latest.get("description", "Unknown")
    ts   = _parse_pn_ts(latest.get("timeStamp"))
    return code, desc, ts


def _count_expected_units(items: List[dict]) -> int:
    """Sum expected qty across all items in the inbound."""
    total = 0
    for item in items:
        qty = item.get("qty") or 0
        try:
            total += int(qty)
        except (ValueError, TypeError):
            pass
    return total


def _has_variance(items: List[dict]) -> bool:
    """Returns True if any item has a received/expected mismatch."""
    for item in items:
        expected = item.get("qty", 0) or 0
        received = item.get("receivedQty", 0) or 0
        if received != 0 and received != expected:
            return True
    return False


def _fmt_date(dt: Optional[datetime], fmt: str = "%d %b %Y") -> str:
    return dt.strftime(fmt) if dt else "—"


def _fmt_ts(ts_str: Optional[str]) -> str:
    dt = _parse_pn_ts(ts_str)
    if not dt:
        return "—"
    return dt.strftime("%d %b %Y %H:%M")


def _estimated_arrival(detail: dict) -> str:
    """Extract estimated arrival date from delivery or pickup info."""
    d = detail.get("deliveryInfo", {}) or {}
    ead = d.get("estimatedArrivalDate")
    if ead:
        if isinstance(ead, (int, float)):
            ead = str(int(ead))
        dt = _parse_pn_ts(str(ead))
        if dt:
            return _fmt_date(dt)
    return "—"


# ─────────────────────────────────────────────
# STORE FETCHER: full enriched record list
# ─────────────────────────────────────────────
def fetch_store_inbounds(
    store_key: str,
    start_date: str,
    end_date: str,
) -> Tuple[List[dict], Optional[str]]:
    """
    Fetch all inbounds for a store and enrich each with events data.
    Returns (records, error).
    Each record is a flat dict ready for DataFrame construction.
    """
    session = make_session()
    summaries, err = fetch_inbounds_list(store_key, start_date, end_date, session=session)
    if err:
        return [], err
    if not summaries:
        return [], None

    records = []

    def enrich(summary: dict) -> Optional[dict]:
        ib_id = summary.get("id")
        detail, event_err = fetch_inbound_events(store_key, ib_id, session=session)
        if not detail:
            # Fall back to summary only — status unknown
            detail = summary

        events = detail.get("events", [])
        status_code, status_desc, last_event_ts = _latest_event_from_list(events)

        items = detail.get("items", [])
        expected_units = _count_expected_units(items)

        d_info = detail.get("deliveryInfo", {}) or {}
        p_info = detail.get("pickupInfo", {}) or {}

        cfg = STORE_CONFIG[store_key]
        status_meta = INBOUND_STATUS_CODES.get(status_code, {
            "label": status_desc, "color": "#6b7280", "emoji": "❓", "complete": False
        })

        rec = {
            "store_key":        store_key,
            "brand":            cfg["display_name"],
            "pn_id":            detail.get("id", ib_id),
            "client_ref":       detail.get("clientId", "—"),
            "channel_id":       detail.get("channelId", "—") or "—",
            "supplier_ref":     detail.get("supplierReference", "—") or "—",
            "inbound_type":     (detail.get("type", {}) or {}).get("description", "—"),
            "status_code":      status_code,
            "status_label":     status_meta["label"],
            "status_color":     status_meta["color"],
            "status_emoji":     status_meta["emoji"],
            "is_complete":      status_meta["complete"],
            "is_variance":      status_code == 204,
            "is_in_progress":   status_code not in (203, 204) and status_code != 0,
            "expected_units":   expected_units,
            "item_count":       len(items),
            "est_arrival":      _estimated_arrival(detail),
            "waybill":          d_info.get("trackingNo", "—") or "—",
            "courier":          d_info.get("courierName", "—") or "—",
            "last_event_ts":    last_event_ts,
            "last_event_str":   _fmt_date(last_event_ts, "%d %b %Y %H:%M") if last_event_ts else "—",
            "create_date":      _fmt_ts(str(detail.get("createDate", "")) or ""),
            "raw_items":        items,
            "raw_events":       events,
            "event_err":        event_err,
        }
        return rec

    # Concurrent enrichment — bounded to avoid rate limit (4000 req/hr)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futures = {ex.submit(enrich, s): s for s in summaries}
        for f in concurrent.futures.as_completed(futures):
            try:
                rec = f.result()
                if rec:
                    records.append(rec)
            except Exception as e:
                logger.warning(f"Enrichment error for {store_key}: {e}")

    # Sort by last_event_ts descending (Rule 3 / general UX)
    records.sort(key=lambda r: r["last_event_ts"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    return records, None


def fetch_multi_store(
    store_keys: List[str],
    start_date: str,
    end_date: str,
) -> Dict[str, Tuple[List[dict], Optional[str]]]:
    """Parallel fetch across multiple stores. Returns {store_key: (records, err)}."""
    results = {}

    def _fetch(k):
        return k, fetch_store_inbounds(k, start_date, end_date)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(store_keys)) as ex:
        for k, (recs, err) in ex.map(_fetch, store_keys):
            results[k] = (recs, err)

    return results


# ─────────────────────────────────────────────
# STREAMLIT PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Parcelninja Inbound Control Centre",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# CSS — Industrial / Operational Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');

:root {
    --bg-primary:    #0d0f14;
    --bg-secondary:  #141720;
    --bg-card:       #1a1e2a;
    --bg-card-hover: #1f2435;
    --border:        #252a3a;
    --border-bright: #2f3550;
    --text-primary:  #e2e8f0;
    --text-secondary:#94a3b8;
    --text-muted:    #64748b;
    --accent:        #3b82f6;
    --green:         #10b981;
    --amber:         #f59e0b;
    --red:           #ef4444;
    --purple:        #8b5cf6;
    --font-main:     'IBM Plex Sans', sans-serif;
    --font-mono:     'IBM Plex Mono', monospace;
}

html, body, [class*="css"] {
    font-family: var(--font-main) !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none !important; }
.block-container { padding: 1.5rem 2rem 3rem !important; max-width: 100% !important; }

/* MASTHEAD */
.masthead {
    background: linear-gradient(135deg, #0d0f14 0%, #141c2e 50%, #0d1520 100%);
    border-bottom: 1px solid var(--border-bright);
    padding: 1.2rem 2rem;
    margin: -1.5rem -2rem 2rem -2rem;
    display: flex;
    align-items: center;
    gap: 1.2rem;
}
.masthead-icon { font-size: 2rem; }
.masthead-title {
    font-family: var(--font-mono);
    font-size: 1.1rem;
    font-weight: 600;
    color: var(--text-primary);
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.masthead-subtitle {
    font-size: 0.75rem;
    color: var(--text-muted);
    font-family: var(--font-mono);
    letter-spacing: 0.08em;
}

/* HUB TABS */
.hub-nav {
    display: flex;
    gap: 0.5rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0;
}
.hub-tab {
    padding: 0.6rem 1.4rem;
    border-radius: 6px 6px 0 0;
    font-size: 0.85rem;
    font-weight: 600;
    font-family: var(--font-mono);
    letter-spacing: 0.04em;
    cursor: pointer;
    border: 1px solid transparent;
    border-bottom: none;
    text-transform: uppercase;
    transition: all 0.15s;
}
.hub-tab-active {
    background: var(--bg-card);
    border-color: var(--border-bright);
    color: var(--text-primary);
    border-bottom: 1px solid var(--bg-card);
    margin-bottom: -1px;
}
.hub-tab-inactive {
    background: transparent;
    color: var(--text-muted);
}

/* KPI TILES */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 0.75rem;
    margin-bottom: 1.5rem;
}
.kpi-tile {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    position: relative;
    overflow: hidden;
}
.kpi-tile::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
}
.kpi-tile.kpi-blue::before   { background: var(--accent); }
.kpi-tile.kpi-green::before  { background: var(--green); }
.kpi-tile.kpi-amber::before  { background: var(--amber); }
.kpi-tile.kpi-red::before    { background: var(--red); }
.kpi-tile.kpi-purple::before { background: var(--purple); }

.kpi-label {
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-muted);
    font-family: var(--font-mono);
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-family: var(--font-mono);
    font-size: 1.9rem;
    font-weight: 600;
    line-height: 1;
}
.kpi-sub {
    font-size: 0.7rem;
    color: var(--text-muted);
    margin-top: 0.25rem;
    font-family: var(--font-mono);
}
.kpi-blue   .kpi-value { color: #60a5fa; }
.kpi-green  .kpi-value { color: #34d399; }
.kpi-amber  .kpi-value { color: #fbbf24; }
.kpi-red    .kpi-value { color: #f87171; }
.kpi-purple .kpi-value { color: #a78bfa; }

/* ALERT BANNER */
.alert-variance {
    background: rgba(239,68,68,0.08);
    border: 1px solid rgba(239,68,68,0.35);
    border-radius: 8px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 1rem;
    font-size: 0.85rem;
    color: #fca5a5;
}
.alert-variance strong {
    color: #f87171;
    font-family: var(--font-mono);
}

/* SECTION HEADER */
.section-header {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: var(--text-muted);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
}

/* STORE PILL */
.store-pill {
    display: inline-block;
    padding: 0.15rem 0.6rem;
    border-radius: 4px;
    font-family: var(--font-mono);
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.05em;
}

/* STATUS BADGE */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    font-family: var(--font-mono);
    font-size: 0.7rem;
    font-weight: 600;
}

/* INBOUND ROW CARD */
.ib-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
    transition: border-color 0.15s;
}
.ib-card:hover { border-color: var(--border-bright); }
.ib-card.variance { border-left: 3px solid var(--red); }
.ib-card.in-progress { border-left: 3px solid var(--amber); }
.ib-card.complete { border-left: 3px solid var(--green); }

.ib-row-top {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
}
.ib-ref {
    font-family: var(--font-mono);
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-primary);
}
.ib-meta {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-top: 0.4rem;
    font-family: var(--font-mono);
}
.ib-meta span { margin-right: 1.2rem; }

/* ITEMS TABLE */
.items-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.75rem;
    margin-top: 0.75rem;
    font-family: var(--font-mono);
}
.items-table th {
    text-align: left;
    padding: 0.4rem 0.6rem;
    background: rgba(255,255,255,0.03);
    color: var(--text-muted);
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    font-size: 0.65rem;
}
.items-table td {
    padding: 0.4rem 0.6rem;
    border-top: 1px solid rgba(255,255,255,0.04);
    color: var(--text-secondary);
}
.variance-row { background: rgba(239,68,68,0.07); }
.variance-flag { color: #f87171; font-weight: 600; }

/* FILTER BAR */
.filter-bar {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-bottom: 1rem;
    align-items: center;
}

/* SYNC BAR */
.sync-bar {
    position: fixed;
    bottom: 0; left: 0; right: 0;
    background: var(--bg-secondary);
    border-top: 1px solid var(--border);
    padding: 0.4rem 2rem;
    font-family: var(--font-mono);
    font-size: 0.65rem;
    color: var(--text-muted);
    display: flex;
    justify-content: space-between;
    z-index: 9999;
}

/* Override Streamlit elements */
.stButton button {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-bright) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.75rem !important;
    border-radius: 5px !important;
    transition: all 0.15s !important;
}
.stButton button:hover {
    background: var(--bg-card-hover) !important;
    border-color: var(--accent) !important;
}
.stButton button[kind="primary"] {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    color: white !important;
}

div[data-testid="stSelectbox"] select,
div[data-testid="stSelectbox"] > div {
    background: var(--bg-card) !important;
    border-color: var(--border-bright) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-mono) !important;
}

div[data-testid="stExpander"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
}

.stDateInput input {
    background: var(--bg-card) !important;
    border-color: var(--border-bright) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-mono) !important;
}

/* Streamlit radio (hub selector) */
div[data-testid="stRadio"] label {
    font-family: var(--font-mono) !important;
    font-size: 0.8rem !important;
}

/* Dataframe */
.stDataFrame {
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
}

div[data-testid="stMetricValue"] {
    font-family: var(--font-mono) !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border) !important;
}

/* Info/warning boxes */
.stAlert {
    border-radius: 6px !important;
    font-family: var(--font-mono) !important;
    font-size: 0.8rem !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
def _init_state():
    defaults = {
        "active_hub":        "levis",
        "levis_data":        None,
        "bounty_data":       None,
        "last_fetch_ts":     None,
        "fetch_errors":      {},
        "days_window":       14,
        "status_filter":     "All",
        "brand_filter":      "All",
        "expanded_ids":      set(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ─────────────────────────────────────────────
# DATA FETCHING (CACHED PER SESSION)
# ─────────────────────────────────────────────
def do_fetch(hub: str, days: int):
    end_dt   = datetime.now()
    start_dt = end_dt - timedelta(days=days)
    start_s  = start_dt.strftime("%Y%m%d")   # Rule 2
    end_s    = end_dt.strftime("%Y%m%d")      # Rule 2

    with st.spinner(f"Fetching {hub.upper()} inbounds…"):
        if hub == "levis":
            recs, err = fetch_store_inbounds("levis", start_s, end_s)
            st.session_state["levis_data"]   = recs
            st.session_state["fetch_errors"]["levis"] = err
        else:
            results = fetch_multi_store(BOUNTY_STORE_KEYS, start_s, end_s)
            all_recs = []
            errors = {}
            for k, (recs, err) in results.items():
                all_recs.extend(recs)
                if err:
                    errors[k] = err
            # Rule 3: unified, sorted by most recent activity
            all_recs.sort(
                key=lambda r: r["last_event_ts"] or datetime.min.replace(tzinfo=timezone.utc),
                reverse=True
            )
            st.session_state["bounty_data"]  = all_recs
            st.session_state["fetch_errors"].update(errors)

    st.session_state["last_fetch_ts"] = datetime.now()


# ─────────────────────────────────────────────
# KPI COMPUTATION
# ─────────────────────────────────────────────
def compute_kpis(records: List[dict]) -> dict:
    if not records:
        return {
            "total_inbounds": 0, "expected_units": 0,
            "in_progress": 0, "awaiting": 0, "variances": 0, "complete": 0,
        }
    return {
        "total_inbounds":  len(records),
        "expected_units":  sum(r["expected_units"] for r in records),
        "in_progress":     sum(1 for r in records if r["is_in_progress"]),
        "awaiting":        sum(1 for r in records if r["status_code"] == 200),
        "variances":       sum(1 for r in records if r["is_variance"]),
        "complete":        sum(1 for r in records if r["is_complete"] and not r["is_variance"]),
    }


# ─────────────────────────────────────────────
# RENDERING HELPERS
# ─────────────────────────────────────────────
STORE_ACCENT_MAP = {k: v["accent"] for k, v in STORE_CONFIG.items()}

def _status_badge_html(rec: dict) -> str:
    color = rec["status_color"]
    return (
        f'<span class="status-badge" style="background:{color}22; color:{color}; border:1px solid {color}44;">'
        f'{rec["status_emoji"]} {rec["status_label"]}'
        f'</span>'
    )

def _store_pill_html(store_key: str) -> str:
    accent = STORE_ACCENT_MAP.get(store_key, "#64748b")
    name   = STORE_CONFIG[store_key]["display_name"]
    return (
        f'<span class="store-pill" style="background:{accent}22; color:{accent}; border:1px solid {accent}44;">'
        f'{name}</span>'
    )

def render_kpi_tiles(kpis: dict, extra_label: str = ""):
    cols = st.columns(6)
    tiles = [
        (cols[0], "kpi-blue",   "Total Inbounds",  str(kpis["total_inbounds"]), f"Last {st.session_state['days_window']}d"),
        (cols[1], "kpi-purple", "Expected Units",  f"{kpis['expected_units']:,}", "Across all shipments"),
        (cols[2], "kpi-amber",  "In Progress",     str(kpis["in_progress"]),    "Status < 203"),
        (cols[3], "kpi-amber",  "Awaiting Arrival",str(kpis["awaiting"]),       "Code 200"),
        (cols[4], "kpi-red",    "Variances",       str(kpis["variances"]),      "Code 204 — action required"),
        (cols[5], "kpi-green",  "Complete",        str(kpis["complete"]),       "Code 203"),
    ]
    for col, cls, label, val, sub in tiles:
        with col:
            st.markdown(
                f'<div class="kpi-tile {cls}">'
                f'<div class="kpi-label">{label}</div>'
                f'<div class="kpi-value">{val}</div>'
                f'<div class="kpi-sub">{sub}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_variance_alert(records: List[dict]):
    variances = [r for r in records if r["is_variance"]]
    if not variances:
        return
    brands = ", ".join(sorted({r["brand"] for r in variances}))
    refs = ", ".join(r["client_ref"] for r in variances[:5])
    more = f" +{len(variances)-5} more" if len(variances) > 5 else ""
    st.markdown(
        f'<div class="alert-variance">'
        f'⚠️ <strong>VARIANCE ALERT — {len(variances)} SHIPMENT(S) REQUIRE REVIEW</strong><br>'
        f'Brands affected: {brands}<br>'
        f'References: {refs}{more}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_inbound_card(rec: dict, show_brand_pill: bool = False):
    """Render a single inbound as an expandable card."""
    border_cls = "variance" if rec["is_variance"] else ("in-progress" if rec["is_in_progress"] else "complete")
    card_key   = f"exp_{rec['store_key']}_{rec['pn_id']}"

    status_html = _status_badge_html(rec)
    brand_html  = _store_pill_html(rec["store_key"]) if show_brand_pill else ""

    tracking_html = ""
    if rec["status_code"] == 200:
        sup_ref  = rec["supplier_ref"]
        waybill  = rec["waybill"]
        tracking_html = (
            f'<br><span style="color:var(--amber); font-family:var(--font-mono); font-size:0.72rem;">'
            f'🚚 Awaiting — Supplier Ref: <b>{sup_ref}</b> · Waybill: <b>{waybill}</b>'
            f'</span>'
        )

    header_md = (
        f'**{rec["client_ref"]}** &nbsp; `PN-{rec["pn_id"]}`'
    )

    with st.expander(
        f'{rec["status_emoji"]} {rec["client_ref"]}  ·  {rec["brand"]}  ·  {rec["status_label"]}  ·  {rec["item_count"]} SKU(s)  ·  {rec["expected_units"]} units',
        expanded=False,
    ):
        # Top info row
        c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
        with c1:
            st.markdown(
                f'<div style="font-family:var(--font-mono); font-size:0.72rem; color:var(--text-muted);">CLIENT REF</div>'
                f'<div style="font-family:var(--font-mono); font-size:0.88rem;">{rec["client_ref"]}</div>',
                unsafe_allow_html=True
            )
        with c2:
            st.markdown(
                f'<div style="font-family:var(--font-mono); font-size:0.72rem; color:var(--text-muted);">SUPPLIER REF</div>'
                f'<div style="font-family:var(--font-mono); font-size:0.88rem;">{rec["supplier_ref"]}</div>',
                unsafe_allow_html=True
            )
        with c3:
            st.markdown(
                f'<div style="font-family:var(--font-mono); font-size:0.72rem; color:var(--text-muted);">ESTIMATED ARRIVAL</div>'
                f'<div style="font-family:var(--font-mono); font-size:0.88rem;">{rec["est_arrival"]}</div>',
                unsafe_allow_html=True
            )
        with c4:
            st.markdown(
                f'<div style="font-family:var(--font-mono); font-size:0.72rem; color:var(--text-muted);">LAST EVENT</div>'
                f'<div style="font-family:var(--font-mono); font-size:0.88rem;">{rec["last_event_str"]}</div>',
                unsafe_allow_html=True
            )

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        # Tracking info for Awaiting Arrival
        if rec["status_code"] == 200:
            st.markdown(
                f'<div style="background:rgba(245,158,11,0.08); border:1px solid rgba(245,158,11,0.3); '
                f'border-radius:6px; padding:0.6rem 1rem; font-family:var(--font-mono); font-size:0.78rem; color:#fbbf24; margin-bottom:0.75rem;">'
                f'🚚 <b>AWAITING ARRIVAL</b> — '
                f'Supplier Ref: <b>{rec["supplier_ref"]}</b> &nbsp;|&nbsp; '
                f'Courier: <b>{rec["courier"]}</b> &nbsp;|&nbsp; '
                f'Waybill: <b>{rec["waybill"]}</b>'
                f'</div>',
                unsafe_allow_html=True
            )

        # Variance detail
        if rec["is_variance"]:
            st.markdown(
                f'<div style="background:rgba(239,68,68,0.07); border:1px solid rgba(239,68,68,0.3); '
                f'border-radius:6px; padding:0.6rem 1rem; font-family:var(--font-mono); font-size:0.78rem; color:#f87171; margin-bottom:0.75rem;">'
                f'⚠️ <b>VARIANCE DETECTED</b> — This inbound completed with quantity discrepancies. Executive review required.'
                f'</div>',
                unsafe_allow_html=True
            )

        # Items table
        items = rec.get("raw_items", [])
        if items:
            st.markdown(
                '<div style="font-family:var(--font-mono); font-size:0.65rem; '
                'text-transform:uppercase; letter-spacing:0.1em; color:var(--text-muted); margin-bottom:0.5rem;">'
                f'Items — {len(items)} SKU(s)</div>',
                unsafe_allow_html=True
            )
            rows_html = ""
            for item in items:
                sku      = item.get("itemNo", "—")
                name     = item.get("name", "—") or "—"
                expected = item.get("qty", 0) or 0
                received = item.get("receivedQty", 0) or 0
                variance = received != 0 and received != expected
                row_cls  = ' class="variance-row"' if variance else ""
                var_flag = f'<span class="variance-flag">⚠️ Rcvd {received}</span>' if variance else f'{received or "—"}'
                rows_html += (
                    f'<tr{row_cls}>'
                    f'<td>{sku}</td><td>{name}</td>'
                    f'<td style="text-align:right">{expected}</td>'
                    f'<td style="text-align:right">{var_flag}</td>'
                    f'</tr>'
                )
            st.markdown(
                f'<table class="items-table">'
                f'<thead><tr><th>SKU</th><th>Name</th><th style="text-align:right">Expected</th><th style="text-align:right">Received</th></tr></thead>'
                f'<tbody>{rows_html}</tbody></table>',
                unsafe_allow_html=True,
            )

        # Event timeline (compact)
        events = rec.get("raw_events", [])
        if events:
            with st.expander("📋 Event Timeline", expanded=False):
                tl_html = '<div style="font-family:var(--font-mono); font-size:0.72rem;">'
                for ev in events:
                    code = ev.get("code", "")
                    desc = ev.get("description", "")
                    ts   = _fmt_ts(ev.get("timeStamp", ""))
                    meta = INBOUND_STATUS_CODES.get(code, {})
                    color = meta.get("color", "#64748b")
                    emoji = meta.get("emoji", "•")
                    tl_html += (
                        f'<div style="padding:0.3rem 0; border-bottom:1px solid rgba(255,255,255,0.05);">'
                        f'<span style="color:{color}">{emoji} {desc}</span>'
                        f'<span style="color:var(--text-muted); float:right">{ts}</span>'
                        f'</div>'
                    )
                tl_html += '</div>'
                st.markdown(tl_html, unsafe_allow_html=True)

        # Metadata footer
        st.markdown(
            f'<div style="font-family:var(--font-mono); font-size:0.65rem; color:var(--text-muted); margin-top:0.75rem;">'
            f'PN ID: {rec["pn_id"]} &nbsp;|&nbsp; '
            f'Type: {rec["inbound_type"]} &nbsp;|&nbsp; '
            f'Channel: {rec["channel_id"]} &nbsp;|&nbsp; '
            f'Created: {rec["create_date"]}'
            f'</div>',
            unsafe_allow_html=True
        )


def render_filters(records: List[dict], show_brand: bool = False) -> List[dict]:
    """Render filter controls and return filtered records."""
    col_filters = st.columns([2, 2, 2, 2, 1])

    with col_filters[0]:
        status_opts = ["All", "Awaiting Arrival", "Arrived at Warehouse",
                       "Being Processed", "Processing Complete", "Complete — Variance Detected", "In Progress Only"]
        sf = st.selectbox("Status filter", status_opts, key=f"sf_{show_brand}",
                          label_visibility="collapsed")

    brand_f = "All"
    if show_brand:
        with col_filters[1]:
            brand_opts = ["All"] + sorted({r["brand"] for r in records})
            brand_f = st.selectbox("Brand filter", brand_opts, key="bf",
                                   label_visibility="collapsed")

    with col_filters[2]:
        sort_opts = ["Most Recent Activity", "Awaiting Arrival First", "Variance First", "Expected Units ↓"]
        sort_by = st.selectbox("Sort by", sort_opts, key=f"sort_{show_brand}",
                               label_visibility="collapsed")

    # Apply filters
    filtered = records[:]
    if sf == "In Progress Only":
        filtered = [r for r in filtered if r["is_in_progress"]]
    elif sf != "All":
        filtered = [r for r in filtered if r["status_label"] == sf]

    if brand_f != "All":
        filtered = [r for r in filtered if r["brand"] == brand_f]

    # Sort
    if sort_by == "Awaiting Arrival First":
        filtered.sort(key=lambda r: (0 if r["status_code"] == 200 else 1,
                                     -(r["last_event_ts"] or datetime.min.replace(tzinfo=timezone.utc)).timestamp()))
    elif sort_by == "Variance First":
        filtered.sort(key=lambda r: (0 if r["is_variance"] else 1,
                                     -(r["last_event_ts"] or datetime.min.replace(tzinfo=timezone.utc)).timestamp()))
    elif sort_by == "Expected Units ↓":
        filtered.sort(key=lambda r: r["expected_units"], reverse=True)
    # Default: already sorted by most recent activity

    with col_filters[3]:
        st.markdown(
            f'<div style="font-family:var(--font-mono); font-size:0.72rem; color:var(--text-muted); '
            f'padding-top:0.5rem;">{len(filtered)} of {len(records)} inbounds</div>',
            unsafe_allow_html=True
        )

    return filtered


# ─────────────────────────────────────────────
# MAIN LAYOUT
# ─────────────────────────────────────────────
def render_masthead():
    now = datetime.now().strftime("%d %b %Y  %H:%M")
    st.markdown(
        f'<div class="masthead">'
        f'<div class="masthead-icon">📦</div>'
        f'<div>'
        f'<div class="masthead-title">Parcelninja Inbound Control Centre</div>'
        f'<div class="masthead-subtitle">Stock Inflow Monitoring · {now} SAST</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_controls():
    """Top-level controls: hub selector, date window, refresh."""
    c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
    with c1:
        hub = st.radio(
            "Hub",
            ["levis", "bounty"],
            format_func=lambda x: "📌 Levi's SA Hub" if x == "levis" else "🏢 Bounty Brands Hub",
            horizontal=True,
            key="hub_radio",
            label_visibility="collapsed",
        )
        st.session_state["active_hub"] = hub

    with c2:
        days = st.selectbox(
            "Window",
            [7, 14, 30, 60],
            index=1,
            format_func=lambda d: f"Last {d} days",
            key="days_select",
            label_visibility="collapsed",
        )
        st.session_state["days_window"] = days

    with c3:
        if st.button("🔄 Refresh Data", type="primary", use_container_width=True):
            do_fetch(st.session_state["active_hub"], st.session_state["days_window"])

    with c4:
        last_ts = st.session_state.get("last_fetch_ts")
        if last_ts:
            elapsed = int((datetime.now() - last_ts).total_seconds() / 60)
            st.markdown(
                f'<div style="font-family:var(--font-mono); font-size:0.65rem; color:var(--text-muted); padding-top:0.6rem;">'
                f'Last fetch: {elapsed}m ago</div>',
                unsafe_allow_html=True,
            )

    return hub, days


def render_error_strip(errors: dict, store_keys: List[str]):
    for k in store_keys:
        err = errors.get(k)
        if err:
            st.warning(f"⚡ {STORE_CONFIG[k]['display_name']}: {err}")


def render_hub_levis(records: List[dict]):
    """Levi's SA Hub view."""
    st.markdown(
        '<div class="section-header">📌 Levi\'s SA — Inbound Stock</div>',
        unsafe_allow_html=True
    )

    kpis = compute_kpis(records)
    render_kpi_tiles(kpis)

    if kpis["variances"] > 0:
        render_variance_alert(records)

    if not records:
        st.info("No inbounds found for the selected period. Click Refresh Data to fetch.")
        return

    # In-Progress section
    in_prog = [r for r in records if r["is_in_progress"]]
    if in_prog:
        st.markdown(
            f'<div class="section-header" style="color:var(--amber); border-color:rgba(245,158,11,0.3);">'
            f'⏳ IN PROGRESS — {len(in_prog)} shipment(s)</div>',
            unsafe_allow_html=True
        )
        for rec in in_prog:
            render_inbound_card(rec, show_brand_pill=False)

    # All inbounds section
    st.markdown('<div class="section-header" style="margin-top:1.5rem;">📋 All Inbounds</div>', unsafe_allow_html=True)
    filtered = render_filters(records, show_brand=False)
    for rec in filtered:
        render_inbound_card(rec, show_brand_pill=False)


def render_hub_bounty(records: List[dict]):
    """Bounty Brands Hub — unified 5-store view (Rule 3)."""
    st.markdown(
        '<div class="section-header">🏢 Bounty Brands — Unified Inbound View (Diesel · Hurley · Jeep · Reebok · Superdry)</div>',
        unsafe_allow_html=True
    )

    kpis = compute_kpis(records)
    render_kpi_tiles(kpis)

    if kpis["variances"] > 0:
        render_variance_alert(records)

    # Per-brand KPI strip
    if records:
        brand_cols = st.columns(5)
        for i, sk in enumerate(BOUNTY_STORE_KEYS):
            brand_recs = [r for r in records if r["store_key"] == sk]
            cfg = STORE_CONFIG[sk]
            with brand_cols[i]:
                st.markdown(
                    f'<div style="border:1px solid {cfg["accent"]}33; border-radius:6px; padding:0.7rem 0.8rem; '
                    f'background:{cfg["accent"]}0a; margin-bottom:0.75rem;">'
                    f'<div style="font-family:var(--font-mono); font-size:0.65rem; color:{cfg["accent"]}; '
                    f'text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.3rem;">{cfg["display_name"]}</div>'
                    f'<div style="font-family:var(--font-mono); font-size:1.4rem; font-weight:700; color:var(--text-primary);">{len(brand_recs)}</div>'
                    f'<div style="font-family:var(--font-mono); font-size:0.65rem; color:var(--text-muted);">'
                    f'{sum(r["expected_units"] for r in brand_recs):,} units · '
                    f'<span style="color:var(--red)">{sum(1 for r in brand_recs if r["is_variance"])} var</span>'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    if not records:
        st.info("No inbounds found. Click Refresh Data to fetch all Bounty Brand stores.")
        return

    # Variance section (executive priority)
    variances = [r for r in records if r["is_variance"]]
    if variances:
        st.markdown(
            f'<div class="section-header" style="color:var(--red); border-color:rgba(239,68,68,0.3);">'
            f'⚠️ VARIANCE ALERTS — {len(variances)} shipment(s) require executive review</div>',
            unsafe_allow_html=True
        )
        for rec in variances:
            render_inbound_card(rec, show_brand_pill=True)

    # In-Progress (excluding variances already shown)
    in_prog = [r for r in records if r["is_in_progress"]]
    if in_prog:
        st.markdown(
            f'<div class="section-header" style="color:var(--amber); border-color:rgba(245,158,11,0.3); margin-top:1.5rem;">'
            f'⏳ IN PROGRESS — {len(in_prog)} shipment(s) not yet complete</div>',
            unsafe_allow_html=True
        )
        for rec in in_prog:
            render_inbound_card(rec, show_brand_pill=True)

    # Unified all-inbounds table (Rule 3: sorted by most recent)
    st.markdown(
        '<div class="section-header" style="margin-top:1.5rem;">📋 All Inbounds — Unified View</div>',
        unsafe_allow_html=True
    )
    filtered = render_filters(records, show_brand=True)
    for rec in filtered:
        render_inbound_card(rec, show_brand_pill=True)

    # Summary DataFrame export
    if records:
        st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)
        with st.expander("📊 Tabular Export View"):
            df = pd.DataFrame([{
                "Brand":          r["brand"],
                "Client Ref":     r["client_ref"],
                "Supplier Ref":   r["supplier_ref"],
                "Status":         r["status_label"],
                "Expected Units": r["expected_units"],
                "SKU Count":      r["item_count"],
                "Est. Arrival":   r["est_arrival"],
                "Waybill":        r["waybill"],
                "Last Event":     r["last_event_str"],
                "PN ID":          r["pn_id"],
            } for r in filtered])
            st.dataframe(df, use_container_width=True, hide_index=True, height=400)
            csv = df.to_csv(index=False)
            st.download_button(
                "⬇️ Export CSV",
                data=csv,
                file_name=f"bounty_inbounds_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
            )


# ─────────────────────────────────────────────
# SYNC BAR
# ─────────────────────────────────────────────
def render_sync_bar():
    last_ts = st.session_state.get("last_fetch_ts")
    ts_str  = last_ts.strftime("%Y-%m-%d %H:%M:%S") if last_ts else "Never"
    rate    = "API: 4,000 req/hr limit"
    st.markdown(
        f'<div class="sync-bar">'
        f'<span>📡 Parcelninja · storeapi.parcelninja.com</span>'
        f'<span>Last sync: {ts_str} · {rate}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    render_masthead()

    hub, days = render_controls()

    st.markdown("<hr style='border-color:var(--border); margin:0.75rem 0;'>", unsafe_allow_html=True)

    # Auto-fetch on first load
    if hub == "levis" and st.session_state["levis_data"] is None:
        do_fetch("levis", days)
    elif hub == "bounty" and st.session_state["bounty_data"] is None:
        do_fetch("bounty", days)

    errors = st.session_state.get("fetch_errors", {})

    if hub == "levis":
        render_error_strip(errors, ["levis"])
        records = st.session_state.get("levis_data") or []
        render_hub_levis(records)
    else:
        render_error_strip(errors, BOUNTY_STORE_KEYS)
        records = st.session_state.get("bounty_data") or []
        render_hub_bounty(records)

    render_sync_bar()


if __name__ == "__main__":
    main()

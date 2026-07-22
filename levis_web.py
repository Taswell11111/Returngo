"""
Levi's — ReturnGO Ops Dashboard
================================


Architecture:
  BASE  → ReturnGO API (RMAs, tracking, comments, resolution) via returngo_core
  ADD-ON → Parcelninja (inbound cross-ref for clientId + courier tracking scrape) via returngo_core

Store: Levi's (levis-sa.myshopify.com)
Dashboard Features:
  • RMA Command Centre: View, filter, update pending/approved RMAs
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
import random
import warnings
from pathlib import Path, PurePath
from datetime import datetime, timedelta, timezone, date
from packaging import version
from typing import Optional, Tuple, Dict, Set, Union, Any, Mapping, List, Literal
import concurrent.futures
import altair as alt
from urllib.parse import parse_qs, unquote, urlparse

from returngo_core import (
    DISPLAY_TZ, DISPLAY_TZ_NAME, ACTIVE_RG_STATUSES, COURIER_STATUS_OPTIONS, RG_RPS, RATE_LIMIT_INFO,
    UserSettings, PerformanceMetrics,
    safe_get, safe_parse_date_iso, format_date, compute_days_since, get_event_date,
    get_received_date, get_credit_date, get_resolution_types, has_tracking_update_comment,
    get_tracking_number_with_indicator, get_last_rma_update, is_resolution_actioned,
    extract_order_name, extract_customer_name, check_for_flagged_comment,
    api_url, returngo_limiter, update_rate_limit_info, get_requests_session, get_pn_session,
    get_rma_by_id as core_get_rma_by_id, post_rma_comment as core_post_rma_comment, push_tracking_update as core_push_tracking_update,
    scrape_parcel_ninja_status, get_shipment_status,
    _load_file, _save_file, update_perf_metric,
    _fetch_pn_inbound_events, _parse_pn_ts, _fmt_pn_ts
)

# ─────────────────────────────────────────────
# TRACKING UPDATE FEATURE IMPORT
# ─────────────────────────────────────────────
from tracking_update_feature import (
    update_tracking_via_api,
    show_update_tracking_reference_dialog,
    render_tracking_update_button,
    validate_tracking_reference,
    format_tracking_update_log_entry
)


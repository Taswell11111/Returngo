"""Runtime monkey-patches for Streamlit 1.68 compatibility and API fixes."""

from pathlib import Path
import pickle
import threading
import time

import pandas as pd
import requests

import returngo_core as core


_PERF_LOCK = threading.Lock()


def apply_runtime_fixes(app) -> None:
    """Apply fixes without requiring broad rewrites of the dashboard module."""

    # Streamlit 1.68 deprecates components.html. These custom iframe fallbacks
    # also produce MutationObserver/sandbox console errors.
    app.components.html = lambda *args, **kwargs: None
    app.inject_sidebar_toggle_fallback_js = lambda: None

    # Fix the "All" / Total Open metric filter and make filtering defensive.
    def fixed_apply_filters(df: pd.DataFrame) -> pd.DataFrame:
        import streamlit as st

        if df.empty:
            return df

        active = st.session_state.get("active_filters", set())
        if not active:
            return df

        if "All" in active:
            return df[df["status"].str.lower().isin(["pending", "approved", "received"])]

        filter_map = {
            "Pending Requests": lambda d: d["status"].str.lower().eq("pending"),
            "Received": lambda d: d["status"].str.lower().eq("received"),
            "Courier Cancelled": lambda d: d["tracking_status"].str.lower().str.contains("cancelled", na=False),
            "RG APPROVED > SUBMITTED TO COURIER": lambda d: d["status"].str.lower().eq("approved") & d["tracking_status"].str.lower().str.contains("submitted to courier", na=False),
            "Approved > Delivered": lambda d: d["status"].str.lower().eq("approved") & d["tracking_status"].str.lower().str.contains("delivered", na=False),
            "No Tracking": lambda d: d["status"].str.lower().isin(["approved", "received"]) & d["tracking_number"].isin(["", "-"]),
            "Resolution Actioned": lambda d: d["resolution_actioned"].str.lower().eq("yes"),
            "No Resolution Actioned": lambda d: d["status"].str.lower().eq("received") & d["resolution_actioned"].str.lower().ne("yes"),
            "In Transit": lambda d: d["tracking_status"].str.lower().str.contains("routing delivery|out for delivery", na=False),
            "Ready to close: Refund to credit": lambda d: d["resolution_type"].astype(str).str.contains("RefundToStoreCredit", na=False) & d["resolution_actioned"].astype(str).str.lower().eq("yes") & (pd.to_numeric(d["days_since_credit"], errors="coerce") >= 30),
            "Flagged": lambda d: d["is_flagged"].fillna(False).astype(bool),
        }

        combined = pd.Series(False, index=df.index)
        for name in active:
            condition = filter_map.get(name)
            if condition:
                combined |= condition(df)
        return df.loc[combined]

    app.apply_filters = fixed_apply_filters

    # Use multi-term search consistently in the additional filter bar.
    def fixed_apply_additional_filters(df: pd.DataFrame) -> pd.DataFrame:
        import streamlit as st

        if df.empty:
            return df

        filtered = df.copy()
        status_multi = st.session_state.get("status_multi", [])
        if status_multi:
            filtered = filtered[filtered["status"].isin(status_multi)]

        res_multi = st.session_state.get("res_multi", [])
        if res_multi:
            filtered = filtered[filtered["resolution_type"].isin(res_multi)]

        actioned_multi = st.session_state.get("actioned_multi", [])
        if actioned_multi:
            if set(actioned_multi) == {"Yes"}:
                filtered = filtered[filtered["resolution_actioned"].str.lower().eq("yes")]
            elif set(actioned_multi) == {"No"}:
                filtered = filtered[filtered["resolution_actioned"].str.lower().ne("yes")]

        tracking_multi = st.session_state.get("tracking_multi", [])
        if tracking_multi:
            filtered = filtered[filtered["tracking_status"].isin(tracking_multi)]

        search_query = st.session_state.get("search_query_input", "").strip()
        if search_query:
            filtered = filtered.loc[app.build_search_mask(filtered, search_query)]

        return filtered

    app.apply_additional_filters = fixed_apply_additional_filters


def apply_core_fixes() -> None:
    """Fix shared ReturnGO comment, metrics, and date behavior."""

    import logging
    logger = logging.getLogger(__name__)

    def fixed_compute_days_since(from_date):
        if not from_date:
            return 0
        now = core.datetime.now(core.timezone.utc)
        from_utc = from_date.astimezone(core.timezone.utc) if from_date.tzinfo else from_date.replace(tzinfo=core.timezone.utc)
        return max(0, (now - from_utc).days)

    core.compute_days_since = fixed_compute_days_since

    def fixed_get_last_rma_update(rma_data: dict) -> str:
        comments = core.safe_get(rma_data, "comments", []) or []
        if not comments:
            return ""

        def comment_timestamp(comment):
            dt = core.safe_parse_date_iso(comment.get("datetime"))
            return dt.timestamp() if dt else 0

        latest = max(comments, key=comment_timestamp)
        dt = core.safe_parse_date_iso(latest.get("datetime"))
        raw = core.re.sub(r"<[^>]+>", "", latest.get("htmlText", ""))
        plain = core.html_lib.unescape(raw).strip()[:100]
        prefix = core.format_date(dt, "%d-%m-%y %H:%M") if dt else ""
        return f"{prefix} - {plain}" if prefix else plain

    core.get_last_rma_update = fixed_get_last_rma_update

    def fixed_post_rma_comment(session, headers, rma_id, comment_text, perf_file):
        core.returngo_limiter.wait_if_needed()
        try:
            started = time.time()
            response = session.post(
                core.api_url(f"/rma/{rma_id}/comment"),
                headers=headers,
                json={"commentType": "merchant", "htmlText": str(comment_text)},
                timeout=60,
            )
            core.update_perf_metric(perf_file, time.time() - started)
            core.update_rate_limit_info(response.headers)
            response.raise_for_status()
            return True
        except requests.exceptions.RequestException as exc:
            logger.error("[ReturnGO] Network error posting comment to RMA %s: %s", rma_id, exc)
        except Exception as exc:
            logger.error("[ReturnGO] Unexpected error posting comment to RMA %s: %s", rma_id, exc)
        return False

    core.post_rma_comment = fixed_post_rma_comment

    # Serialize metric-file reads/writes and replace the file atomically.
    def fixed_update_perf_metric(perf_file: Path, api_time: float, last_sync_duration=None):
        with _PERF_LOCK:
            metrics = core._load_file(perf_file, core.PerformanceMetrics)
            metrics.api_call_times.append(api_time)
            metrics.api_call_times = metrics.api_call_times[-100:]
            if metrics.api_call_times:
                metrics.avg_response_time = sum(metrics.api_call_times) / len(metrics.api_call_times)
            if last_sync_duration is not None:
                metrics.last_sync_duration = last_sync_duration

            temp_file = perf_file.with_name(perf_file.name + ".tmp")
            try:
                with open(temp_file, "wb") as handle:
                    pickle.dump(metrics, handle)
                temp_file.replace(perf_file)
            except Exception as exc:
                logger.error("Failed to save %s: %s", perf_file, exc)

    core.update_perf_metric = fixed_update_perf_metric

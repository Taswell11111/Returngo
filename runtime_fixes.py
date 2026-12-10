"""Runtime compatibility and data-integrity fixes for the Levi's dashboard."""

from pathlib import Path
import logging
import pickle
import threading
import time

import pandas as pd
import requests
import streamlit as st

import returngo_core as core


_LOGGER = logging.getLogger(__name__)
_PERF_LOCK = threading.Lock()


def apply_core_fixes(app) -> None:
    """Patch shared helpers and the aliases imported by levis_web."""

    def compute_days_since(from_date):
        if not from_date:
            return 0
        now = core.datetime.now(core.timezone.utc)
        from_utc = (
            from_date.astimezone(core.timezone.utc)
            if from_date.tzinfo
            else from_date.replace(tzinfo=core.timezone.utc)
        )
        return max(0, (now - from_utc).days)

    core.compute_days_since = compute_days_since
    app.compute_days_since = compute_days_since

    def post_rma_comment(session, headers, rma_id, comment_text, perf_file):
        """Post comments using the payload shape used by the dashboard update flow."""
        core.returngo_limiter.wait_if_needed()
        try:
            started = time.time()
            response = session.post(
                core.api_url(f"/rma/{rma_id}/comment"),
                headers=headers,
                json={"commentType": "merchant", "htmlText": str(comment_text)},
                timeout=60,
            )
            update_perf_metric(perf_file, time.time() - started)
            core.update_rate_limit_info(response.headers)
            response.raise_for_status()
            return True
        except requests.exceptions.RequestException as exc:
            _LOGGER.error("[ReturnGO] Failed posting comment for RMA %s: %s", rma_id, exc)
        except Exception:
            _LOGGER.exception("[ReturnGO] Unexpected error posting comment for RMA %s", rma_id)
        return False

    core.post_rma_comment = post_rma_comment
    app.core_post_rma_comment = post_rma_comment

    def update_perf_metric(perf_file: Path, api_time: float, last_sync_duration=None):
        """Serialize concurrent metric updates and atomically replace the pickle."""
        with _PERF_LOCK:
            metrics = core._load_file(perf_file, core.PerformanceMetrics)
            metrics.api_call_times.append(api_time)
            metrics.api_call_times = metrics.api_call_times[-100:]
            if metrics.api_call_times:
                metrics.avg_response_time = sum(metrics.api_call_times) / len(metrics.api_call_times)
            if last_sync_duration is not None:
                metrics.last_sync_duration = last_sync_duration

            temp_file = perf_file.with_name(f"{perf_file.name}.{threading.get_ident()}.tmp")
            try:
                with open(temp_file, "wb") as handle:
                    pickle.dump(metrics, handle)
                    handle.flush()
                temp_file.replace(perf_file)
            except Exception:
                _LOGGER.exception("Failed to save performance metrics to %s", perf_file)
                try:
                    temp_file.unlink(missing_ok=True)
                except OSError:
                    pass

    core.update_perf_metric = update_perf_metric
    app.update_perf_metric = update_perf_metric


def apply_app_fixes(app) -> None:
    """Avoid iframe JavaScript errors and fix metric/filter behavior."""

    # Sidebar positioning is already handled by app CSS. The iframe fallback
    # and auto-refresh timer rely on cross-frame DOM access and are unsafe here.
    app.inject_sidebar_toggle_fallback_js = lambda: None
    app.components.html = lambda *args, **kwargs: None

    def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        active = st.session_state.get("active_filters", set())
        if not active:
            return df
        if "All" in active:
            return df[df["status"].astype(str).str.lower().isin(["pending", "approved", "received"])]

        filter_map = {
            "Pending Requests": lambda d: d["status"].astype(str).str.lower().eq("pending"),
            "Received": lambda d: d["status"].astype(str).str.lower().eq("received"),
            "Courier Cancelled": lambda d: d["tracking_status"].astype(str).str.lower().str.contains("cancelled", na=False),
            "RG APPROVED > SUBMITTED TO COURIER": lambda d: d["status"].astype(str).str.lower().eq("approved") & d["tracking_status"].astype(str).str.lower().str.contains("submitted to courier", na=False),
            "Approved > Delivered": lambda d: d["status"].astype(str).str.lower().eq("approved") & d["tracking_status"].astype(str).str.lower().str.contains("delivered", na=False),
            "No Tracking": lambda d: d["status"].astype(str).str.lower().isin(["approved", "received"]) & d["tracking_number"].isin(["", "-"]),
            "Resolution Actioned": lambda d: d["resolution_actioned"].astype(str).str.lower().eq("yes"),
            "No Resolution Actioned": lambda d: d["status"].astype(str).str.lower().eq("received") & d["resolution_actioned"].astype(str).str.lower().ne("yes"),
            "In Transit": lambda d: d["tracking_status"].astype(str).str.lower().str.contains("routing delivery|out for delivery", na=False),
            "Ready to close: Refund to credit": lambda d: d["resolution_type"].astype(str).str.contains("RefundToStoreCredit", na=False) & d["resolution_actioned"].astype(str).str.lower().eq("yes") & (pd.to_numeric(d["days_since_credit"], errors="coerce") >= 30),
            "Flagged": lambda d: d["is_flagged"].fillna(False).astype(bool),
        }
        mask = pd.Series(False, index=df.index)
        for name in active:
            predicate = filter_map.get(name)
            if predicate:
                mask |= predicate(df)
        return df.loc[mask]

    def apply_additional_filters(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        filtered = df.copy()

        status_multi = st.session_state.get("status_multi", [])
        if status_multi:
            filtered = filtered[filtered["status"].isin(status_multi)]
        resolution_multi = st.session_state.get("res_multi", [])
        if resolution_multi:
            filtered = filtered[filtered["resolution_type"].isin(resolution_multi)]
        actioned_multi = st.session_state.get("actioned_multi", [])
        if set(actioned_multi) == {"Yes"}:
            filtered = filtered[filtered["resolution_actioned"].astype(str).str.lower().eq("yes")]
        elif set(actioned_multi) == {"No"}:
            filtered = filtered[filtered["resolution_actioned"].astype(str).str.lower().ne("yes")]
        tracking_multi = st.session_state.get("tracking_multi", [])
        if tracking_multi:
            filtered = filtered[filtered["tracking_status"].isin(tracking_multi)]

        query = st.session_state.get("search_query_input", "").strip()
        if query:
            filtered = filtered.loc[app.build_search_mask(filtered, query)]
        return filtered

    app.apply_filters = apply_filters
    app.apply_additional_filters = apply_additional_filters

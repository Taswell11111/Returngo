# ─────────────────────────────────────────────
# TRACKING REFERENCE UPDATE FEATURE
# ─────────────────────────────────────────────
# This module integrates with RG_ActionReport backend to provide
# inline tracking reference updates directly from the data table.

import streamlit as st
import requests
import pandas as pd
from typing import Tuple, Optional
from datetime import datetime, timezone
from returngo_core import DISPLAY_TZ, DISPLAY_TZ_NAME, safe_get, format_date


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

def get_rg_action_report_url() -> str:
    """Get RG_ActionReport API base URL from secrets."""
    return st.secrets.get("RG_ActionReport_URL", "http://localhost:5000")


def get_levi_credentials() -> dict:
    """Get Levi's credentials for API calls."""
    api_key = st.secrets.get("Levis_RETURNGO_API_KEY") or st.secrets.get("RETURNGO_API_KEY")
    store_url = "levis-sa.myshopify.com"
    
    if not api_key:
        raise ValueError("Missing Levis API credentials in secrets")
    
    return {
        "api_key": api_key,
        "store_url": store_url
    }


# ─────────────────────────────────────────────
# API INTEGRATION
# ─────────────────────────────────────────────

def update_tracking_via_api(
    rma_id: str,
    new_tracking_ref: str,
    shipment_id: Optional[str] = None,
    row_data: Optional[pd.Series] = None
) -> Tuple[bool, str]:
    """
    Update tracking reference via RG_ActionReport API backend.
    
    Args:
        rma_id: The RMA ID to update
        new_tracking_ref: The new tracking reference (e.g., "OPT-123456")
        shipment_id: Optional shipment ID from row data
        row_data: Optional row data for context
    
    Returns:
        Tuple of (success: bool, message: str)
    """
    
    try:
        # Validate inputs
        if not rma_id or not new_tracking_ref:
            return False, "RMA ID and tracking reference cannot be empty"
        
        if not new_tracking_ref.strip():
            return False, "Tracking reference cannot be whitespace only"
        
        rg_url = get_rg_action_report_url()
        credentials = get_levi_credentials()
        
        # Extract shipment ID if available
        if row_data is not None and shipment_id is None:
            shipment_id = safe_get(row_data.get("json_data", {}), "shipments.0.shipmentId")
        
        # Prepare payload for RG_ActionReport
        payload = {
            "rma_id": str(rma_id).strip(),
            "tracking_reference": str(new_tracking_ref).strip(),
            "shipment_id": str(shipment_id).strip() if shipment_id else None,
            "store_url": credentials["store_url"],
            "levis_credentials": {
                "api_key": credentials["api_key"],
                "store_url": credentials["store_url"]
            },
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
        # Call RG_ActionReport API endpoint
        endpoint = f"{rg_url}/api/tracking/update"
        response = requests.post(
            endpoint,
            json=payload,
            timeout=30,
            headers={"Content-Type": "application/json"}
        )
        
        # Handle response
        if response.status_code == 200:
            result = response.json()
            message = result.get("message", "Tracking updated successfully")
            return True, message
        elif response.status_code == 401:
            return False, "Authentication failed: Invalid Levi's credentials"
        elif response.status_code == 400:
            error_detail = response.json().get("message", "Bad request")
            return False, f"Validation error: {error_detail}"
        else:
            return False, f"API Error ({response.status_code}): {response.text[:200]}"
            
    except requests.Timeout:
        return False, "Request timeout: RG_ActionReport server not responding"
    except requests.ConnectionError:
        return False, f"Connection error: Cannot reach RG_ActionReport at {get_rg_action_report_url()}"
    except ValueError as e:
        return False, f"Configuration error: {str(e)}"
    except Exception as e:
        return False, f"Unexpected error: {str(e)}"


# ─────────────────────────────────────────────
# UI DIALOGS & COMPONENTS
# ─────────────────────────────────────────────

@st.dialog("Update Tracking Reference", width="large")
def show_update_tracking_reference_dialog(
    rma_id: str,
    current_tracking: str,
    row_data: Optional[pd.Series] = None,
    on_success_callback=None
):
    """
    Dialog to update the tracking reference for an RMA.
    
    Args:
        rma_id: The RMA ID
        current_tracking: Current tracking number (with indicator if applicable)
        row_data: Full row data from the DataFrame
        on_success_callback: Optional callback function to invoke on successful update
    """
    
    # Clean the current tracking for display (remove indicator)
    display_tracking = str(current_tracking).replace(" ↻", "").strip()
    
    st.subheader(f"🔄 Update Tracking Reference")
    st.markdown(f"**RMA ID:** `{rma_id}`")
    st.markdown(f"**Current Tracking:** `{display_tracking if display_tracking and display_tracking != '-' else 'None'}`")
    
    st.markdown("---")
    
    # Input field for new tracking reference
    new_tracking_ref = st.text_input(
        "New Tracking Reference",
        value=display_tracking if display_tracking and display_tracking != '-' else "",
        placeholder="e.g., OPT-123456789",
        key=f"tracking_input_{rma_id}",
        disabled=st.session_state.get("is_busy", False),
        help="Enter the new tracking reference (e.g., OPT-123456789)"
    )
    
    # Validation feedback
    if new_tracking_ref and new_tracking_ref == display_tracking:
        st.info("⚠️ New tracking reference is the same as current")
    
    st.markdown("---")
    
    # Action buttons
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        if st.button(
            "✅ Update",
            key=f"btn_update_tracking_{rma_id}",
            disabled=st.session_state.get("is_busy", False) or not new_tracking_ref or new_tracking_ref == display_tracking,
            use_container_width=True,
            type="primary"
        ):
            if not new_tracking_ref.strip():
                st.error("Tracking reference cannot be empty")
            else:
                # Call the API
                with st.spinner("Updating tracking reference..."):
                    success, message = update_tracking_via_api(
                        rma_id=rma_id,
                        new_tracking_ref=new_tracking_ref,
                        row_data=row_data
                    )
                
                if success:
                    st.success(f"✅ {message}")
                    st.session_state.last_tracking_update = {
                        "rma_id": rma_id,
                        "old_tracking": display_tracking,
                        "new_tracking": new_tracking_ref,
                        "timestamp": datetime.now(timezone.utc)
                    }
                    
                    # Invoke callback if provided
                    if on_success_callback:
                        on_success_callback(rma_id)
                    
                    # Close dialog by clearing session state
                    st.session_state.tracking_dialog_open = False
                    import time
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error(f"❌ Update failed: {message}")
    
    with col2:
        if st.button(
            "❌ Cancel",
            key=f"btn_cancel_tracking_{rma_id}",
            use_container_width=True
        ):
            st.session_state.tracking_dialog_open = False
            st.rerun()
    
    with col3:
        st.markdown("_No changes will be made until you click 'Update'_")


def render_tracking_update_button(
    rma_id: str,
    tracking_number: str,
    row_data: Optional[pd.Series] = None,
    button_key: Optional[str] = None,
    on_success_callback=None
) -> bool:
    """
    Render an inline button to update tracking reference.
    Returns True if clicked.
    
    Args:
        rma_id: The RMA ID
        tracking_number: Current tracking number
        row_data: Full row data
        button_key: Unique key for button (auto-generated if not provided)
        on_success_callback: Callback on successful update
    """
    
    if button_key is None:
        button_key = f"track_update_{rma_id}"
    
    # Clean tracking for display
    clean_tracking = str(tracking_number).replace(" ↻", "").strip()
    
    if not clean_tracking or clean_tracking == "-":
        # No tracking number to update
        return False
    
    col1, col2 = st.columns([4, 1])
    
    with col1:
        st.text(f"📦 {clean_tracking}")
    
    with col2:
        if st.button(
            "🔄",
            key=f"{button_key}_btn",
            help="Update this tracking reference",
            disabled=st.session_state.get("is_busy", False),
            use_container_width=True
        ):
            show_update_tracking_reference_dialog(
                rma_id=rma_id,
                current_tracking=tracking_number,
                row_data=row_data,
                on_success_callback=on_success_callback
            )
            return True
    
    return False


# ─────────────────────────────────────────────
# TABLE INTEGRATION
# ─────────────────────────────────────────────

def add_tracking_update_column(display_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a column with tracking update buttons to the display dataframe.
    This function modifies the dataframe in-place and returns it.
    
    Args:
        display_df: The display dataframe to augment
    
    Returns:
        Modified dataframe with tracking update column
    """
    
    df = display_df.copy()
    
    # Create a column with inline update buttons
    # This will be rendered differently based on context
    df["Tracking Action"] = df.apply(
        lambda row: f"🔄 {row.get('Tracking Number', 'N/A')}",
        axis=1
    )
    
    return df


def render_tracking_updates_status():
    """Render the status of recent tracking updates in the UI."""
    
    if "last_tracking_update" not in st.session_state:
        return
    
    last_update = st.session_state.last_tracking_update
    if not last_update:
        return
    
    rma_id = last_update.get("rma_id", "")
    old_tracking = last_update.get("old_tracking", "")
    new_tracking = last_update.get("new_tracking", "")
    timestamp = last_update.get("timestamp")
    
    time_str = format_date(timestamp, "%H:%M:%S") if timestamp else "Unknown"
    
    st.toast(
        f"✅ Tracking updated for RMA {rma_id}\n{old_tracking} → {new_tracking}",
        icon="🔄"
    )


# ─────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────

def validate_tracking_reference(tracking_ref: str) -> Tuple[bool, str]:
    """
    Validate a tracking reference format.
    
    Args:
        tracking_ref: The tracking reference to validate
    
    Returns:
        Tuple of (is_valid: bool, error_message: str)
    """
    
    if not tracking_ref:
        return False, "Tracking reference cannot be empty"
    
    tracking_ref = str(tracking_ref).strip()
    
    if not tracking_ref:
        return False, "Tracking reference cannot be whitespace only"
    
    # Basic validation: should be alphanumeric with hyphens
    if not all(c.isalnum() or c in '-_' for c in tracking_ref):
        return False, "Tracking reference contains invalid characters"
    
    if len(tracking_ref) < 5:
        return False, "Tracking reference seems too short"
    
    if len(tracking_ref) > 50:
        return False, "Tracking reference seems too long"
    
    return True, ""


def format_tracking_update_log_entry(rma_id: str, old_ref: str, new_ref: str) -> str:
    """
    Format a tracking update entry for the operations log.
    
    Args:
        rma_id: The RMA ID
        old_ref: Previous tracking reference
        new_ref: New tracking reference
    
    Returns:
        Formatted log entry string
    """
    
    timestamp = datetime.now(timezone.utc).astimezone(DISPLAY_TZ).strftime("%Y-%m-%d %H:%M:%S")
    return f"[{timestamp}] Tracking updated for RMA {rma_id}: {old_ref} → {new_ref}"

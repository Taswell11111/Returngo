"""Streamlit deployment entry point for the Levi's dashboard."""

import streamlit as st

import levis_web as app
import runtime_fixes


# Prefer Streamlit secrets for ParcelNinja credentials. The exposed source
# credentials must be rotated; configure these two values in app secrets.
parcel_ninja_username = st.secrets.get("PARCELNINJA_USERNAME")
parcel_ninja_password = st.secrets.get("PARCELNINJA_PASSWORD")
if parcel_ninja_username and parcel_ninja_password:
    app.PARCELNINJA_USERNAME = parcel_ninja_username
    app.PARCELNINJA_PASSWORD = parcel_ninja_password
else:
    st.error("Missing ParcelNinja credentials. Configure PARCELNINJA_USERNAME and PARCELNINJA_PASSWORD in Streamlit secrets.")
    st.stop()

runtime_fixes.apply_core_fixes(app)
runtime_fixes.apply_app_fixes(app)
app.main()

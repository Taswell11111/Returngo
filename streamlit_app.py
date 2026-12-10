"""Streamlit deployment entry point for the Levi's dashboard."""

import streamlit as st

import levis_web as app
import app_fixes


# Load external credentials only from Streamlit secrets.
parcel_ninja_username = st.secrets.get("PARCELNINJA_USERNAME")
parcel_ninja_password = st.secrets.get("PARCELNINJA_PASSWORD")

if parcel_ninja_username:
    app.PARCELNINJA_USERNAME = parcel_ninja_username
if parcel_ninja_password:
    app.PARCELNINJA_PASSWORD = parcel_ninja_password

app_fixes.apply_runtime_fixes(app)
app.main()

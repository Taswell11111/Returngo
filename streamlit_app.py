"""Streamlit deployment entry point for the Levi's dashboard.

This wrapper disables the app's unused custom-JavaScript fallback components,
which avoids browser-side MutationObserver errors and Streamlit component
compatibility warnings. Keep levis_web.py as the dashboard implementation.
"""

import streamlit as st

import levis_web as app


# Prefer secrets for external credentials instead of repository constants.
parcel_ninja_username = st.secrets.get("PARCELNINJA_USERNAME")
parcel_ninja_password = st.secrets.get("PARCELNINJA_PASSWORD")

if parcel_ninja_username:
    app.PARCELNINJA_USERNAME = parcel_ninja_username
if parcel_ninja_password:
    app.PARCELNINJA_PASSWORD = parcel_ninja_password


# The sidebar fallback is already provided by inject_custom_css(). Removing
# the custom component prevents document.body observer timing errors.
app.inject_sidebar_toggle_fallback_js = lambda: None

# Streamlit 1.68 deprecates components.html and custom timers are not needed
# for normal dashboard operation. This also removes the browser-side fallback
# scripts that can produce unrelated console noise.
app.components.html = lambda *args, **kwargs: None


app.main()

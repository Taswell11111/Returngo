import requests
from requests.auth import HTTPBasicAuth
import json

# --------------------------
# Config
# --------------------------
STORE_ID = "ea344f50-5af3-4de1-814c-0c45171a2353"
API_USERNAME = "4lQbm0CgLBZQkzIiPnwWnjCQqgEdXsP6mVQ6q7nX24Y="
API_PASSWORD = "70JK3u4z/IxrGdpdSUE4csPfzlg/wgGTcuAgUgbd+j4="

BASE_URL = f"https://storeapi.parcelninja.com/api/v1/stores/{STORE_ID}"

ENDPOINTS = {
    "Parcels": f"{BASE_URL}/parcels?limit=1",
    "Orders": f"{BASE_URL}/orders?limit=1",
    "Shipments": f"{BASE_URL}/shipments?limit=1",
    "Inbounds": f"{BASE_URL}/inbounds?limit=1"
}

# --------------------------
# Fetch function
# --------------------------
def fetch_endpoint(name, url):
    try:
        response = requests.get(url, auth=HTTPBasicAuth(API_USERNAME, API_PASSWORD), timeout=10)
        response.raise_for_status()
        data = response.json()
        # Show top-level keys or first record
        if isinstance(data, list) and data:
            return {name: list(data[0].keys())}
        elif isinstance(data, dict):
            return {name: list(data.keys())}
        else:
            return {name: "No data returned"}
    except requests.exceptions.RequestException as e:
        return {name: f"Error: {str(e)}"}

# --------------------------
# Main
# --------------------------
if __name__ == "__main__":
    result = {}
    for name, url in ENDPOINTS.items():
        result.update(fetch_endpoint(name, url))

    print(json.dumps(result, indent=4))

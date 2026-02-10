import requests
from requests.auth import HTTPBasicAuth
import json

# -----------------------------
# CONFIGURATION
# -----------------------------
API_USERNAME = "4lQbm0CgLBZQkzIiPnwWnjCQqgEdXsP6mVQ6q7nX24Y="
API_PASSWORD = "70JK3u4z/IxrGdpdSUE4csPfzlg/wgGTcuAgUgbd+j4="
STORE_ID = "ea344f50-5af3-4de1-814c-0c45171a2353"

# Endpoints to inspect
ENDPOINTS = {
    "Parcels": f"https://api.parcelninja.co.za/stores/{STORE_ID}/parcels?limit=1",
    "Orders": f"https://api.parcelninja.co.za/stores/{STORE_ID}/orders?limit=1",
    "Shipments": f"https://api.parcelninja.co.za/stores/{STORE_ID}/shipments?limit=1"
}

# Output file
OUTPUT_FILE = "parcelninja_schema.json"

# -----------------------------
# FUNCTION TO BUILD SCHEMA
# -----------------------------
def build_schema(obj):
    """
    Recursively builds a schema dictionary showing key names and data types.
    """
    if isinstance(obj, dict):
        return {k: build_schema(v) for k, v in obj.items()}
    elif isinstance(obj, list) and obj:
        return [build_schema(obj[0])]
    else:
        return type(obj).__name__

# -----------------------------
# FETCH DATA AND BUILD SCHEMAS
# -----------------------------
all_schemas = {}

for name, url in ENDPOINTS.items():
    print(f"Fetching schema for {name}...")
    try:
        response = requests.get(
            url,
            auth=HTTPBasicAuth(API_USERNAME, API_PASSWORD),
            headers={"Content-Type": "application/json"}
        )
        response.raise_for_status()
        data = response.json()

        if isinstance(data, list) and data:
            schema = build_schema(data[0])
        elif isinstance(data, dict):
            schema = build_schema(data)
        else:
            schema = "No data returned or unexpected format."

        all_schemas[name] = schema

    except requests.exceptions.HTTPError as e:
        all_schemas[name] = f"HTTP Error: {e}"
    except Exception as e:
        all_schemas[name] = f"Error: {e}"

# -----------------------------
# WRITE SCHEMA TO JSON FILE
# -----------------------------
with open(OUTPUT_FILE, "w") as f:
    json.dump(all_schemas, f, indent=4)

print(f"\n✅ Schema report saved to '{OUTPUT_FILE}'")

import os
import sys
import requests
import base64
import json
from datetime import datetime

def get_inbound_details(inbound_id):
    """
    Retrieves details for a specific inbound from the ParcelNinja API.
    """
    # --- Configuration ---
    username = os.environ.get("PNJ_Levis_username")
    password = os.environ.get("PNJ_Levis_password")

    if not all([username, password]):
        print("Error: Missing required environment variables (PNJ_Levis_username, PNJ_Levis_password)")
        return

    # --- Authentication ---
    auth_str = f"{username}:{password}"
    encoded_auth_str = base64.b64encode(auth_str.encode('utf-8')).decode('utf-8')

    headers = {
        "Accept": "application/json",
        "Authorization": f"Basic {encoded_auth_str}"
    }

    url = f"https://storeapi.parcelninja.com/api/v1/inbounds/{inbound_id}"

    # --- API Request ---
    try:
        print(f"Requesting details for Inbound ID: {inbound_id}...")
        response = requests.get(url, headers=headers)
        response.raise_for_status()

        print("Request successful!\n")
        inbound_data = response.json()

        # --- Print Key Details ---
        client_id = inbound_data.get('clientId', 'N/A')
        customer = inbound_data.get('deliveryInfo', {}).get('customer', 'N/A')
        create_date_str = inbound_data.get('createDate', '')
        status = inbound_data.get('status', {}).get('description', 'N/A')

        try:
            create_date = datetime.strptime(create_date_str, '%Y%m%d%H%M%S').strftime('%Y-%m-%d %H:%M')
        except (ValueError, TypeError):
            create_date = create_date_str

        print("--- Inbound Summary ---")
        print(f"  Parcelninja ID: {inbound_data.get('id', 'N/A')}")
        print(f"  Client Reference: {client_id}")
        print(f"  Customer:         {customer}")
        print(f"  Status:           {status}")
        print(f"  Created:          {create_date}")
        print("\n--- Items in Inbound ---")

        items = inbound_data.get('items', [])
        if items:
            print(f"{'SKU (itemNo)':<25} {'Name':<50} {'Qty':<5} {'Return Reason'}")
            print("-" * 100)
            for item in items:
                print(f"{item.get('itemNo', 'N/A'):<25} {item.get('name', 'N/A'):<50} {item.get('qty', 'N/A'):<5} {item.get('returnReason', '-')}")
        else:
            print("No items found in this inbound.")

    except requests.exceptions.HTTPError as http_err:
        print(f"HTTP error occurred: {http_err}")
        if http_err.response.status_code == 404:
            print(f"Inbound with ID '{inbound_id}' not found.")
        else:
            print(f"Response body: {http_err.response.text}")
    except Exception as err:
        print(f"An error occurred: {err}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python get_inbound_details.py <inbound_id>")
        sys.exit(1)
    
    get_inbound_details(sys.argv[1])
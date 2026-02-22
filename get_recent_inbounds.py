import os
import requests
import base64
from datetime import datetime, timedelta
import json

def get_recent_inbounds():
    """
    Retrieves the 10 most recently created inbounds from the ParcelNinja API
    from the last 5 days.

    Note: The Parcelninja API for inbounds does not support sorting by "last updated".
    This script sorts by "Date Created" in descending order to get the most
    recently created inbounds.
    """
    # --- Configuration ---
    # It's best practice to load credentials from environment variables
    # or a secure secret management system, not hardcode them.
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

    # --- Parameters ---
    end_date = datetime.now()
    start_date = end_date - timedelta(days=5)

    # Based on the parcelninja.txt documentation for the /inbounds/ endpoint:
    # - col: Sort field
    #     0 = Reference
    #     1 = Supplier
    #     2 = Estimated Arrival Date
    #     3 = Total Items
    #     4 = Date Created (used by this script)
    # - colOrder='desc' sorts in descending order (most recent first)
    params = {
        "startDate": start_date.strftime("%Y%m%d"),
        "endDate": end_date.strftime("%Y%m%d"),
        "pageSize": 10,
        "page": 1,
        "col": 4, # Sort by Date Created
        "colOrder": "desc" # Most recent first
    }

    url = "https://storeapi.parcelninja.com/api/v1/inbounds/"

    # --- API Request ---
    try:
        print(f"Requesting inbounds from {params['startDate']} to {params['endDate']}...")
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)

        print("Request successful! Here are the 10 most recently created inbounds:\n")
        inbounds_data = response.json()

        if "inbounds" in inbounds_data and inbounds_data["inbounds"]:
            print(f"{'ID':<10} {'Client ID':<20} {'Type':<25} {'Supplier/Customer':<20} {'Est. Arrival':<15} {'Status':<30} {'Items'}")
            print("-" * 135)
            for inbound in inbounds_data["inbounds"]:
                inbound_id = inbound.get('id', 'N/A')
                client_id = inbound.get('clientId', 'N/A')
                create_date_str = inbound.get('createDate', '')
                inbound_type = inbound.get('type', {}).get('description', 'N/A')
                supplier = inbound.get('deliveryInfo', {}).get('customer', 'N/A')
                est_arrival_str = inbound.get('deliveryInfo', {}).get('estimatedArrivalDate', '')
                status_desc = inbound.get('status', {}).get('description', 'N/A')
                num_items = inbound.get('numItems', 'N/A')

                # Format date for readability
                try:
                    create_date = datetime.strptime(create_date_str, '%Y%m%d%H%M%S').strftime('%Y-%m-%d %H:%M')
                except (ValueError, TypeError):
                    create_date = create_date_str
                
                # Format est arrival date for readability
                try:
                    est_arrival = datetime.strptime(est_arrival_str, '%Y%m%d%H%M%S').strftime('%Y-%m-%d')
                except (ValueError, TypeError):
                    est_arrival = 'N/A'

                print(
                    f"{inbound_id:<10} {client_id:<20} {inbound_type:<25} "
                    f"{supplier:<20} {est_arrival:<15} {status_desc:<30} {num_items}"
                )
        else:
            print("No inbounds found in the specified date range.")

    except requests.exceptions.HTTPError as http_err:
        print(f"HTTP error occurred: {http_err}")
        print(f"Response body: {response.text}")
    except Exception as err:
        print(f"An error occurred: {err}")

if __name__ == "__main__":
    get_recent_inbounds()
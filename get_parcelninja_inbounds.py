
import os
import requests
import base64
from datetime import datetime, timedelta

def get_inbounds():
    """
    Retrieves inbounds from the ParcelNinja API for the last 3 days.
    """
    username = os.environ.get("PNJ_Levis_username")
    password = os.environ.get("PNJ_Levis_password")
    store_id = os.environ.get("PNJ_Levis_StoreID")

    if not all([username, password, store_id]):
        print("Error: Missing one or more required environment variables (PNJ_Levis_username, PNJ_Levis_password, PNJ_Levis_StoreID)")
        return

    auth_str = f"{username}:{password}"
    encoded_auth_str = base64.b64encode(auth_str.encode('utf-8')).decode('utf-8')

    headers = {
        "Accept": "application/json",
        "Authorization": f"Basic {encoded_auth_str}"
    }

    end_date = datetime.now()
    start_date = end_date - timedelta(days=3)

    params = {
        "startDate": start_date.strftime("%Y%m%d"),
        "endDate": end_date.strftime("%Y%m%d"),
        "pageSize": 100,
        "page": 1
    }

    url = "https://storeapi.parcelninja.com/api/v1/inbounds/"

    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()  # Raise an exception for bad status codes

        print("Request successful!")
        # Writing response to a file
        with open("parcelninja_inbounds.json", "w") as f:
            f.write(response.text)
        print("Response saved to parcelninja_inbounds.json")


    except requests.exceptions.HTTPError as http_err:
        print(f"HTTP error occurred: {http_err}")
        print(f"Response body: {response.text}")
    except Exception as err:
        print(f"An error occurred: {err}")

if __name__ == "__main__":
    get_inbounds()

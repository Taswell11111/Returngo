# Process for Finding Customer Name for a given RMA

This note outlines the process taken to find the customer's name for a given RMA number.

## 1. Initial Search & Hypothesis

*   Started by searching for the RMA number (`10174637`) directly in the project files using `grep_search`.
*   The search yielded no results, leading to the hypothesis that the RMA data is not stored in flat files but likely in a database or accessed via an API.

## 2. Codebase Investigation

*   Examined the project files to understand how RMA data is managed.
*   Identified `levis_web.py` as a key file, revealing that the application is a Streamlit dashboard that interacts with the ReturnGO API.

## 3. API and Data Structure Analysis

*   Analyzed `levis_web.py` to understand the API interaction.
*   Located the `get_rma_by_id` function, which fetches data for a single RMA from `https://api.returngo.ai/rma/{rma_id}`.
*   Found the API credentials (`RETURNGO_API_KEY`) were being loaded from `.streamlit/secrets.toml`.

## 4. Scripting and Execution

*   Created a Python script (`get_customer_name.py`) to perform the following:
    1.  Read the API key.
    2.  Call the ReturnGO API's `get_rma_by_id` endpoint with the specific RMA ID.
    3.  Extract the customer name from the JSON response.

## 5. Iterative Debugging & Refinement

The initial script did not work as expected, requiring a few iterations:

*   **Problem 1: Incorrect JSON Path:** The initial assumption for the customer name's location (`rmaSummary.customer.firstName`) was wrong.
*   **Solution 1:** Modified the script to print the entire raw JSON response from the API to understand its structure.

*   **Problem 2: Incorrect Data Extraction:** After inspecting the JSON, the correct path was identified as `shipments[0].customerAddress.name`. A helper function was not correctly parsing this path with list indices.
*   **Solution 2:** Rewrote the name extraction logic to robustly handle nested dictionaries and lists, ensuring it could correctly navigate to the customer's name.

## 6. Final Result and Cleanup

*   Executed the corrected script, which successfully retrieved the customer's name: **Sizakele Nxumalo**.
*   Deleted the temporary script (`get_customer_name.py`) to clean up the workspace.

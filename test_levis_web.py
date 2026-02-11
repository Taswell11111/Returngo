import pytest
from datetime import datetime, timedelta, timezone, date
from unittest.mock import patch, MagicMock

# As levis_web.py might have global dependencies that run on import (like st.secrets),
# we mock them before importing the functions to be tested.
@pytest.fixture(autouse=True)
def mock_streamlit_dependencies():
    """Mocks Streamlit's global objects like st.secrets and st.cache_data."""
    with patch('streamlit.secrets', new_callable=MagicMock) as mock_secrets, \
         patch('streamlit.cache_data', lambda **kwargs: lambda func: func): # Bypass caching
        
        # Set a dummy API key to prevent errors on import
        mock_secrets.__getitem__.return_value = "mock-api-key"
        yield

# Now we can safely import the functions from your application file
from levis_web import (
    safe_parse_date_iso,
    format_date,
    safe_get,
    compute_days_since,
    get_last_rma_update,
    get_credit_date,
    has_tracking_number_update,
    get_tracking_number_with_indicator
)

# --- Test Data Fixtures ---

@pytest.fixture
def sample_rma_data():
    """Provides a sample RMA JSON data dictionary for testing."""
    return {
        "rmaId": "12345",
        "shipments": [{"trackingNumber": "OPT-111222"}],
        "comments": [
            {
                "datetime": "2024-01-10T10:00:00Z",
                "htmlText": "This is the first comment."
            },
            {
                "datetime": "2024-01-15T15:30:00Z",
                "htmlText": "<strong>This is the most recent comment.</strong> It has some <em>HTML</em>."
            }
        ],
        "transactions": [
            {
                "type": "Refund",
                "status": "success",
                "createdAt": "2024-01-14T12:00:00Z"
            }
        ]
    }

@pytest.fixture
def rma_with_tracking_update():
    """Provides an RMA with a comment indicating a tracking number update."""
    return {
        "rmaId": "67890",
        "shipments": [{"trackingNumber": "OPT-ABCDE"}],
        "comments": [
            {
                "datetime": "2024-02-01T11:00:00Z",
                "htmlText": "The tracking number was updated from OPT-OLD to OPT-ABCDE."
            }
        ]
    }

# --- Unit Tests for Utility Functions ---

@pytest.mark.parametrize("input_str, expected", [
    ("2024-07-29T10:30:00Z", datetime(2024, 7, 29, 10, 30, 0, tzinfo=timezone.utc)),
    ("2024-07-29T10:30:00+02:00", datetime(2024, 7, 29, 8, 30, 0, tzinfo=timezone.utc)),
    ("invalid-date", None),
    (None, None),
    (12345, None)
])
def test_safe_parse_date_iso(input_str, expected):
    """Tests the safe_parse_date_iso function with valid, invalid, and null inputs."""
    if expected:
        assert safe_parse_date_iso(input_str) == expected
    else:
        assert safe_parse_date_iso(input_str) is None

@pytest.mark.parametrize("input_dt, fmt, expected", [
    (datetime(2024, 7, 29, 10, 30), "%Y-%m-%d", "2024-07-29"),
    (datetime(2024, 7, 29, 10, 30), "%H:%M", "10:30"),
    (None, "%Y-%m-%d", "-")
])
def test_format_date(input_dt, fmt, expected):
    """Tests the format_date function."""
    assert format_date(input_dt, fmt) == expected

@pytest.mark.parametrize("path, expected_value, default", [
    ("rmaId", "12345", None),
    ("shipments.0.trackingNumber", "OPT-111222", None),
    ("comments.1.htmlText", "<strong>This is the most recent comment.</strong> It has some <em>HTML</em>.", None),
    ("non.existent.path", "default_val", "default_val"),
    ("shipments.1.trackingNumber", None, None)
])
def test_safe_get(sample_rma_data, path, expected_value, default):
    """Tests the safe_get function for nested dictionary access."""
    assert safe_get(sample_rma_data, path, default) == expected_value

def test_compute_days_since():
    """Tests the compute_days_since function."""
    # Mock the current time to make the test deterministic
    mock_now = datetime(2024, 7, 29, 12, 0, 0, tzinfo=timezone.utc)
    
    with patch('levis_web.datetime') as mock_datetime:
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat.side_effect = datetime.fromisoformat # Keep original for other calls
        
        # Test case 1: 10 days ago
        ten_days_ago = datetime(2024, 7, 19, 12, 0, 0, tzinfo=timezone.utc)
        assert compute_days_since(ten_days_ago) == 10
        
        # Test case 2: Same day
        same_day = datetime(2024, 7, 29, 8, 0, 0, tzinfo=timezone.utc)
        assert compute_days_since(same_day) == 0
        
        # Test case 3: None input
        assert compute_days_since(None) == 0

# --- Unit Tests for Data Enrichment Functions ---

def test_get_last_rma_update(sample_rma_data):
    """Tests that the most recent comment is correctly extracted and formatted."""
    expected_output = "15-01-24 15:30 - This is the most recent comment. It has some HTML."
    assert get_last_rma_update(sample_rma_data) == expected_output

def test_get_last_rma_update_no_comments():
    """Tests the behavior of get_last_rma_update with no comments."""
    assert get_last_rma_update({"comments": []}) == ""
    assert get_last_rma_update({}) == ""

def test_get_credit_date(sample_rma_data):
    """Tests that the credit date is correctly extracted from transactions."""
    expected_date = datetime(2024, 1, 14, 12, 0, 0, tzinfo=timezone.utc)
    assert get_credit_date(sample_rma_data) == expected_date

def test_has_tracking_number_update(rma_with_tracking_update, sample_rma_data):
    """Tests the detection of tracking number update comments."""
    assert has_tracking_number_update(rma_with_tracking_update) is True
    assert has_tracking_number_update(sample_rma_data) is False

def test_get_tracking_number_with_indicator(rma_with_tracking_update, sample_rma_data):
    """Tests that the update indicator is correctly added to the tracking number."""
    # Case 1: Tracking was updated
    assert get_tracking_number_with_indicator(rma_with_tracking_update) == "OPT-ABCDE ↻"
    
    # Case 2: Tracking was not updated
    assert get_tracking_number_with_indicator(sample_rma_data) == "OPT-111222"
    
    # Case 3: No tracking number
    assert get_tracking_number_with_indicator({"shipments": []}) == ""
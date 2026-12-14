"""Render every page of the Streamlit app headlessly (needs the downloaded database)."""
import pytest
from streamlit.testing.v1 import AppTest

from cit.config import DB_PATH

PAGES = ["Overview", "Rates & yield curve", "Credit spreads", "Macro & credit conditions",
         "Credit cycle", "Early warning", "Credit migration", "Stress testing", "Sovereign risk (Asia)",
         "Data quality"]


@pytest.mark.skipif(not DB_PATH.exists(), reason="run scripts/refresh_data.py first")
@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file("app/streamlit_app.py", default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception

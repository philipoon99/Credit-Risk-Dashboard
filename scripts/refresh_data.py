"""Download all FRED series into the local SQLite database and run data-quality checks.

Usage:  python scripts/refresh_data.py
"""
import sys

import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cit.ingest import refresh_all  # noqa: E402
from cit.news_ingest import refresh_news  # noqa: E402
from cit.sovereign_ingest import refresh_sovereign  # noqa: E402

if __name__ == "__main__":
    print("Refreshing FRED series ...")
    dq = refresh_all()
    print("\nRefreshing Asia sovereign indicators (IMF, World Bank, BIS, FRED) ...")
    dq = pd.concat([dq, refresh_sovereign()], ignore_index=True)
    print("\nRefreshing credit news feeds ...")
    refresh_news(verbose=True)
    counts = dq["status"].value_counts().to_dict()
    print(f"\nData-quality checks: {counts}")
    issues = dq[dq["status"] != "PASS"]
    if not issues.empty:
        print(issues[["series_id", "check_name", "status", "detail"]].to_string(index=False))

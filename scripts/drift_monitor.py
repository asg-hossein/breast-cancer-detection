import json
import os
import sys

import numpy as np
import pandas as pd
from evidently.legacy.metric_preset import DataDriftPreset
from evidently.legacy.report import Report
from evidently.legacy.test_suite import TestSuite
from evidently.legacy.tests import TestShareOfDriftedColumns

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from config import DATA_PATH, RESULTS_DIR


def run_drift_monitoring():
    print("=" * 60)
    print("Step 1: Running Evidently Data Drift Check")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    for col in ["id", "diagnosis"]:
        if col in df.columns:
            df = df.drop(col, axis=1)

    # Split into Reference (baseline) and Current (production incoming data)
    reference_data = df.iloc[:400].copy()
    current_data = df.iloc[400:].copy()

    # Simulate realistic Data Drift in imaging features
    np.random.seed(42)
    current_data["radius_mean"] = current_data["radius_mean"] * 1.25
    current_data["texture_mean"] = current_data["texture_mean"] + 4.5
    current_data["area_mean"] = current_data["area_mean"] * 1.30

    # 1. Generate Visual HTML Report
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_data, current_data=current_data)
    report_path = os.path.join(RESULTS_DIR, "evidently_drift_report.html")
    report.save_html(report_path)

    # Extract drifted columns share safely from report dictionary
    report_dict = report.as_dict()
    drift_metrics = report_dict["metrics"][0]["result"]
    drifted_share = drift_metrics.get("share_of_drifted_columns", 0.0)

    # 2. Run Automated Drift Test Suite (Trigger check)
    test_suite = TestSuite(tests=[TestShareOfDriftedColumns(lt=0.2)])
    test_suite.run(reference_data=reference_data, current_data=current_data)
    suite_result = test_suite.as_dict()

    drift_detected = not suite_result["summary"]["all_passed"]

    status = {
        "drift_detected": drift_detected,
        "drifted_columns_share": round(float(drifted_share), 4),
        "threshold": 0.2,
    }

    status_path = os.path.join(RESULTS_DIR, "drift_status.json")
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)

    print(f"HTML Report saved: {report_path}")
    print(f"Drift Detected: {drift_detected} (Drifted Share: {status['drifted_columns_share']})")
    return drift_detected


if __name__ == "__main__":
    run_drift_monitoring()

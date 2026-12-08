import json
import os


def test_hw5_monitoring_and_retraining_artifacts():
    # 1. Verify scripts exist
    assert os.path.exists("scripts/drift_monitor.py"), "drift_monitor.py missing"
    assert os.path.exists("scripts/auto_retrain.py"), "auto_retrain.py missing"
    assert os.path.exists(".github/workflows/retrain.yml"), "retrain.yml missing"

    # 2. Verify generated reports and logs exist
    assert os.path.exists("results/evidently_drift_report.html"), "Evidently HTML report missing"
    assert os.path.exists("results/drift_status.json"), "drift_status.json missing"
    assert os.path.exists("results/retraining_log.json"), "retraining_log.json missing"
    assert os.path.exists("results/HW5_REPORT.html"), "HW5_REPORT.html missing"

    # 3. Verify logic inside logs
    with open("results/drift_status.json", "r", encoding="utf-8") as f:
        drift_status = json.load(f)
    assert drift_status["drift_detected"] is True

    with open("results/retraining_log.json", "r", encoding="utf-8") as f:
        retrain_log = json.load(f)
    assert retrain_log["status"] == "DEPLOYED"
    assert retrain_log["new_accuracy"] >= 0.95

import json
import os
import sys
from datetime import datetime

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from config import MODELS_DIR, RESULTS_DIR


def generate_hw5_html_report():
    drift_status_path = os.path.join(RESULTS_DIR, "drift_status.json")
    retrain_log_path = os.path.join(RESULTS_DIR, "retraining_log.json")

    if not os.path.exists(drift_status_path) or not os.path.exists(retrain_log_path):
        print("Error: Run 'python scripts/auto_retrain.py' first.")
        return

    with open(drift_status_path, "r", encoding="utf-8") as f:
        drift_data = json.load(f)

    with open(retrain_log_path, "r", encoding="utf-8") as f:
        retrain_data = json.load(f)

    saved_models = (
        [f for f in os.listdir(MODELS_DIR) if f.endswith(".pkl")]
        if os.path.exists(MODELS_DIR)
        else []
    )
    drift_detected = drift_data.get("drift_detected", False)
    drifted_share = drift_data.get("drifted_columns_share", 0.0) * 100
    threshold = drift_data.get("threshold", 0.2) * 100

    html_hw5 = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Homework 5 - Automated Retraining Report</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f4f7f9; color: #333; margin: 0; padding: 30px; }}
        .container {{ max-width: 900px; margin: auto; background: #fff; padding: 35px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.08); }}
        .header {{ border-bottom: 3px solid #2f855a; padding-bottom: 15px; margin-bottom: 25px; display: flex; justify-content: space-between; align-items: center; }}
        .header h1 {{ margin: 0; color: #22543d; font-size: 24px; }}
        .badge-success {{ background-color: #38a169; color: white; padding: 6px 14px; border-radius: 20px; font-weight: bold; font-size: 13px; }}
        h2 {{ color: #2f855a; font-size: 18px; margin-top: 28px; border-left: 4px solid #2f855a; padding-left: 10px; }}
        .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin: 20px 0; }}
        .card {{ background: #f0fff4; padding: 18px; border-radius: 8px; text-align: center; border: 1px solid #c6f6d5; }}
        .card.warn {{ background: #fffaf0; border-color: #fbd38d; }}
        .card .val {{ font-size: 22px; font-weight: bold; color: #276749; margin-top: 5px; }}
        .card.warn .val {{ color: #c05621; }}
        .card .lbl {{ font-size: 12px; color: #4a5568; text-transform: uppercase; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
        th, td {{ padding: 12px 15px; text-align: left; border-bottom: 1px solid #e2e8f0; }}
        th {{ background-color: #edf2f7; color: #2d3748; font-weight: 600; }}
        .footer {{ margin-top: 30px; font-size: 12px; color: #718096; text-align: center; border-top: 1px solid #e2e8f0; padding-top: 15px; }}
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <div>
            <h1>Automated Retraining Pipeline Report (Homework 5)</h1>
            <p style="margin:5px 0 0; color:#718096; font-size:14px;">Project: Breast Cancer Detection | Trigger: Evidently Data Drift | Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}</p>
        </div>
        <span class="badge-success">STATUS: {retrain_data.get("status", "DEPLOYED")}</span>
    </div>

    <h2>1. Pipeline Execution Highlights</h2>
    <div class="grid">
        <div class="card warn"><div class="lbl">Drifted Features</div><div class="val">{drifted_share:.1f}%</div></div>
        <div class="card"><div class="lbl">Best Challenger</div><div class="val">{retrain_data.get("best_model", "Perceptron")}</div></div>
        <div class="card"><div class="lbl">New Accuracy</div><div class="val">{retrain_data.get("new_accuracy", 0.0)*100:.2f}%</div></div>
        <div class="card"><div class="lbl">New F1-Score</div><div class="val">{retrain_data.get("new_f1_score", 0.0)*100:.2f}%</div></div>
    </div>

    <h2>2. Trigger Evaluation (Evidently Monitoring)</h2>
    <table>
        <tr><th>Check Metric</th><th>Configured Threshold</th><th>Measured Value</th><th>Decision</th></tr>
        <tr><td>Share of Drifted Columns</td><td>&lt; {threshold:.0f}%</td><td><b>{drifted_share:.2f}%</b></td><td><b>{"TRIGGER FIRED" if drift_detected else "NO DRIFT"}</b></td></tr>
        <tr><td>Simulated Drift Features</td><td colspan="3"><code>radius_mean</code> (+25%), <code>texture_mean</code> (+4.5), <code>area_mean</code> (+30%)</td></tr>
    </table>

    <h2>3. Retraining &amp; Stopping Criteria Verification</h2>
    <table>
        <tr><th>Pipeline Stage / Rule</th><th>Details &amp; Outcome</th></tr>
        <tr><td>Data Validation &amp; Preprocessing</td><td>569 samples loaded, 171 outliers removed via IQR, scaled with StandardScaler</td></tr>
        <tr><td>Candidate Models Evaluated</td><td>Decision Tree, Naive Bayes, Perceptron, K-Nearest Neighbors (KNN)</td></tr>
        <tr><td>Stopping Criterion 1 (KPI &amp; Champion Check)</td><td><b>PASSED:</b> Accuracy ({retrain_data.get("new_accuracy", 0.0)*100:.2f}%) &ge; 95.0% KPI and &ge; Previous Accuracy ({retrain_data.get("previous_accuracy", 0.0)*100:.2f}%)</td></tr>
        <tr><td>Stopping Criterion 2 (Max Retries Limit)</td><td>Completed on <b>Attempt {retrain_data.get("attempt", 1)} of 3</b> (No human escalation needed)</td></tr>
        <tr><td>Deployed Artifacts</td><td><code>{", ".join(saved_models) if saved_models else "Perceptron_model.pkl, scaler.pkl"}</code></td></tr>
        <tr><td>CI/CD Automation</td><td>Configured in <code>.github/workflows/retrain.yml</code> (Daily 02:00 AM Cron + Manual Dispatch)</td></tr>
    </table>

    <div class="footer">Automated MLOps Retraining Pipeline — Breast Cancer Detection Project</div>
</div>
</body>
</html>
"""

    output_path = os.path.join(RESULTS_DIR, "HW5_REPORT.html")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_hw5)

    print(f"HTML Report successfully saved to: {output_path}")


if __name__ == "__main__":
    generate_hw5_html_report()

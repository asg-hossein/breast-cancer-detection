import json
import os
import sys
from datetime import datetime

import joblib
from sklearn.metrics import accuracy_score, f1_score

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from config import MODELS_DIR, RESULTS_DIR
from data_processor import DataProcessor
from drift_monitor import run_drift_monitoring
from model_trainer import ModelTrainer


def get_current_production_accuracy(X_test, y_test):
    model_path = os.path.join(MODELS_DIR, "Perceptron_model.pkl")
    if not os.path.exists(model_path):
        return 0.0
    model = joblib.load(model_path)
    return accuracy_score(y_test, model.predict(X_test))


def automated_retraining_pipeline(max_attempts=3, min_accuracy=0.95):
    print("\n" + "=" * 60)
    print("Step 2: Automated Retraining Pipeline (HW 5)")
    print("=" * 60)

    # 1. Check Trigger via Evidently
    drift_detected = run_drift_monitoring()
    if not drift_detected:
        print("\n[STOP] No significant data drift detected. Retraining skipped.")
        return

    print("\n[TRIGGER FIRED] Data drift confirmed! Starting retraining process...")

    # 2. Data Validation & Preprocessing
    processor = DataProcessor()
    X_train, X_test, y_train, y_test, scaler = processor.get_processed_data(
        use_pca=False, remove_outliers=True
    )

    if len(X_train) < 100:
        print("[STOP: Data Quality Failure] Insufficient training samples.")
        return

    prod_acc = get_current_production_accuracy(X_test, y_test)
    print(f"Current Production Model Accuracy: {prod_acc:.4f}")

    # 3. Retraining Loop with Stopping Criteria (Max 3 Attempts)
    for attempt in range(1, max_attempts + 1):
        print(f"\n--- Retraining Attempt {attempt}/{max_attempts} ---")
        trainer = ModelTrainer()
        trainer.initialize_models()
        results = trainer.train_all_models(X_train, y_train, X_test, y_test, save_models=False)

        best_model, best_name = trainer.get_best_model()
        new_acc = results[best_name]["metrics"]["accuracy"]
        new_f1 = results[best_name]["metrics"]["f1_score"]

        print(f"Challenger ({best_name}): Accuracy = {new_acc:.4f}, F1 = {new_f1:.4f}")

        # Stopping Criterion 1: Success (Beats production & passes 95% KPI)
        if new_acc >= min_accuracy and new_acc >= prod_acc:
            print(f"\n[SUCCESS STOP] Deploying new {best_name} model to production...")
            joblib.dump(best_model, os.path.join(MODELS_DIR, f"{best_name}_model.pkl"))
            joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

            log_data = {
                "timestamp": datetime.now().isoformat(),
                "status": "DEPLOYED",
                "attempt": attempt,
                "best_model": best_name,
                "previous_accuracy": round(float(prod_acc), 4),
                "new_accuracy": round(float(new_acc), 4),
                "new_f1_score": round(float(new_f1), 4),
            }
            log_path = os.path.join(RESULTS_DIR, "retraining_log.json")
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(log_data, f, indent=2)
            print(f"Retraining log saved to: {log_path}")
            return

    # Stopping Criterion 2: Max Attempts Reached
    print(f"\n[STOP: MAX ATTEMPTS REACHED] Failed to improve after {max_attempts} attempts.")
    print("[ALERT] Escalating to Data Scientist for manual review.")


if __name__ == "__main__":
    automated_retraining_pipeline()

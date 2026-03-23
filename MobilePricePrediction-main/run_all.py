"""
Mobile Price Prediction - Master Script
========================================
Runs all regression and classification models and prints a consolidated comparison.
"""

import subprocess
import sys
import os

# Set working directory to project root
os.chdir(os.path.dirname(os.path.abspath(__file__)))

PYTHON = sys.executable

# Define all model scripts
regression_models = [
    ("Linear Regression", os.path.join("Regression Models", "linear_regression.py")),
    ("KNN Regressor", os.path.join("Regression Models", "knn.py")),
    ("Decision Tree Regressor", os.path.join("Regression Models", "decision_tree.py")),
    ("Random Forest Regressor", os.path.join("Regression Models", "random_forest.py")),
    ("SVR (Support Vector)", os.path.join("Regression Models", "svr.py")),
]

classification_models = [
    ("Logistic Regression", os.path.join("Classification Models", "logistic_regression.py")),
    ("KNN Classifier", os.path.join("Classification Models", "knn.py")),
    ("Decision Tree Classifier", os.path.join("Classification Models", "decision_tree.py")),
    ("Random Forest Classifier", os.path.join("Classification Models", "random_forest.py")),
    ("SVM Classifier", os.path.join("Classification Models", "svm.py")),
]

def run_script(name, path):
    """Run a Python script and capture its output."""
    print(f"\n{'='*60}")
    print(f"  Running: {name}")
    print(f"  File: {path}")
    print(f"{'='*60}")
    try:
        result = subprocess.run(
            [PYTHON, path],
            capture_output=True,
            text=True,
            timeout=120
        )
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(f"[WARNINGS/ERRORS]:\n{result.stderr}")
        if result.returncode != 0:
            print(f"[FAILED] Exit code: {result.returncode}")
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print(f"[TIMEOUT] Script took too long to execute.")
        return False
    except Exception as e:
        print(f"[ERROR] {e}")
        return False

def main():
    print("╔" + "═"*58 + "╗")
    print("║" + " MOBILE PRICE PREDICTION - ALL MODELS ".center(58) + "║")
    print("╚" + "═"*58 + "╝")

    # --- Regression Models ---
    print("\n\n" + "▓"*60)
    print("  REGRESSION MODELS")
    print("▓"*60)

    reg_results = []
    for name, path in regression_models:
        success = run_script(name, path)
        reg_results.append((name, success))

    # --- Classification Models ---
    print("\n\n" + "▓"*60)
    print("  CLASSIFICATION MODELS")
    print("▓"*60)

    cls_results = []
    for name, path in classification_models:
        success = run_script(name, path)
        cls_results.append((name, success))

    # --- Summary ---
    print("\n\n" + "╔" + "═"*58 + "╗")
    print("║" + " EXECUTION SUMMARY ".center(58) + "║")
    print("╠" + "═"*58 + "╣")

    print("║" + " Regression Models:".ljust(58) + "║")
    for name, success in reg_results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print("║" + f"   {name}: {status}".ljust(58) + "║")

    print("║" + "".ljust(58) + "║")
    print("║" + " Classification Models:".ljust(58) + "║")
    for name, success in cls_results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print("║" + f"   {name}: {status}".ljust(58) + "║")

    print("╚" + "═"*58 + "╝")

    total = len(reg_results) + len(cls_results)
    passed = sum(1 for _, s in reg_results + cls_results if s)
    print(f"\nTotal: {passed}/{total} models executed successfully.")

if __name__ == "__main__":
    main()

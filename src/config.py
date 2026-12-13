"""Cấu hình chung: đường dẫn, tham số chia dữ liệu và tham số mô hình."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "CC GENERAL.csv"
PROCESSED_DIR = ROOT / "data" / "processed"    
MODELS_DIR = ROOT / "models"                   
RESULTS_DIR = ROOT / "results"
PREPROCESSING_RESULTS = RESULTS_DIR / "preprocessing"
KMEANS_RESULTS = RESULTS_DIR / "k_mean"
GMM_RESULTS = RESULTS_DIR / "gmm"
COMPARISON_RESULTS = RESULTS_DIR / "comparison"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
PREPROCESSING_INFO = PROCESSED_DIR / "preprocessing_info.json"
KMEANS_SELECTION = KMEANS_RESULTS / "best_k.json"
KMEANS_MODEL = MODELS_DIR / "kmeans.joblib"
GMM_SELECTION = GMM_RESULTS / "gmm_config.json"
GMM_MODEL = MODELS_DIR / "gmm.joblib"
RANDOM_STATE = 42
TEST_SIZE = 0.2
KMEANS_K_MIN, KMEANS_K_MAX = 4, 10
KMEANS_SCAN_MIN = 2
MIN_CLUSTER_SHARE = 0.05
GMM_K_MIN, GMM_K_MAX = 2, 15
COVARIANCE_TYPES = ("full", "tied", "diag", "spherical")
GMM_N_COMPONENTS = None
GMM_COVARIANCE_RULE = "silhouette"
GMM_REFERENCE_COVARIANCE = "full"
BOOTSTRAP_RUNS = 200
SILHOUETTE_SAMPLE = 3000
BOUNDARY_CONFIDENCE = 0.6
STABILITY_RUNS = 20
STABILITY_FRACTION = 0.8

# In dữ liệu trung gian sau từng bước (src/debug.py).
# Tắt: đặt False, hoặc chạy với biến môi trường CS_VERBOSE=0.
VERBOSE = os.environ.get("CS_VERBOSE", "1") != "0"
PRINT_ROWS = 5  # số dòng đầu in ra cho mỗi bảng/mảng

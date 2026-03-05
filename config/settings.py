"""
AutoInsight AI — Global Settings  v3.1
"""

# ── App metadata ───────────────────────────────────────────────────────────────
APP_TITLE    = "AutoInsight AI"
APP_SUBTITLE = "Automated Data Analysis & Model Recommendation"
APP_ICON     = "🔬"
APP_VERSION  = "3.1"

# ── File limits ────────────────────────────────────────────────────────────────
MAX_FILE_SIZE_MB    = 50
MAX_ROWS_WARNING    = 100_000   # warn user about slow performance above this

# ── Preprocessing ──────────────────────────────────────────────────────────────
SCALER_TYPE             = "standard"   # default: standard | minmax | robust
MAX_MISSING_PCT         = 50.0         # drop column if missing > this %
OUTLIER_IQR_FACTOR      = 1.5          # IQR multiplier for outlier capping
MAX_ONEHOT_CARDINALITY  = 20           # one-hot encode only if unique values ≤ this

# ── Model training ─────────────────────────────────────────────────────────────
TEST_SIZE       = 0.20
RANDOM_STATE    = 42
CV_FOLDS        = 5
N_ITER_SEARCH   = 10    # RandomizedSearchCV iterations

# ── AI / Gemini ────────────────────────────────────────────────────────────────
GEMINI_MODEL    = "gemini-2.0-flash"
MAX_TOKENS      = 1000

# ── EDA ────────────────────────────────────────────────────────────────────────
EDA_MAX_DIST_COLS       = 12   # max columns for distribution chart
EDA_MAX_SCATTER_COLS    = 9    # max columns for feature-vs-target
EDA_MULTICOLLINEARITY_THRESH = 0.85

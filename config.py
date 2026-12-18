"""Configurazione centrale della pipeline di segmentazione clienti SaaS B2B.

Raccoglie percorsi, parametri del generatore sintetico, feature, iperparametri di
K-Means e impostazioni del server FastAPI. Generatore, pipeline, API, dashboard e
test importano i valori da qui e lavorano quindi con gli stessi parametri.
"""

from pathlib import Path

# Percorsi

# Ricavo la radice dalla posizione di questo file: i percorsi restano validi
# da qualunque cartella venga lanciato il comando.
BASE_DIR: Path = Path(__file__).resolve().parent

DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
REPORT_DIR: Path = BASE_DIR / "report"
FIGURES_DIR: Path = REPORT_DIR / "figures"

# File di input e output

# ground_truth.csv serve solo alla diagnostica: la pipeline di clustering non lo legge.
CUSTOMERS_RAW_PATH: Path = DATA_DIR / "customers_raw.csv"
CUSTOMERS_CLEANED_PATH: Path = DATA_DIR / "customers_cleaned.csv"
GROUND_TRUTH_PATH: Path = DATA_DIR / "ground_truth.csv"
SEGMENTED_CUSTOMERS_PATH: Path = MODELS_DIR / "segmented_customers.csv"

SCALER_PATH: Path = MODELS_DIR / "scaler.joblib"
KMEANS_MODEL_PATH: Path = MODELS_DIR / "kmeans_model.joblib"
CLUSTERING_METRICS_PATH: Path = MODELS_DIR / "clustering_metrics.json"

# Generazione dei dati e riproducibilità

# Un solo seed per generatore, K-Means e test: con lo stesso seed si ottengono
# gli stessi dati e lo stesso modello.
SEED: int = 42

N_CUSTOMERS: int = 500

# recency e tenure_days si contano da questa data e non da oggi, per cui la
# pipeline dà gli stessi risultati in qualunque giorno venga eseguita.
DATA_RIFERIMENTO: str = "2026-12-01"

# Quote nominali di valori mancanti e di anomalie negative da iniettare nel
# dataset grezzo. Le quote effettive sono riportate in generate_data.py.
MISSING_RATE: float = 0.025
OUTLIER_RATE: float = 0.01

# Quota massima di campi mancanti per record. Il dataset grezzo ha 10 colonne,
# quindi basta un solo campo vuoto (10%) per scartare il record.
MISSING_DROP_THRESHOLD: float = 0.05

# Percentile del winsorizing. Al momento nessun modulo legge questa costante:
# data_preprocess.py usa 0.99 direttamente, solo con fit=True e più di 10 record.
OUTLIER_PERCENTILE: int = 99

# 30 nomi fittizi da cui il generatore estrae a caso (nessun dato personale reale).
NOME_CUSTOMERS: list[str] = [
    "Marco Ferretti",
    "Elena Conti",
    "Luca Moretti",
    "Giulia Rinaldi",
    "Davide Sartori",
    "Chiara Bellini",
    "Matteo Lombardo",
    "Sara Pellegrini",
    "Andrea Galli",
    "Valentina De Luca",
    "Simone Marchetti",
    "Francesca Villa",
    "Alessandro Fontana",
    "Martina Caruso",
    "Federico Barbieri",
    "Beatrice Santoro",
    "Lorenzo Cattaneo",
    "Alice Mariani",
    "Gabriele Leone",
    "Giorgia Longo",
    "Riccardo Testa",
    "Camilla Pagano",
    "Tommaso Monti",
    "Noemi Vitale",
    "Edoardo Parisi",
    "Sofia Farina",
    "Nicola Rizzi",
    "Silvia Orlando",
    "Pietro Silvestri",
    "Laura Messina",
]

# Profili latenti simulati dal generatore. Li usa solo generate_data.py per
# costruire dati e ground truth: il clustering non li conosce.
SAAS_PROFILES: list[str] = [
    "Early Adopters",
    "Regular Users",
    "At-Risk",
    "Churned",
]

# Etichette assegnate ai cluster dopo l'ordinamento per attività
# (vedi order_clusters_to_segments in src/clustering.py).
SEGMENT_LABELS: list[str] = ["S1", "S2", "S3", "S4"]

# Descrizioni estese dei segmenti. Al momento nessun modulo usa questa costante:
# le descrizioni mostrate da API e dashboard le genera build_segment_descriptions
# in src/clustering.py.
SEGMENT_DESCRIPTIONS: dict[str, str] = {
    "S1": "S1 — Champions / Clienti Fedeli",
    "S2": "S2 — Engaged / Clienti Regolari",
    "S3": "S3 — At-Risk / Clienti a Rischio",
    "S4": "S4 — Lost / Clienti Persi",
}

# Feature

# Le cinque feature quantitative usate da scaler e K-Means. L'ordine conta:
# lo scaler e il modello salvati si aspettano le colonne in questa sequenza.
FEATURE_COLS: list[str] = [
    "age",
    "tenure_days",
    "total_spent",
    "recency",
    "frequency",
]

# Colonne categoriche: vengono solo imputate con la moda e non entrano nel clustering.
CATEGORICAL_COLS: list[str] = [
    "piano_abbonamento",
    "zona",
]

# K-Means

# Valori di K valutati con gomito e Silhouette, da 2 a 8 compresi.
K_RANGE: range = range(2, 9)

# K del modello finale. È fissato qui: il gomito calcolato in clustering.py
# serve da controllo e viene salvato a parte come elbow_k.
K_SELECTED: int = 4

# Stessi parametri per ogni fit: valutazione di K, modello finale e prova di stabilità.
KMEANS_MAX_ITER: int = 200
KMEANS_TOL: float = 1e-4
N_INIT: int = 10

# Server API

# API_TIMEOUT_SECONDS vale per ogni richiesta (middleware di src/api.py);
# MAX_BATCH_RECORDS è il numero massimo di record accettati da POST /api/predict.
API_HOST: str = "127.0.0.1"
API_PORT: int = 8000
API_TIMEOUT_SECONDS: float = 120.0
MAX_BATCH_RECORDS: int = 500


def ensure_directories() -> None:
    """Crea le cartelle di output che non esistono ancora."""
    for directory in (DATA_DIR, MODELS_DIR, REPORT_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)



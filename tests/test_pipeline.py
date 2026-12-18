"""Test della pipeline di segmentazione clienti SaaS B2B.

Coprono generazione dei dati, pulizia e standardizzazione, scelta di K, clustering,
churn_risk e gli endpoint FastAPI (health, training, upload CSV, metriche, predizione).
Alcuni test addestrano la pipeline sui percorsi reali e riscrivono i file in data/,
models/ e report/figures/. Per tornare ai file versionati: git checkout -- data models report.
"""

from __future__ import annotations

import asyncio
from datetime import date
import hashlib
from pathlib import Path
import io
import json

import httpx
import numpy as np
import pandas as pd
import pytest

from config import (
    CLUSTERING_METRICS_PATH,
    CUSTOMERS_CLEANED_PATH,
    CUSTOMERS_RAW_PATH,
    DATA_RIFERIMENTO,
    GROUND_TRUTH_PATH,
    KMEANS_MODEL_PATH,
    SCALER_PATH,
)
from src.api import app
from src.clustering import (
    calculate_model_stability,
    evaluate_k_candidates,
    find_elbow_k,
    order_clusters_to_segments,
    compute_normalized_churn_risk,
    predict_customer_records,
    run_clustering_pipeline,
)
from src.data_preprocess import (
    clean_and_scale_features,
    compute_summary_statistics,
    drop_high_missing_records,
)
from src.generate_data import generate_datasets


@pytest.fixture(scope="session", autouse=True)
def setup_test_data_and_model():
    """Genera i dati e addestra il modello solo se mancano.

    In quel caso genera un dataset ridotto di 100 clienti.
    """
    if not Path(CUSTOMERS_RAW_PATH).exists() or not Path(GROUND_TRUTH_PATH).exists():
        df_raw, df_gt = generate_datasets(seed=42, n_customers=100)
        Path(CUSTOMERS_RAW_PATH).parent.mkdir(parents=True, exist_ok=True)
        df_raw.to_csv(CUSTOMERS_RAW_PATH, index=False)
        df_gt.to_csv(GROUND_TRUTH_PATH, index=False)

    if not Path(KMEANS_MODEL_PATH).exists() or not Path(CLUSTERING_METRICS_PATH).exists():
        run_clustering_pipeline(raw_data_path=CUSTOMERS_RAW_PATH, k_selected=4, seed=42)


# Test unitari: src/data_preprocess.py


def test_drop_high_missing_records():
    df = pd.DataFrame(
        {
            "age": [30, np.nan, 40],
            "tenure_days": [100, np.nan, 200],
            "total_spent": [500.0, np.nan, 800.0],
            "recency": [10, np.nan, 20],
            "frequency": [5, np.nan, 10],
        }
    )
    df_filtered = drop_high_missing_records(df, threshold=0.05)
    assert len(df_filtered) == 2


def test_drop_high_missing_records_empty():
    df_empty = pd.DataFrame()
    res = drop_high_missing_records(df_empty)
    assert res.empty


def test_clean_and_scale_features_fit_and_transform():
    df = pd.DataFrame(
        {
            "age": [25, 45, 35, -5, 150],
            "tenure_days": [10, 200, 100, 50, 300],
            "total_spent": [100.0, 1500.0, 500.0, 200.0, 3000.0],
            "recency": [5, 20, 10, 15, 30],
            "frequency": [2, 10, 5, 3, 15],
            "signup_date": ["2026-11-20", "2026-05-15", "2026-08-10", "2026-10-01", "2026-01-01"],
            "piano_abbonamento": ["Starter", "Professional", "Enterprise", None, "Starter"],
            "zona": ["Nord", "Centro", None, "Sud", "Nord"],
            "nome_cognome": ["Mario Rossi", None, "Luigi Verdi", "Anna Neri", "Paolo Gialli"],
        }
    )
    df_clean = clean_and_scale_features(df, fit=True)
    assert not df_clean.empty
    assert "age_scaled" in df_clean.columns
    assert "total_spent_scaled" in df_clean.columns
    assert (df_clean["age"] >= 18).all()
    assert (df_clean["age"] <= 100).all()

    df_transformed = clean_and_scale_features(df.head(2), fit=False)
    assert len(df_transformed) == 2
    assert "frequency_scaled" in df_transformed.columns


def test_clean_and_scale_features_errors():
    with pytest.raises(ValueError):
        clean_and_scale_features(pd.DataFrame())

    with pytest.raises(FileNotFoundError):
        clean_and_scale_features(
            pd.DataFrame({
                "age": [30],
                "tenure_days": [100],
                "total_spent": [500],
                "recency": [10],
                "frequency": [5]
            }),
            fit=False,
            scaler_path=Path("non_existent_scaler.joblib")
        )


def test_compute_summary_statistics():
    df = pd.DataFrame(
        {
            "age": [25, 35, 45],
            "total_spent": [100.0, 300.0, 500.0],
            "empty_col": [np.nan, np.nan, np.nan],
        }
    )
    stats = compute_summary_statistics(df)
    assert "age" in stats
    assert stats["age"]["mean"] == 35.0
    assert stats["age"]["range"] == 20.0
    assert stats["empty_col"]["mean"] == 0.0


# Test unitari: src/generate_data.py


def test_generate_datasets_shape_and_profiles():
    """Verifica che il generatore produca 500 righe e i quattro profili latenti attesi."""
    df_raw, df_gt = generate_datasets(seed=42, n_customers=500)

    assert len(df_raw) == 500
    assert len(df_gt) == 500
    assert "customer_id" in df_raw.columns
    assert "profilo_reale" in df_gt.columns

    profiles = df_gt["profilo_reale"].unique()
    assert len(profiles) == 4
    expected_profiles = {"Early Adopters", "Regular Users", "At-Risk", "Churned"}
    assert set(profiles) == expected_profiles


def test_generate_datasets_temporal_coherence():
    """Verifica che tenure_days sia maggiore o uguale a recency.

    Le anomalie negative (~1%) possono violare la regola, quindi si tollera fino al 2%
    di righe incoerenti. Sulle righe senza valori negativi la regola vale sempre.
    """
    df_raw, _ = generate_datasets(seed=42, n_customers=500)

    # I NaN non si possono confrontare: li escludo.
    df_valid = df_raw.dropna(subset=["tenure_days", "recency"])

    coherent_rows = (df_valid["tenure_days"] >= df_valid["recency"]).sum()
    total_valid_rows = len(df_valid)
    coherence_rate = coherent_rows / total_valid_rows

    assert coherence_rate >= 0.98, f"Coerenza temporale: {coherence_rate:.1%} < 98%"

    # Senza valori negativi la regola non ammette eccezioni.
    df_non_negative = df_valid[(df_valid["recency"] >= 0) & (df_valid["tenure_days"] >= 0)]
    assert (df_non_negative["tenure_days"] >= df_non_negative["recency"]).all()


def test_generate_datasets_noise_injection():
    """Verifica le quote di valori mancanti e negativi sulle cinque feature numeriche.

    Intervalli accettati: 1,5–4% per i valori mancanti, 0,2–2% per i negativi.
    """
    df_raw, _ = generate_datasets(seed=42, n_customers=500, missing_rate=0.025, outlier_rate=0.01)

    feature_cols = ["age", "tenure_days", "total_spent", "recency", "frequency"]
    total_cells = len(df_raw) * len(feature_cols)
    missing_count = df_raw[feature_cols].isna().sum().sum()
    missing_rate_actual = missing_count / total_cells

    assert 0.015 <= missing_rate_actual <= 0.04, f"Missing rate {missing_rate_actual:.2%} fuori range"

    negative_count = 0
    for col in feature_cols:
        negative_count += (df_raw[col] < 0).sum()

    negative_rate_actual = negative_count / total_cells

    assert 0.002 <= negative_rate_actual <= 0.02, f"Negative rate {negative_rate_actual:.2%} fuori range"


# Test unitari: src/clustering.py


def test_find_elbow_k():
    k_evals = [
        {"k": 2, "inertia": 1000.0, "silhouette_score": 0.45},
        {"k": 3, "inertia": 600.0, "silhouette_score": 0.52},
        {"k": 4, "inertia": 400.0, "silhouette_score": 0.58},
        {"k": 5, "inertia": 350.0, "silhouette_score": 0.50},
    ]
    elbow = find_elbow_k(k_evals)
    assert elbow in [3, 4]

    assert find_elbow_k([{"k": 2, "inertia": 100.0, "silhouette_score": 0.5}]) == 2


def test_evaluate_k_candidates_and_stability():
    X_dummy = np.random.RandomState(42).rand(50, 4)
    candidates = evaluate_k_candidates(X_dummy, k_range=range(2, 5), seed=42)
    assert len(candidates) == 3
    assert candidates[0]["k"] == 2

    labels = np.zeros(50, dtype=int)
    labels[25:] = 1
    ari = calculate_model_stability(X_dummy, base_labels=labels, k=2, base_seed=42)
    assert isinstance(ari, float)


def test_order_clusters_to_segments_and_risk():
    df_clean = pd.DataFrame(
        {
            "age_scaled": [0.1, -0.2, 0.3, -0.4],
            "tenure_days_scaled": [-0.5, 0.5, 0.0, 1.0],
            "total_spent_scaled": [1.0, -0.5, 0.2, -1.0],
            "recency_scaled": [-1.0, 1.2, 0.1, 1.5],
            "frequency_scaled": [1.5, -0.5, 0.0, -1.2],
        }
    )
    labels = np.array([0, 1, 2, 3])
    mapping = order_clusters_to_segments(df_clean, labels)
    assert len(mapping) == 4
    assert set(mapping.values()) == {"S1", "S2", "S3", "S4"}

    X_scaled = df_clean[["age_scaled", "tenure_days_scaled", "total_spent_scaled", "recency_scaled", "frequency_scaled"]].to_numpy()
    centroid = X_scaled[2]
    risks, max_d = compute_normalized_churn_risk(X_scaled, centroid, max_distance=5.0)
    assert len(risks) == 4
    assert (risks >= 0.0).all() and (risks <= 1.0).all()


def test_diagnostic_ground_truth():
    """Verifica che ground_truth.csv, se presente, abbia customer_id, profilo_reale e almeno una riga."""
    gt_path = Path(GROUND_TRUTH_PATH)
    if gt_path.exists():
        df_gt = pd.read_csv(gt_path)
        assert "customer_id" in df_gt.columns
        assert "profilo_reale" in df_gt.columns
        assert len(df_gt) > 0


# Test delle API: src/api.py
#
# httpx chiama l'app ASGI in memoria tramite ASGITransport, senza avviare uvicorn.


def test_api_health():
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            response = await ac.get("/api/health")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "ok"
            assert "k_selected" in data
    asyncio.run(run())


def test_api_train_and_metrics():
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            resp_train = await ac.post("/api/train")
            assert resp_train.status_code == 200
            train_data = resp_train.json()
            assert train_data["status"] == "ok"

            resp_metrics = await ac.get("/api/metrics")
            assert resp_metrics.status_code == 200
            metrics_data = resp_metrics.json()
            assert "silhouette_score" in metrics_data
    asyncio.run(run())


def test_api_customers_upload_and_query():
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            raw_csv = Path(CUSTOMERS_RAW_PATH)
            if not raw_csv.exists():
                df_r, _ = generate_datasets(seed=42, n_customers=50)
                df_r.to_csv(raw_csv, index=False)

            with open(raw_csv, "rb") as f:
                files = {"file": ("customers_raw.csv", f, "text/csv")}
                resp_upload = await ac.post("/api/customers", files=files)
                assert resp_upload.status_code == 200
                up_data = resp_upload.json()
                assert up_data["status"] == "ok"

            resp_get = await ac.get("/api/customers?segmento=S1&zona=Nord")
            assert resp_get.status_code == 200
            get_data = resp_get.json()
            assert "customers" in get_data
    asyncio.run(run())


def test_api_predict_single_and_batch():
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            payload = [
                {
                    "age": 35,
                    "tenure_days": 120,
                    "total_spent": 850.5,
                    "signup_date": "2026-08-01",
                    "recency": 10,
                    "frequency": 15,
                    "nome_cognome": "Test Utente",
                    "piano_abbonamento": "Professional",
                    "zona": "Nord",
                }
            ]
            resp_pred = await ac.post("/api/predict", json=payload)
            assert resp_pred.status_code == 200
            pred_data = resp_pred.json()
            assert pred_data["n_records"] == 1
            assert len(pred_data["predictions"]) == 1

            large_payload = payload * 501
            resp_large = await ac.post("/api/predict", json=large_payload)
            assert resp_large.status_code == 400
    asyncio.run(run())


def test_ground_truth_controlled_make_blobs():
    """Verifica gomito e K-Means su dati con struttura nota.

    Con quattro gruppi ben separati in 5 dimensioni (make_blobs) il gomito deve cadere
    a K=4 e K-Means deve ritrovare i gruppi: Silhouette > 0,65 e ARI > 0,95.
    """
    from sklearn.datasets import make_blobs
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    from config import K_RANGE, KMEANS_MAX_ITER, KMEANS_TOL, N_INIT, SEED
    from src.clustering import evaluate_k_candidates, find_elbow_k

    X, y = make_blobs(
        n_samples=400,
        centers=4,
        n_features=5,
        cluster_std=0.6,
        random_state=42
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k_evals = evaluate_k_candidates(X_scaled, k_range=K_RANGE, seed=SEED)
    elbow_k = find_elbow_k(k_evals)

    if elbow_k != 4:
        pytest.fail(f"elbow_k != 4 (ottenuto {elbow_k}). k_evals: {k_evals}")

    assert elbow_k == 4

    kmeans = KMeans(
        n_clusters=elbow_k,
        init="k-means++",
        max_iter=KMEANS_MAX_ITER,
        tol=KMEANS_TOL,
        n_init=N_INIT,
        random_state=SEED
    )
    labels = kmeans.fit_predict(X_scaled)

    sil_score = silhouette_score(X_scaled, labels)
    ari_score = adjusted_rand_score(y, labels)

    print(f"k_evals: {k_evals}")
    print(f"elbow_k: {elbow_k}")
    print(f"sil_score: {sil_score}")
    print(f"ari_score: {ari_score}")

    assert sil_score > 0.65
    assert ari_score > 0.95


@pytest.mark.asyncio
async def test_api_customers_upload_only_numeric_columns(monkeypatch, tmp_path):
    """Verifica che un CSV con le sole cinque colonne numeriche venga accettato."""
    # L'upload esegue un training completo: tutti i percorsi vanno in tmp_path per non
    # toccare i file del progetto. Oltre a config vanno patchati src.api e src.clustering,
    # che hanno già importato i percorsi con "from config import ...".
    import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path / "report")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "report" / "figures")
    monkeypatch.setattr(config, "CUSTOMERS_RAW_PATH", tmp_path / "data" / "customers_raw.csv")
    monkeypatch.setattr(config, "CUSTOMERS_CLEANED_PATH", tmp_path / "data" / "customers_cleaned.csv")
    monkeypatch.setattr(config, "GROUND_TRUTH_PATH", tmp_path / "data" / "ground_truth.csv")
    monkeypatch.setattr(config, "SEGMENTED_CUSTOMERS_PATH", tmp_path / "models" / "segmented_customers.csv")
    monkeypatch.setattr(config, "SCALER_PATH", tmp_path / "models" / "scaler.joblib")
    monkeypatch.setattr(config, "KMEANS_MODEL_PATH", tmp_path / "models" / "kmeans_model.joblib")
    monkeypatch.setattr(config, "CLUSTERING_METRICS_PATH", tmp_path / "models" / "clustering_metrics.json")

    import src.api
    import src.clustering
    monkeypatch.setattr(src.api, "CUSTOMERS_RAW_PATH", tmp_path / "data" / "customers_raw.csv")
    monkeypatch.setattr(src.api, "CUSTOMERS_CLEANED_PATH", tmp_path / "data" / "customers_cleaned.csv")
    monkeypatch.setattr(src.api, "SEGMENTED_CUSTOMERS_PATH", tmp_path / "models" / "segmented_customers.csv")

    monkeypatch.setattr(src.clustering, "CUSTOMERS_RAW_PATH", tmp_path / "data" / "customers_raw.csv")
    monkeypatch.setattr(src.clustering, "CUSTOMERS_CLEANED_PATH", tmp_path / "data" / "customers_cleaned.csv")
    monkeypatch.setattr(src.clustering, "SEGMENTED_CUSTOMERS_PATH", tmp_path / "models" / "segmented_customers.csv")
    monkeypatch.setattr(src.clustering, "SCALER_PATH", tmp_path / "models" / "scaler.joblib")
    monkeypatch.setattr(src.clustering, "KMEANS_MODEL_PATH", tmp_path / "models" / "kmeans_model.joblib")
    monkeypatch.setattr(src.clustering, "CLUSTERING_METRICS_PATH", tmp_path / "models" / "clustering_metrics.json")
    monkeypatch.setattr(src.clustering, "FIGURES_DIR", tmp_path / "report" / "figures")

    rows = ["age,tenure_days,total_spent,recency,frequency"]
    rng = np.random.default_rng(42)
    for i in range(30):
        rows.append(f"{rng.integers(20,60)},{rng.integers(50,300)},{rng.uniform(100,2000):.2f},{rng.integers(1,50)},{rng.integers(1,20)}")
    csv_content = "\n".join(rows)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        files = {"file": ("numeric_only.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
        response = await client.post("/api/customers", files=files)
        assert response.status_code == 200, f"Atteso 200, ottenuto {response.status_code}: {response.text}"
        data = response.json()
        assert data["status"] == "ok"


@pytest.mark.asyncio
async def test_api_get_customers_limit_and_validation():
    """Verifica che limit tronchi i risultati e che valori minori di 1 diano 422."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post("/api/train")

        resp = await client.get("/api/customers?limit=5")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] <= 5
        assert len(data["customers"]) <= 5

        resp_zero = await client.get("/api/customers?limit=0")
        assert resp_zero.status_code == 422

        resp_neg = await client.get("/api/customers?limit=-1")
        assert resp_neg.status_code == 422


# Date incoerenti: API e preprocessing


def test_date_incoerenti_rifiuto_e_correzione(tmp_path):
    """Verifica che l'API rifiuti con 422 date e durate incoerenti e che il preprocessing le corregga."""

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            base_payload = {
                "age": 35,
                "tenure_days": 120,
                "total_spent": 850.5,
                "signup_date": "2026-08-01",
                "recency": 10,
                "frequency": 15,
            }

            # a1) signup_date successiva a DATA_RIFERIMENTO (2026-12-01): 422
            future_payload = {**base_payload, "signup_date": "2026-12-02"}
            resp_future = await ac.post("/api/predict", json=[future_payload])
            assert resp_future.status_code == 422

            # a2) tenure_days minore di recency: 422
            incoherent_payload = {
                **base_payload,
                "signup_date": None,
                "tenure_days": 5,
                "recency": 10,
            }
            resp_incoherent = await ac.post("/api/predict", json=[incoherent_payload])
            assert resp_incoherent.status_code == 422

    asyncio.run(run())

    # b) il preprocessing porta tenure_days al valore di recency quando è minore
    df = pd.DataFrame(
        {
            "age": [30, 40, 50],
            "tenure_days": [5, 100, 200],
            "total_spent": [500.0, 800.0, 1200.0],
            "recency": [20, 30, 40],
            "frequency": [5, 8, 12],
            "signup_date": ["2026-11-20", "2026-05-15", "2026-01-01"],
        }
    )
    df_clean = clean_and_scale_features(
        df,
        fit=True,
        data_riferimento=DATA_RIFERIMENTO,
        scaler_path=tmp_path / "scaler_date_incoerenti.joblib",
    )
    assert df_clean.loc[0, "tenure_days"] == 20
    assert (df_clean["tenure_days"] >= df_clean["recency"]).all()


@pytest.mark.asyncio
async def test_api_customers_upload_reject_too_few_rows():
    """Verifica che un CSV con meno di 20 righe valide venga rifiutato con 422.

    customers_raw.csv deve restare com'era e il training successivo deve funzionare.
    """
    # Copia del file, da confrontare dopo l'upload
    original_raw_backup = None
    if Path(CUSTOMERS_RAW_PATH).exists():
        original_raw_backup = Path(CUSTOMERS_RAW_PATH).read_bytes()

    # 3 righe valide: meno di K_SELECTED (4) e di MIN_VALID_ROWS (20)
    csv_tiny = """age,tenure_days,total_spent,recency,frequency
30,100,500.0,10,5
35,200,1000.0,20,10
40,150,750.0,15,8
"""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("tiny.csv", io.BytesIO(csv_tiny.encode("utf-8")), "text/csv")}
        response = await client.post("/api/customers", files=files)

        assert response.status_code == 422, f"Atteso 422, ottenuto {response.status_code}: {response.text}"
        assert "righe valide" in response.text.lower() or "minimo" in response.text.lower()

        # customers_raw.csv non deve essere stato sovrascritto
        if original_raw_backup is not None:
            current_raw = Path(CUSTOMERS_RAW_PATH).read_bytes()
            assert current_raw == original_raw_backup, "customers_raw.csv è stato modificato nonostante l'errore!"

        # Il rifiuto non deve lasciare uno stato a metà: il training funziona ancora
        train_response = await client.post("/api/train")
        assert train_response.status_code == 200, f"POST /api/train fallito dopo rifiuto CSV: {train_response.text}"


@pytest.mark.asyncio
async def test_api_customers_upload_reject_high_missing_records():
    """Verifica il 422 per un CSV in cui solo 5 righe superano il filtro del 5%.

    customers_raw.csv deve restare identico (confronto byte per byte e SHA-256) e il
    training successivo deve funzionare.
    """
    original_raw_backup = None
    original_sha256 = None
    if Path(CUSTOMERS_RAW_PATH).exists():
        original_raw_backup = Path(CUSTOMERS_RAW_PATH).read_bytes()
        original_sha256 = hashlib.sha256(original_raw_backup).hexdigest()

    # 25 righe: 5 complete e 20 con 2 NaN su 5 colonne (40%, sopra la soglia del 5%)
    rows = ["age,tenure_days,total_spent,recency,frequency"]
    for i in range(5):
        rows.append(f"{30+i},{100+i*10},{500.0+i*100},{10+i},{5+i}")
    for i in range(20):
        rows.append(f",,{600.0+i*10},{10+i},{5+i}")

    csv_high_missing = "\n".join(rows)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("high_missing.csv", io.BytesIO(csv_high_missing.encode("utf-8")), "text/csv")}
        response = await client.post("/api/customers", files=files)

        # Dopo drop_high_missing_records restano 5 righe valide, meno delle 20 richieste
        assert response.status_code == 422, f"Atteso 422, ottenuto {response.status_code}: {response.text}"
        assert "righe valide" in response.text.lower() or "minimo" in response.text.lower()

        if original_raw_backup is not None:
            current_raw = Path(CUSTOMERS_RAW_PATH).read_bytes()
            assert current_raw == original_raw_backup, "customers_raw.csv è stato modificato nonostante l'errore!"
            assert hashlib.sha256(current_raw).hexdigest() == original_sha256

        train_response = await client.post("/api/train")
        assert train_response.status_code == 200, f"POST /api/train fallito: {train_response.text}"


@pytest.mark.asyncio
async def test_api_customers_upload_reject_empty_or_unreadable_csv():
    """Verifica il 422 per un CSV vuoto, uno con la sola intestazione e uno senza colonne obbligatorie.

    In nessuno dei tre casi customers_raw.csv deve cambiare.
    """
    original_sha256 = None
    if Path(CUSTOMERS_RAW_PATH).exists():
        original_sha256 = hashlib.sha256(Path(CUSTOMERS_RAW_PATH).read_bytes()).hexdigest()

    invalid_payloads = [
        ("empty.csv", b""),
        ("header_only.csv", b"age,tenure_days,total_spent,recency,frequency\n"),
        ("missing_cols.csv", b"age,total_spent\n30,500.0\n"),
    ]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for fname, payload in invalid_payloads:
            files = {"file": (fname, io.BytesIO(payload), "text/csv")}
            response = await client.post("/api/customers", files=files)
            assert response.status_code == 422, f"{fname}: atteso 422, ottenuto {response.status_code}: {response.text}"

        if original_sha256 is not None:
            current_sha256 = hashlib.sha256(Path(CUSTOMERS_RAW_PATH).read_bytes()).hexdigest()
            assert current_sha256 == original_sha256

        train_response = await client.post("/api/train")
        assert train_response.status_code == 200


@pytest.mark.asyncio
async def test_api_customers_upload_optional_nan_not_masked(monkeypatch, tmp_path):
    """Verifica che POST /api/customers non riempia i NaN delle colonne opzionali presenti nel CSV.

    Le righe con un campo opzionale vuoto devono essere scartate dal filtro del 5%.
    """
    # Percorsi in tmp_path, come in test_api_customers_upload_only_numeric_columns.
    import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path / "report")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "report" / "figures")
    monkeypatch.setattr(config, "CUSTOMERS_RAW_PATH", tmp_path / "data" / "customers_raw.csv")
    monkeypatch.setattr(config, "CUSTOMERS_CLEANED_PATH", tmp_path / "data" / "customers_cleaned.csv")
    monkeypatch.setattr(config, "GROUND_TRUTH_PATH", tmp_path / "data" / "ground_truth.csv")
    monkeypatch.setattr(config, "SEGMENTED_CUSTOMERS_PATH", tmp_path / "models" / "segmented_customers.csv")
    monkeypatch.setattr(config, "SCALER_PATH", tmp_path / "models" / "scaler.joblib")
    monkeypatch.setattr(config, "KMEANS_MODEL_PATH", tmp_path / "models" / "kmeans_model.joblib")
    monkeypatch.setattr(config, "CLUSTERING_METRICS_PATH", tmp_path / "models" / "clustering_metrics.json")

    import src.api
    import src.clustering
    monkeypatch.setattr(src.api, "CUSTOMERS_RAW_PATH", tmp_path / "data" / "customers_raw.csv")
    monkeypatch.setattr(src.api, "CUSTOMERS_CLEANED_PATH", tmp_path / "data" / "customers_cleaned.csv")
    monkeypatch.setattr(src.api, "SEGMENTED_CUSTOMERS_PATH", tmp_path / "models" / "segmented_customers.csv")

    monkeypatch.setattr(src.clustering, "CUSTOMERS_RAW_PATH", tmp_path / "data" / "customers_raw.csv")
    monkeypatch.setattr(src.clustering, "CUSTOMERS_CLEANED_PATH", tmp_path / "data" / "customers_cleaned.csv")
    monkeypatch.setattr(src.clustering, "SEGMENTED_CUSTOMERS_PATH", tmp_path / "models" / "segmented_customers.csv")
    monkeypatch.setattr(src.clustering, "SCALER_PATH", tmp_path / "models" / "scaler.joblib")
    monkeypatch.setattr(src.clustering, "KMEANS_MODEL_PATH", tmp_path / "models" / "kmeans_model.joblib")
    monkeypatch.setattr(src.clustering, "CLUSTERING_METRICS_PATH", tmp_path / "models" / "clustering_metrics.json")
    monkeypatch.setattr(src.clustering, "FIGURES_DIR", tmp_path / "report" / "figures")

    # CSV con 25 righe: 23 complete, 1 con piano_abbonamento vuoto, 1 con zona vuota
    rows = ["age,tenure_days,total_spent,recency,frequency,signup_date,piano_abbonamento,zona,nome_cognome,customer_id"]
    for i in range(23):
        rows.append(f"{30+i},{100+i*5},{500.0+i*20},{10+i},{5+i},2026-08-{1+i:02d},Professional,Nord,Cliente{i},CUST_{i:04d}")

    # Riga 23: piano_abbonamento vuoto, 1 NaN su 10 colonne (10%): va scartata
    rows.append("53,215,960.0,33,28,2026-08-24,,Nord,Cliente23,CUST_0023")

    # Riga 24: zona vuota, stesso caso
    rows.append("54,220,980.0,34,29,2026-08-25,Professional,,Cliente24,CUST_0024")

    csv_optional_nan = "\n".join(rows)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("optional_nan.csv", io.BytesIO(csv_optional_nan.encode("utf-8")), "text/csv")}
        response = await client.post("/api/customers", files=files)

        assert response.status_code == 200, f"Atteso 200, ottenuto {response.status_code}: {response.text}"
        data = response.json()
        assert data["total_received"] == 25
        assert data["total_retained"] == 23, f"Atteso 23 righe valide, ottenuto {data['total_retained']}"


@pytest.mark.asyncio
async def test_api_customers_upload_partial_missing_customer_id_no_duplicates(monkeypatch, tmp_path):
    """Verifica che i customer_id mancanti vengano generati senza duplicare quelli esistenti."""
    # Percorsi in tmp_path, come in test_api_customers_upload_only_numeric_columns.
    import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path / "report")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "report" / "figures")
    monkeypatch.setattr(config, "CUSTOMERS_RAW_PATH", tmp_path / "data" / "customers_raw.csv")
    monkeypatch.setattr(config, "CUSTOMERS_CLEANED_PATH", tmp_path / "data" / "customers_cleaned.csv")
    monkeypatch.setattr(config, "GROUND_TRUTH_PATH", tmp_path / "data" / "ground_truth.csv")
    monkeypatch.setattr(config, "SEGMENTED_CUSTOMERS_PATH", tmp_path / "models" / "segmented_customers.csv")
    monkeypatch.setattr(config, "SCALER_PATH", tmp_path / "models" / "scaler.joblib")
    monkeypatch.setattr(config, "KMEANS_MODEL_PATH", tmp_path / "models" / "kmeans_model.joblib")
    monkeypatch.setattr(config, "CLUSTERING_METRICS_PATH", tmp_path / "models" / "clustering_metrics.json")

    import src.api
    import src.clustering
    monkeypatch.setattr(src.api, "CUSTOMERS_RAW_PATH", tmp_path / "data" / "customers_raw.csv")
    monkeypatch.setattr(src.api, "CUSTOMERS_CLEANED_PATH", tmp_path / "data" / "customers_cleaned.csv")
    monkeypatch.setattr(src.api, "SEGMENTED_CUSTOMERS_PATH", tmp_path / "models" / "segmented_customers.csv")

    monkeypatch.setattr(src.clustering, "CUSTOMERS_RAW_PATH", tmp_path / "data" / "customers_raw.csv")
    monkeypatch.setattr(src.clustering, "CUSTOMERS_CLEANED_PATH", tmp_path / "data" / "customers_cleaned.csv")
    monkeypatch.setattr(src.clustering, "SEGMENTED_CUSTOMERS_PATH", tmp_path / "models" / "segmented_customers.csv")
    monkeypatch.setattr(src.clustering, "SCALER_PATH", tmp_path / "models" / "scaler.joblib")
    monkeypatch.setattr(src.clustering, "KMEANS_MODEL_PATH", tmp_path / "models" / "kmeans_model.joblib")
    monkeypatch.setattr(src.clustering, "CLUSTERING_METRICS_PATH", tmp_path / "models" / "clustering_metrics.json")
    monkeypatch.setattr(src.clustering, "FIGURES_DIR", tmp_path / "report" / "figures")

    # CSV con 25 righe: 23 con customer_id esistente, 2 con customer_id vuoto
    # Con 10 colonne extra (extra_01..extra_10) le colonne sono 20: un customer_id vuoto
    # vale il 5%, non supera la soglia e la riga resta nel dataset.
    rows = ["customer_id,age,tenure_days,total_spent,recency,frequency,signup_date,piano_abbonamento,zona,nome_cognome," +
            ",".join([f"extra_{i:02d}" for i in range(1, 11)])]

    for i in range(23):
        extra_vals = ",".join([f"val{i}_{j}" for j in range(1, 11)])
        rows.append(f"CUST_{i+1:04d},{30+i},{100+i*5},{500.0+i*20},{10+i},{5+i},2026-08-{1+i:02d},Professional,Nord,Cliente{i},{extra_vals}")

    # Righe 23 e 24 con customer_id vuoto
    for i in range(23, 25):
        extra_vals = ",".join([f"val{i}_{j}" for j in range(1, 11)])
        rows.append(f",{30+i},{100+i*5},{500.0+i*20},{10+i},{5+i},2026-08-{1+i:02d},Professional,Nord,Cliente{i},{extra_vals}")

    csv_partial_id = "\n".join(rows)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("partial_id.csv", io.BytesIO(csv_partial_id.encode("utf-8")), "text/csv")}
        response = await client.post("/api/customers", files=files)

        assert response.status_code == 200, f"Atteso 200, ottenuto {response.status_code}: {response.text}"

        # CSV scritto dall'upload in tmp_path
        saved_csv = pd.read_csv(tmp_path / "data" / "customers_raw.csv")
        assert saved_csv["customer_id"].is_unique, "customer_id contiene duplicati!"
        assert saved_csv["customer_id"].notna().all(), "customer_id contiene valori nulli!"
        assert "CUST_0024" in saved_csv["customer_id"].values
        assert "CUST_0025" in saved_csv["customer_id"].values


@pytest.mark.asyncio
async def test_api_customers_upload_reject_non_numeric_values():
    """Verifica che un valore non numerico ("abc") o infinito ("inf") in una colonna obbligatoria dia 422."""
    import hashlib

    # Impronta SHA-256 del file prima degli upload
    original_sha256 = None
    if Path(CUSTOMERS_RAW_PATH).exists():
        original_sha256 = hashlib.sha256(Path(CUSTOMERS_RAW_PATH).read_bytes()).hexdigest()

    # Test 1: total_spent con valore non numerico "abc"
    rows1 = ["age,tenure_days,total_spent,recency,frequency"]
    for i in range(24):
        rows1.append(f"{30+i},{100+i*10},{500.0+i*20},{10+i},{5+i}")
    rows1.append("54,340,abc,34,29")  # total_spent non numerico
    csv_non_numeric = "\n".join(rows1)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("non_numeric.csv", io.BytesIO(csv_non_numeric.encode("utf-8")), "text/csv")}
        response = await client.post("/api/customers", files=files)

        assert response.status_code == 422, f"Atteso 422, ottenuto {response.status_code}: {response.text}"
        assert "total_spent" in response.text.lower()

        # customers_raw.csv non deve essere cambiato
        if original_sha256 is not None:
            current_sha256 = hashlib.sha256(Path(CUSTOMERS_RAW_PATH).read_bytes()).hexdigest()
            assert current_sha256 == original_sha256, "customers_raw.csv modificato dopo errore non numerico!"

    # Test 2: age con valore infinito "inf"
    rows2 = ["age,tenure_days,total_spent,recency,frequency"]
    for i in range(24):
        rows2.append(f"{30+i},{100+i*10},{500.0+i*20},{10+i},{5+i}")
    rows2.append("inf,340,980.0,34,29")  # age infinito
    csv_inf = "\n".join(rows2)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        files = {"file": ("inf_value.csv", io.BytesIO(csv_inf.encode("utf-8")), "text/csv")}
        response = await client.post("/api/customers", files=files)

        assert response.status_code == 422, f"Atteso 422, ottenuto {response.status_code}: {response.text}"
        assert "age" in response.text.lower()

        # customers_raw.csv non deve essere cambiato
        if original_sha256 is not None:
            current_sha256 = hashlib.sha256(Path(CUSTOMERS_RAW_PATH).read_bytes()).hexdigest()
            assert current_sha256 == original_sha256, "customers_raw.csv modificato dopo errore infinito!"


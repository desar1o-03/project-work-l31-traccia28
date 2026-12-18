"""API REST in FastAPI per la segmentazione clienti SaaS B2B.

Gli endpoint sono `async def`. Training, predizione e lettura di
segmented_customers.csv in GET /api/customers girano in un thread separato con
`asyncio.to_thread`: sono operazioni sincrone di pandas e scikit-learn e, eseguite
direttamente, bloccherebbero l'event loop e tutte le altre richieste; lettura e
scrittura del CSV caricato con POST /api/customers restano nell'event loop.
Un middleware interrompe le richieste che superano i 120 secondi e Pydantic valida
i record inviati a /api/predict.
"""

from __future__ import annotations

import asyncio
from datetime import date
import io
import json
from pathlib import Path
import sys
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    API_HOST,
    API_PORT,
    API_TIMEOUT_SECONDS,
    CLUSTERING_METRICS_PATH,
    CUSTOMERS_CLEANED_PATH,
    CUSTOMERS_RAW_PATH,
    DATA_RIFERIMENTO,
    K_RANGE,
    K_SELECTED,
    KMEANS_MODEL_PATH,
    MAX_BATCH_RECORDS,
    MISSING_DROP_THRESHOLD,
    SCALER_PATH,
    SEGMENTED_CUSTOMERS_PATH,
)
from src.clustering import (  # noqa: E402
    predict_customer_records,
    run_clustering_pipeline,
)
from src.data_preprocess import (  # noqa: E402
    clean_and_scale_features,
    compute_summary_statistics,
    drop_high_missing_records,
)

app = FastAPI(
    title="API Segmentazione Clienti SaaS B2B",
    version="2.0.0",
    description="API RESTful asincrona per clustering K-Means, predizione S1-S4 e rischio churn.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def timeout_middleware(request: Request, call_next):
    """Risponde con 504 alle richieste che superano API_TIMEOUT_SECONDS (120 s)."""
    try:
        return await asyncio.wait_for(call_next(request), timeout=API_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content={"detail": f"La richiesta ha superato il timeout di {API_TIMEOUT_SECONDS} s."},
        )

class CustomerRecord(BaseModel):
    """Record cliente inviato a POST /api/predict (da 1 a 500 per richiesta).

    Le cinque feature quantitative (`age`, `tenure_days`, `total_spent`, `recency`,
    `frequency`) sono tutte obbligatorie: StandardScaler e K-Means sono addestrati su
    queste cinque dimensioni e un valore mancante verrebbe sostituito dalla mediana del
    batch o da un valore di ripiego, e la predizione non descriverebbe più il cliente
    reale. Nome, piano e zona hanno un valore di default perché il modello non li usa.
    """

    age: int = Field(..., ge=18, le=100)
    tenure_days: int = Field(..., ge=0)
    total_spent: float = Field(..., ge=0.0)
    signup_date: date | None = Field(default=None)
    recency: float = Field(..., ge=0.0, description="Giorni dall'ultima interazione (obbligatorio per il modello a 5 dimensioni)")
    frequency: float = Field(..., ge=0.0, description="Numero di transazioni nelle ultime 12 settimane (obbligatorio per il modello a 5 dimensioni)")
    nome_cognome: str | None = Field(default="Cliente Sintetico")
    piano_abbonamento: str | None = Field(default="Starter")
    zona: str | None = Field(default="Nord")

    @model_validator(mode="after")
    def validate_temporal_coherence(self) -> CustomerRecord:
        """Controlla che signup_date, tenure_days e recency siano coerenti tra loro."""
        ref_date = date.fromisoformat(DATA_RIFERIMENTO)
        if self.signup_date is not None:
            if self.signup_date > ref_date:
                raise ValueError(f"signup_date non può essere successiva alla data di riferimento {DATA_RIFERIMENTO}.")
            calc_tenure = (ref_date - self.signup_date).days

            # La tenure ricavata da signup_date e quella dichiarata possono differire al massimo di 7 giorni.
            if self.tenure_days is not None:
                tolerance = 7
                if abs(self.tenure_days - calc_tenure) > tolerance:
                    raise ValueError(
                        f"signup_date corrisponde a {calc_tenure} giorni di anzianità, "
                        f"ma tenure_days vale {self.tenure_days}: lo scarto supera i {tolerance} giorni ammessi."
                    )
            else:
                self.tenure_days = calc_tenure

        if self.tenure_days < self.recency:
            raise ValueError(
                "tenure_days deve essere maggiore o uguale a recency: "
                "un cliente non può essere inattivo da più tempo di quanto sia iscritto."
            )
        return self


class SinglePredictionResult(BaseModel):
    cluster_id: int
    segmento: str
    churn_risk: float
    rischio_churn: str


class PredictBatchResponse(BaseModel):
    predictions: list[SinglePredictionResult]
    silhouette_score: float | None
    n_records: int

@app.get("/api/health", summary="Verifica dello stato del servizio")
async def health_check() -> dict[str, Any]:
    model_ready = Path(KMEANS_MODEL_PATH).exists() and Path(SCALER_PATH).exists()
    return {
        "status": "ok",
        "k_selected": K_SELECTED,
        "data_riferimento": DATA_RIFERIMENTO,
        "model_ready": model_ready,
    }


@app.get("/api/metrics", summary="Consultazione metriche")
async def get_metrics() -> dict[str, Any]:
    metrics_path = Path(CLUSTERING_METRICS_PATH)
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Metriche non ancora disponibili: eseguire prima POST /api/train.")
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/customers", summary="Interrogazione clienti segmentati")
async def get_customers(
    segmento: str | None = Query(default=None),
    zona: str | None = Query(default=None),
    rischio_churn: str | None = Query(default=None),
    piano_abbonamento: str | None = Query(default=None),
    limit: int | None = Query(default=None, ge=1),
) -> dict[str, Any]:
    csv_path = Path(SEGMENTED_CUSTOMERS_PATH)
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Dataset segmentato non ancora disponibile: eseguire prima POST /api/train.")

    def _read_and_filter():
        df = pd.read_csv(csv_path)
        if segmento is not None:
            df = df[df["segmento"].astype(str).str.upper() == segmento.strip().upper()]
        if zona is not None:
            df = df[df["zona"].astype(str).str.lower() == zona.strip().lower()]
        if rischio_churn is not None:
            df = df[df["rischio_churn"].astype(str).str.lower() == rischio_churn.strip().lower()]
        if piano_abbonamento is not None:
            df = df[df["piano_abbonamento"].astype(str).str.lower() == piano_abbonamento.strip().lower()]
        if limit is not None:
            df = df.head(limit)
        return df

    # Lettura e filtri sono sincroni (pandas): li eseguo in un thread per non bloccare l'event loop.
    df = await asyncio.to_thread(_read_and_filter)
    # NaN non è un valore JSON valido: lo converto in None, che diventa null nella risposta.
    df_json = df.where(pd.notna(df), None)
    records = df_json.to_dict(orient="records")
    return {"total": len(records), "customers": records}


@app.post("/api/customers", summary="Upload CSV clienti")
async def upload_customers_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    content = await file.read()
    try:
        df_uploaded = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Il file caricato non è un CSV leggibile ({exc}). customers_raw.csv non è stato modificato.",
        ) from exc

    if df_uploaded.empty:
        raise HTTPException(
            status_code=422,
            detail="Il CSV caricato non contiene righe di dati. customers_raw.csv non è stato modificato.",
        )

    # Tutti i controlli avvengono prima di scrivere su disco: un CSV rifiutato
    # lascia customers_raw.csv com'era.
    required_cols = {"age", "tenure_days", "total_spent", "recency", "frequency"}
    missing_cols = required_cols - set(df_uploaded.columns)
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Nel CSV mancano le colonne obbligatorie {', '.join(sorted(missing_cols))}. "
                   f"customers_raw.csv non è stato modificato."
        )

    # Un valore come "abc" o "inf" in una feature obbligatoria fa rifiutare l'intero CSV.
    # Convertirlo in NaN lo farebbe sparire in silenzio insieme alla sua riga.
    df_work = df_uploaded.copy()
    invalid_numeric_cols = []

    for col in sorted(required_cols):
        raw_col = df_work[col]
        is_blank = raw_col.isna() | (raw_col.astype(str).str.strip() == "")
        parsed = pd.to_numeric(raw_col, errors="coerce")
        non_numeric_mask = (~is_blank) & parsed.isna()
        non_finite_mask = (~is_blank) & parsed.notna() & (~np.isfinite(parsed.astype(float)))

        if non_numeric_mask.any() or non_finite_mask.any():
            invalid_numeric_cols.append(col)
        else:
            df_work[col] = parsed

    if invalid_numeric_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Le colonne obbligatorie {', '.join(invalid_numeric_cols)} contengono valori non numerici o infiniti. "
                   f"customers_raw.csv non è stato modificato."
        )

    # Applico lo stesso filtro del 5% della pipeline e controllo che restino abbastanza
    # righe per K-Means. MIN_VALID_ROWS è il massimo tra K_SELECTED, il K più alto
    # valutato (8) e 20, quindi vale 20.
    surviving_mask = df_work.isna().mean(axis=1) <= MISSING_DROP_THRESHOLD
    df_filtered_memory = await asyncio.to_thread(drop_high_missing_records, df_work)

    MIN_VALID_ROWS = max(K_SELECTED, max(K_RANGE), 20)
    df_no_nan = df_filtered_memory[list(required_cols)].dropna()
    if len(df_no_nan) < MIN_VALID_ROWS:
        raise HTTPException(
            status_code=422,
            detail=f"Dopo lo scarto dei record con più del 5% di campi mancanti restano {len(df_no_nan)} righe valide "
                   f"(senza NaN nelle feature obbligatorie). Ne servono almeno {MIN_VALID_ROWS} "
                   f"per il clustering con K={K_SELECTED}. customers_raw.csv non è stato modificato."
        )

    # I default riempiono solo le colonne opzionali assenti. Le celle vuote delle colonne
    # presenti (tranne customer_id, gestito sotto) restano NaN; la pipeline scarta la
    # riga se i campi mancanti superano il 5% delle colonne (con 10 colonne basta un
    # campo vuoto).
    df_to_save = df_work.copy()

    if "piano_abbonamento" not in df_to_save.columns:
        df_to_save["piano_abbonamento"] = "Starter"

    if "zona" not in df_to_save.columns:
        df_to_save["zona"] = "Nord"

    if "nome_cognome" not in df_to_save.columns:
        df_to_save["nome_cognome"] = "Cliente Sintetico"

    # Se manca la colonna customer_id la creo per tutte le righe; altrimenti genero gli
    # ID mancanti solo per le righe che superano il filtro, saltando i codici CUST_xxxx
    # già presenti.
    if "customer_id" not in df_to_save.columns:
        df_to_save.insert(0, "customer_id", [f"CUST_{i:04d}" for i in range(1, len(df_to_save) + 1)])
    else:
        raw_ids = df_to_save["customer_id"]
        missing_id_mask = (raw_ids.isna() | (raw_ids.astype(str).str.strip() == "")) & surviving_mask

        if missing_id_mask.any():
            existing_ids = {
                str(v).strip()
                for v in raw_ids
                if pd.notna(v) and str(v).strip() != ""
            }

            generated_ids = []
            counter = 1
            for _ in range(int(missing_id_mask.sum())):
                while f"CUST_{counter:04d}" in existing_ids:
                    counter += 1
                new_id = f"CUST_{counter:04d}"
                generated_ids.append(new_id)
                existing_ids.add(new_id)
                counter += 1

            df_to_save["customer_id"] = df_to_save["customer_id"].astype(object)
            df_to_save.loc[missing_id_mask, "customer_id"] = generated_ids

    # run_clustering_pipeline legge il CSV da disco, quindi va scritto prima del training.
    # Tengo in memoria i byte del file originale e li riscrivo se il training fallisce:
    # un upload che rompe la pipeline non deve lasciare il progetto senza un dataset valido.
    original_raw_backup = None
    if Path(CUSTOMERS_RAW_PATH).exists():
        original_raw_backup = Path(CUSTOMERS_RAW_PATH).read_bytes()

    Path(CUSTOMERS_RAW_PATH).parent.mkdir(parents=True, exist_ok=True)
    try:
        df_to_save.to_csv(CUSTOMERS_RAW_PATH, index=False)
        metrics = await asyncio.to_thread(run_clustering_pipeline, CUSTOMERS_RAW_PATH)
    except Exception as exc:
        if original_raw_backup is not None:
            Path(CUSTOMERS_RAW_PATH).write_bytes(original_raw_backup)
        raise HTTPException(status_code=500, detail=f"Errore durante il riaddestramento della pipeline: {exc}") from exc

    summary_stats = metrics.get("summary_statistics", {})

    return {
        "status": "ok",
        "filename": file.filename,
        "total_received": len(df_uploaded),
        "total_retained": metrics.get("n_samples", 0),
        "summary_statistics": summary_stats,
        "data_paths": {
            "customers_raw": str(CUSTOMERS_RAW_PATH),
            "customers_cleaned": str(CUSTOMERS_CLEANED_PATH),
            "segmented_customers": str(SEGMENTED_CUSTOMERS_PATH),
        },
    }


@app.post("/api/predict", response_model=PredictBatchResponse, summary="Predizione batch")
async def predict_customers_batch(payload: list[CustomerRecord]) -> PredictBatchResponse:
    if not payload:
        raise HTTPException(status_code=400, detail="Il payload è vuoto: serve almeno un record.")
    if len(payload) > MAX_BATCH_RECORDS:
        raise HTTPException(status_code=400, detail=f"Troppi record: il limite per richiesta è {MAX_BATCH_RECORDS}.")

    records_dict = [record.model_dump(mode="json") for record in payload]
    try:
        result = await asyncio.to_thread(predict_customer_records, records_dict)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PredictBatchResponse(
        predictions=[SinglePredictionResult(**p) for p in result["predictions"]],
        silhouette_score=result["silhouette_score"],
        n_records=result["n_records"],
    )


@app.post("/api/train", summary="Riaddestramento pipeline")
async def train_pipeline() -> dict[str, Any]:
    try:
        metrics = await asyncio.to_thread(run_clustering_pipeline)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "status": "ok",
        "n_samples": metrics["n_samples"],
        "optimal_k": {
            "elbow_k": metrics["elbow_k"],
            "k_selected": metrics["k_selected"],
        },
        "silhouette_score": metrics["silhouette_score"],
        "inertia": metrics["inertia"],
        "stability_ari_mean": metrics["stability_ari_mean"],
        "segment_descriptions": metrics["segment_descriptions"],
    }


if __name__ == "__main__":
    uvicorn.run("src.api:app", host=API_HOST, port=API_PORT, timeout_keep_alive=120, reload=False)



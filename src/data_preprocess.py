"""Pulizia, imputazione e standardizzazione dei dati clienti SaaS B2B.

- `drop_high_missing_records` scarta i record con più del 5% di campi mancanti;
- `clean_and_scale_features` corregge i valori fuori dominio, limita gli outlier (solo
  in addestramento), imputa i mancanti con mediana o moda prima dello scaling e
  standardizza le feature con `StandardScaler`;
- `compute_summary_statistics` calcola `mean`, `std`, `min`, `max` e `range` delle
  colonne numeriche.
"""

from __future__ import annotations

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    CATEGORICAL_COLS,
    DATA_RIFERIMENTO,
    FEATURE_COLS,
    MISSING_DROP_THRESHOLD,
    SCALER_PATH,
    ensure_directories,
)

# Valori di ripiego per quando una colonna è vuota in tutto il batch e la mediana non
# esiste, per esempio un batch di un solo record con un campo mancante.
_DEFAULT_NUMERIC_FALLBACK: dict[str, float] = {
    "age": 38.0,
    "tenure_days": 180.0,
    "total_spent": 500.0,
    "recency": 30.0,
    "frequency": 5.0,
}


def drop_high_missing_records(
    df: pd.DataFrame,
    threshold: float = MISSING_DROP_THRESHOLD,
) -> pd.DataFrame:
    """Scarta i record con una quota di campi mancanti superiore a `threshold` (default 5%).

    La quota si calcola su tutte le colonne del DataFrame: con le 10 colonne del dataset
    grezzo basta un campo vuoto per superare la soglia.
    """
    if df.empty:
        return df.copy()
    missing_ratios = df.isna().mean(axis=1)
    df_filtered = df.loc[missing_ratios <= threshold].copy()
    return df_filtered.reset_index(drop=True)


def clean_and_scale_features(
    df: pd.DataFrame,
    fit: bool = True,
    scaler: StandardScaler | None = None,
    data_riferimento: str = DATA_RIFERIMENTO,
    scaler_path: Path = SCALER_PATH,
) -> pd.DataFrame:
    """Pulisce i record, imputa i valori mancanti e standardizza `FEATURE_COLS`.

    Con `fit=True` (addestramento) limita gli outlier superiori al 99° percentile,
    addestra un nuovo `StandardScaler` e lo salva in `scaler_path`. Con `fit=False`
    (predizione) lascia gli outlier come sono e usa lo scaler passato o quello salvato,
    per cui i nuovi record vengono trasformati con i parametri del training.
    L'imputazione (mediana per le feature numeriche, moda per le categoriche) avviene
    prima dello scaling per evitare data leakage.

    Restituisce il DataFrame con le colonne originali e le colonne `<col>_scaled`.
    """
    if df.empty:
        raise ValueError("Impossibile eseguire il preprocessing su un DataFrame vuoto.")

    df_clean = df.copy()
    ref_ts = pd.Timestamp(data_riferimento)

    # 1. Conversione in numero. Valori negativi ed età fuori da 18-100 diventano NaN
    # e vengono imputati più avanti.
    for col in FEATURE_COLS:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
            df_clean.loc[df_clean[col] < 0, col] = np.nan
        else:
            df_clean[col] = np.nan

    df_clean.loc[(df_clean["age"] < 18) | (df_clean["age"] > 100), "age"] = np.nan

    # 2. Se tenure_days manca ma c'è signup_date, la ricavo dalla data.
    if "signup_date" in df_clean.columns:
        parsed_dates = pd.to_datetime(df_clean["signup_date"], errors="coerce")
        days_from_date = (ref_ts - parsed_dates).dt.days.astype(float)
        days_from_date = days_from_date.where(days_from_date >= 0, np.nan)
        df_clean["tenure_days"] = df_clean["tenure_days"].fillna(days_from_date)

    # 3. Winsorizing al 99° percentile, solo in addestramento e con più di 10 record.
    # In predizione il percentile andrebbe calcolato sul batch ricevuto, che può
    # contenere un solo cliente: il taglio cambierebbe i suoi valori invece di
    # limitare gli estremi.
    if fit and len(df_clean) > 10:
        for col in FEATURE_COLS:
            valid = df_clean[col].dropna()
            if len(valid) > 10:
                upper_cap = float(valid.quantile(0.99))
                df_clean[col] = df_clean[col].clip(lower=0.0, upper=upper_cap)

    # 4. Imputazione con la mediana, prima dello scaling
    for col in FEATURE_COLS:
        median_val = df_clean[col].median()
        fill_val = float(median_val) if pd.notna(median_val) else _DEFAULT_NUMERIC_FALLBACK[col]
        df_clean[col] = df_clean[col].fillna(fill_val).astype(float)

    # Vincoli di dominio dopo l'imputazione. frequency può valere 0: i Churned non hanno
    # transazioni recenti. Se tenure_days è minore di recency la porto al valore di
    # recency, perché un cliente non può essere inattivo da più tempo di quanto sia iscritto.
    df_clean["age"] = df_clean["age"].clip(lower=18.0, upper=100.0).round(0).astype(int)
    df_clean["recency"] = np.maximum(df_clean["recency"], 0.0)
    df_clean["frequency"] = np.maximum(df_clean["frequency"], 0.0)
    df_clean["total_spent"] = np.maximum(df_clean["total_spent"], 0.0).round(2)
    df_clean["tenure_days"] = (
        np.maximum(df_clean["tenure_days"], df_clean["recency"]).round(0).astype(int)
    )

    # Ricostruisco signup_date dove manca, partendo da tenure_days.
    if "signup_date" in df_clean.columns:
        missing_dates = pd.to_datetime(df_clean["signup_date"], errors="coerce").isna()
        if missing_dates.any():
            imputed_dates = (
                ref_ts - pd.to_timedelta(df_clean.loc[missing_dates, "tenure_days"], unit="D")
            ).dt.strftime("%Y-%m-%d")
            df_clean.loc[missing_dates, "signup_date"] = imputed_dates
    else:
        df_clean["signup_date"] = (
            ref_ts - pd.to_timedelta(df_clean["tenure_days"], unit="D")
        ).dt.strftime("%Y-%m-%d")

    # 5. Imputazione con la moda per le colonne categoriche presenti
    for col in CATEGORICAL_COLS:
        if col in df_clean.columns:
            series_cat = df_clean[col].astype("string")
            mode_series = series_cat.mode(dropna=True)
            fill_cat = str(mode_series.iloc[0]) if not mode_series.empty else "Altro"
            df_clean[col] = series_cat.fillna(fill_cat).astype(str)

    if "nome_cognome" in df_clean.columns:
        df_clean["nome_cognome"] = df_clean["nome_cognome"].fillna("Cliente Sintetico").astype(str)

    # 6. Standardizzazione. In predizione si usa sempre lo scaler del training.
    X_features = df_clean[FEATURE_COLS].astype(float)
    if fit:
        fitted_scaler = StandardScaler()
        X_scaled = fitted_scaler.fit_transform(X_features)
        ensure_directories()
        Path(scaler_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted_scaler, scaler_path)
    else:
        active_scaler = scaler
        if active_scaler is None:
            if not Path(scaler_path).exists():
                raise FileNotFoundError(
                    f"Scaler non trovato in {scaler_path}: eseguire prima il training (fit=True)."
                )
            active_scaler = joblib.load(scaler_path)
        X_scaled = active_scaler.transform(X_features)

    for idx, col in enumerate(FEATURE_COLS):
        df_clean[f"{col}_scaled"] = np.round(X_scaled[:, idx], 6)

    return df_clean


def compute_summary_statistics(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Calcola `mean`, `std`, `min`, `max` e `range` per ogni colonna numerica.

    Una colonna senza valori riceve tutti zero; con un solo valore `std` vale 0.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    stats: dict[str, dict[str, float]] = {}

    for col in numeric_df.columns:
        series = numeric_df[col].dropna().astype(float)
        if series.empty:
            stats[col] = {
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "range": 0.0,
            }
            continue

        min_val = float(series.min())
        max_val = float(series.max())
        std_val = 0.0 if len(series) <= 1 else float(series.std(ddof=1))
        stats[col] = {
            "mean": round(float(series.mean()), 4),
            "std": round(std_val, 4),
            "min": round(min_val, 4),
            "max": round(max_val, 4),
            "range": round(max_val - min_val, 4),
        }

    return stats


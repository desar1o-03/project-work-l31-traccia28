"""Generatore del dataset sintetico di clienti SaaS B2B.

Simula quattro profili latenti (Early Adopters, Regular Users, At-Risk, Churned) e
salva due file:

- `data/ground_truth.csv`: il profilo reale di ogni cliente, salvato prima di
  aggiungere il rumore e usato solo per la diagnostica nei test;
- `data/customers_raw.csv`: il dataset operativo, senza profilo latente e senza dati
  personali reali, con valori mancanti e anomalie negative.

I tassi nominali sono ~2,5% di valori mancanti e ~1% di anomalie negative
(`MISSING_RATE` e `OUTLIER_RATE` in `config.py`). Con seed 42 e 500 record, nel
dataset risultano mancanti l'1,80% delle celle sulle cinque feature numeriche e
l'1,24% delle celle sull'intero dataset.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Aggiungo la radice del progetto a sys.path: config.py si importa sia con
# `python -m src.generate_data` sia lanciando il file direttamente.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    CUSTOMERS_RAW_PATH,
    DATA_RIFERIMENTO,
    FEATURE_COLS,
    GROUND_TRUTH_PATH,
    MISSING_RATE,
    N_CUSTOMERS,
    NOME_CUSTOMERS,
    OUTLIER_RATE,
    SAAS_PROFILES,
    SEED,
    ensure_directories,
)

# Valori possibili delle colonne categoriche.
PIANI_ABBONAMENTO: tuple[str, ...] = ("Starter", "Professional", "Enterprise")
ZONE: tuple[str, ...] = ("Nord", "Centro", "Sud", "Isole")

# Parametri dei quattro profili latenti. quota è la frazione di clienti del profilo.
# age, recency e frequency sono estratti in modo uniforme negli intervalli, estremi
# inclusi. total_spent segue una lognormale: spent_mean e spent_sigma sono media e
# deviazione standard del logaritmo, quindi exp(spent_mean) è la spesa mediana.
# tenure_days è recency più un periodo extra: per gli Early Adopters il totale non
# supera tenure_max, per gli altri profili l'extra cade in tenure_extra_range.
# piano_probs e zona_probs sono le probabilità di piano e zona, nell'ordine delle tuple sopra.
PROFILE_CONFIG: dict[str, dict[str, object]] = {
    "Early Adopters": {
        "quota": 0.25,
        "age_range": (25, 41),
        "recency_range": (1, 14),
        "frequency_range": (18, 40),
        "spent_mean": 6.85,  # exp(6.85) ~ 944 EUR
        "spent_sigma": 0.25,
        "tenure_max": 120,   # clienti iscritti da non più di 120 giorni
        "piano_probs": (0.20, 0.50, 0.30),
        "zona_probs": (0.45, 0.25, 0.20, 0.10),
    },
    "Regular Users": {
        "quota": 0.30,
        "age_range": (30, 52),
        "recency_range": (16, 55),
        "frequency_range": (7, 16),
        "spent_mean": 7.60,  # exp(7.60) ~ 1998 EUR
        "spent_sigma": 0.25,
        "tenure_extra_range": (120, 480),
        "piano_probs": (0.25, 0.50, 0.25),
        "zona_probs": (0.40, 0.26, 0.23, 0.11),
    },
    "At-Risk": {
        "quota": 0.25,
        "age_range": (35, 58),
        "recency_range": (90, 175),
        "frequency_range": (1, 5),
        "spent_mean": 6.20,  # exp(6.20) ~ 493 EUR
        "spent_sigma": 0.28,
        "tenure_extra_range": (120, 540),
        "piano_probs": (0.45, 0.40, 0.15),
        "zona_probs": (0.35, 0.25, 0.28, 0.12),
    },
    "Churned": {
        "quota": 0.20,
        "age_range": (33, 62),
        "recency_range": (200, 365),
        "frequency_range": (0, 0),  # nessuna transazione nelle ultime 12 settimane
        "spent_mean": 5.35,  # exp(5.35) ~ 210 EUR
        "spent_sigma": 0.30,
        "tenure_extra_range": (120, 600),
        "piano_probs": (0.65, 0.28, 0.07),
        "zona_probs": (0.34, 0.24, 0.29, 0.13),
    },
}


def _calcola_conteggi_profili(n_customers: int) -> dict[str, int]:
    """Ripartisce i clienti tra i quattro profili secondo le quote.

    I clienti avanzati dagli arrotondamenti vanno ai primi profili, uno ciascuno.
    """
    nomi = list(SAAS_PROFILES)
    quote = [float(PROFILE_CONFIG[nome]["quota"]) for nome in nomi]
    conteggi = {nome: int(n_customers * q) for nome, q in zip(nomi, quote)}

    resto = n_customers - sum(conteggi.values())
    for idx in range(resto):
        conteggi[nomi[idx % len(nomi)]] += 1
    return conteggi


def _inject_missing_and_outliers(
    df: pd.DataFrame,
    rng: np.random.Generator,
    missing_rate: float,
    outlier_rate: float,
) -> pd.DataFrame:
    """Inietta valori mancanti e anomalie negative nel dataset operativo.

    Il numero di NaN da inserire si calcola sulle cinque feature numeriche
    (righe × 5 × `missing_rate`, cioè 62 con 500 record e 2,5%). I NaN non sono sparsi
    a caso: vanno a gruppi di tre su un sottoinsieme di righe (due nell'ultima, se
    serve) e possono cadere anche in piano_abbonamento e zona. Per questo sulle feature
    numeriche la quota effettiva resta sotto il tasso nominale. Ogni riga toccata supera
    la soglia del 5% e permette di verificare lo scarto nel preprocessing.

    Le anomalie negative (righe × `outlier_rate`) cadono solo su righe senza NaN, una
    feature per riga, a rotazione.
    """
    df_dirty = df.copy()
    n_rows = len(df_dirty)
    target_missing_cols = list(FEATURE_COLS) + ["piano_abbonamento", "zona"]

    for col in FEATURE_COLS:
        df_dirty[col] = df_dirty[col].astype(float)

    total_target_nans = max(
        len(FEATURE_COLS),
        int(round(n_rows * len(FEATURE_COLS) * missing_rate)),
    )
    n_noisy_rows = max(1, min(n_rows // 4, int(np.ceil(total_target_nans / 3))))
    noisy_rows = rng.choice(n_rows, size=n_noisy_rows, replace=False)

    placed_nans = 0
    for idx_pos, row_idx in enumerate(noisy_rows):
        row_idx_int = int(row_idx)
        n_nans_row = (
            3
            if placed_nans + 3 <= total_target_nans
            else max(2, total_target_nans - placed_nans)
        )
        n_nans_row = min(n_nans_row, len(target_missing_cols))

        first_col = FEATURE_COLS[idx_pos % len(FEATURE_COLS)]
        remaining_pool = [c for c in target_missing_cols if c != first_col]
        extra_cols = list(rng.choice(remaining_pool, size=n_nans_row - 1, replace=False))
        chosen_cols = [first_col] + extra_cols

        for col in chosen_cols:
            df_dirty.loc[row_idx_int, col] = np.nan
            placed_nans += 1
        if placed_nans >= total_target_nans:
            break

    noisy_row_set = {int(r) for r in noisy_rows}
    clean_candidates = [i for i in range(n_rows) if i not in noisy_row_set]
    n_outliers = max(1, int(round(n_rows * outlier_rate)))
    n_outliers = min(n_outliers, len(clean_candidates))
    outlier_rows = rng.choice(clean_candidates, size=n_outliers, replace=False)

    for step, row_idx in enumerate(outlier_rows):
        row_idx_int = int(row_idx)
        target_col = FEATURE_COLS[step % len(FEATURE_COLS)]
        if target_col == "age":
            df_dirty.loc[row_idx_int, "age"] = -float(rng.integers(5, 30))
        elif target_col == "tenure_days":
            df_dirty.loc[row_idx_int, "tenure_days"] = -float(rng.integers(10, 90))
        elif target_col == "total_spent":
            df_dirty.loc[row_idx_int, "total_spent"] = -round(
                float(rng.uniform(25.0, 300.0)), 2
            )
        elif target_col == "recency":
            df_dirty.loc[row_idx_int, "recency"] = -float(rng.integers(3, 35))
        else:
            df_dirty.loc[row_idx_int, "frequency"] = -float(rng.integers(1, 5))

    return df_dirty


def generate_datasets(
    seed: int = SEED,
    n_customers: int = N_CUSTOMERS,
    data_riferimento: str = DATA_RIFERIMENTO,
    missing_rate: float = MISSING_RATE,
    outlier_rate: float = OUTLIER_RATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genera il dataset grezzo (`customers_raw`) e la ground truth (`ground_truth`).

    `seed` inizializza `np.random.default_rng`: con gli stessi parametri si ottengono
    sempre gli stessi dati. `n_customers` è il numero di record (500 di default).
    `data_riferimento`, in formato ISO AAAA-MM-GG, è la data da cui si calcola
    signup_date. `missing_rate` e `outlier_rate` sono i tassi nominali di valori
    mancanti e anomalie negative (0.025 e 0.01 di default).

    Restituisce la coppia `(df_raw, df_ground_truth)`.
    """
    rng = np.random.default_rng(seed)
    ref_date = pd.Timestamp(data_riferimento)
    conteggi = _calcola_conteggi_profili(n_customers)

    records: list[dict[str, object]] = []

    for profilo, count in conteggi.items():
        cfg = PROFILE_CONFIG[profilo]
        age_low, age_high = cfg["age_range"]  # type: ignore[misc]
        r_low, r_high = cfg["recency_range"]  # type: ignore[misc]
        f_low, f_high = cfg["frequency_range"]  # type: ignore[misc]
        s_mean = float(cfg["spent_mean"])  # type: ignore[arg-type]
        s_sigma = float(cfg["spent_sigma"])  # type: ignore[arg-type]
        piano_probs = cfg["piano_probs"]  # type: ignore[assignment]
        zona_probs = cfg["zona_probs"]  # type: ignore[assignment]

        ages = rng.integers(age_low, age_high + 1, size=count)
        recencies = rng.integers(r_low, r_high + 1, size=count)
        if f_low == f_high:
            frequencies = np.full(count, f_low, dtype=int)
        else:
            frequencies = rng.integers(f_low, f_high + 1, size=count)
        total_spents = np.round(rng.lognormal(mean=s_mean, sigma=s_sigma, size=count), 2)
        piani = rng.choice(PIANI_ABBONAMENTO, size=count, p=piano_probs)
        zone = rng.choice(ZONE, size=count, p=zona_probs)
        nomi = rng.choice(NOME_CUSTOMERS, size=count, replace=True)

        for idx in range(count):
            recency_val = int(recencies[idx])

            if profilo == "Early Adopters":
                max_extra = max(0, int(cfg["tenure_max"]) - recency_val)  # type: ignore[arg-type]
                delta_extra = int(rng.integers(0, max_extra + 1))
            else:
                t_low, t_high = cfg["tenure_extra_range"]  # type: ignore[misc]
                delta_extra = int(rng.integers(t_low, t_high + 1))

            tenure_days = recency_val + delta_extra
            signup_date = (ref_date - pd.Timedelta(days=tenure_days)).strftime("%Y-%m-%d")

            records.append(
                {
                    "nome_cognome": str(nomi[idx]),
                    "age": int(ages[idx]),
                    "tenure_days": int(tenure_days),
                    "total_spent": max(10.0, float(total_spents[idx])),
                    "recency": recency_val,
                    "frequency": int(frequencies[idx]),
                    "signup_date": signup_date,
                    "piano_abbonamento": str(piani[idx]),
                    "zona": str(zone[idx]),
                    "profilo_reale": profilo,
                }
            )

    # Mescolo i record prima di assegnare i customer_id, perché l'ordine degli ID
    # non riveli il profilo di appartenenza.
    df_all = pd.DataFrame(records)
    shuffled_idx = rng.permutation(len(df_all))
    df_all = df_all.iloc[shuffled_idx].reset_index(drop=True)

    df_all.insert(
        0,
        "customer_id",
        [f"CUST_{i:04d}" for i in range(1, n_customers + 1)],
    )

    # La ground truth si separa prima di aggiungere valori mancanti e anomalie.
    df_ground_truth = df_all[["customer_id", "profilo_reale"]].copy()
    df_operational = df_all.drop(columns=["profilo_reale"]).copy()

    df_raw = _inject_missing_and_outliers(
        df_operational,
        rng=rng,
        missing_rate=missing_rate,
        outlier_rate=outlier_rate,
    )

    return df_raw, df_ground_truth


def main() -> None:
    """Genera i due dataset e li salva in `data/`."""
    ensure_directories()
    df_raw, df_ground_truth = generate_datasets()

    df_raw.to_csv(CUSTOMERS_RAW_PATH, index=False)
    df_ground_truth.to_csv(GROUND_TRUTH_PATH, index=False)

    print(f"Dataset grezzo salvato in: {CUSTOMERS_RAW_PATH} ({len(df_raw)} record)")
    print(f"Ground truth salvata in: {GROUND_TRUTH_PATH} ({len(df_ground_truth)} record)")


if __name__ == "__main__":
    main()



"""Clustering K-Means, scelta di K ed etichettatura dei segmenti S1-S4.

La segmentazione non legge mai `ground_truth.csv`, che serve solo alla diagnostica.
I passi di `run_clustering_pipeline`:

1. carica `data/customers_raw.csv`, scarta i record con più del 5% di campi mancanti
   e applica `clean_and_scale_features` (salva `models/scaler.joblib` e
   `data/customers_cleaned.csv`);
2. valuta K da 2 a 8 con `init="k-means++"`, `max_iter=200`, `tol=1e-4`, `n_init=10`
   e trova il gomito (`elbow_k`): il punto della curva di inerzia più lontano dalla
   retta che ne unisce gli estremi;
3. addestra il modello finale con `K_SELECTED = 4` e ne misura la stabilità (ARI) su
   cinque seed alternativi;
4. assegna `S1`..`S4` ordinando i cluster dal più attivo al meno attivo e descrive
   ogni segmento con i valori medi delle feature;
5. calcola per ogni cliente `churn_risk` in `[0, 1]` dalla distanza dal centroide di
   `S3` (At-Risk) e salva modello, metriche, dataset segmentato e grafici PNG.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    CLUSTERING_METRICS_PATH,
    CUSTOMERS_CLEANED_PATH,
    CUSTOMERS_RAW_PATH,
    DATA_RIFERIMENTO,
    FIGURES_DIR,
    K_RANGE,
    K_SELECTED,
    KMEANS_MAX_ITER,
    KMEANS_MODEL_PATH,
    KMEANS_TOL,
    MISSING_DROP_THRESHOLD,
    N_INIT,
    SCALER_PATH,
    SEED,
    SEGMENT_LABELS,
    SEGMENTED_CUSTOMERS_PATH,
    FEATURE_COLS,
    ensure_directories,
)
from src.data_preprocess import (  # noqa: E402
    clean_and_scale_features,
    compute_summary_statistics,
    drop_high_missing_records,
)

SCALED_FEATURE_COLS: list[str] = [f"{col}_scaled" for col in FEATURE_COLS]

# Colori dei segmenti nei grafici Matplotlib salvati in report/figures/.
SEGMENT_COLORS: dict[str, str] = {
    "S1": "#1b9e77",
    "S2": "#386cb0",
    "S3": "#f0a202",
    "S4": "#d95f02",
}


def find_elbow_k(k_evals: list[dict[str, Any]]) -> int:
    """Restituisce il K del gomito sulla curva di inerzia.

    Traccia la retta tra il primo e l'ultimo punto della curva e sceglie il K il cui
    punto `(k, inertia)` ne dista di più in perpendicolare. A differenza della lettura
    a occhio del grafico, il criterio dà sempre lo stesso K sugli stessi dati.
    Con meno di tre valori non c'è una curva da analizzare: restituisce il primo K
    disponibile, oppure `K_SELECTED` se la lista è vuota.
    """
    if len(k_evals) < 3:
        return int(k_evals[0]["k"]) if k_evals else K_SELECTED

    ks = np.array([float(item["k"]) for item in k_evals], dtype=float)
    inertias = np.array([float(item["inertia"]) for item in k_evals], dtype=float)

    p_start = np.array([ks[0], inertias[0]])
    p_end = np.array([ks[-1], inertias[-1]])
    line_vec = p_end - p_start
    line_norm = float(np.linalg.norm(line_vec))
    if line_norm == 0.0:
        return int(ks[0])

    distances = []
    for k_val, inertia_val in zip(ks, inertias):
        point = np.array([k_val, inertia_val])
        # Distanza punto-retta: |prodotto vettoriale 2D| / lunghezza del segmento.
        cross_val = abs(
            line_vec[0] * (point[1] - p_start[1]) - line_vec[1] * (point[0] - p_start[0])
        )
        distances.append(cross_val / line_norm)

    best_idx = int(np.argmax(distances))
    return int(ks[best_idx])


def evaluate_k_candidates(
    X_scaled: np.ndarray,
    k_range: range = K_RANGE,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Addestra K-Means per ogni K di `k_range` e restituisce inerzia e Silhouette di ciascuno."""
    results: list[dict[str, Any]] = []
    for k in k_range:
        km = KMeans(
            n_clusters=int(k),
            init="k-means++",
            max_iter=KMEANS_MAX_ITER,
            tol=KMEANS_TOL,
            n_init=N_INIT,
            random_state=seed,
        )
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        results.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(sil, 4),
            }
        )
    return results


def calculate_model_stability(
    X_scaled: np.ndarray,
    base_labels: np.ndarray,
    k: int = K_SELECTED,
    base_seed: int = SEED,
) -> float:
    """Restituisce l'ARI medio tra `base_labels` e cinque fit con seed diversi.

    I seed sono `base_seed` + 11, 22, 33, 44 e 55. Un valore vicino a 1 indica che la
    partizione non dipende dall'inizializzazione casuale dei centroidi.
    """
    aris: list[float] = []
    for offset in (11, 22, 33, 44, 55):
        km_test = KMeans(
            n_clusters=int(k),
            init="k-means++",
            max_iter=KMEANS_MAX_ITER,
            tol=KMEANS_TOL,
            n_init=N_INIT,
            random_state=base_seed + offset,
        )
        labels_test = km_test.fit_predict(X_scaled)
        aris.append(float(adjusted_rand_score(base_labels, labels_test)))
    return round(float(np.mean(aris)), 4)


def order_clusters_to_segments(
    df_clean: pd.DataFrame,
    cluster_labels: np.ndarray,
) -> dict[int, str]:
    """Assegna `S1`..`S4` ai cluster ordinandoli per livello di attività.

    K-Means numera i cluster in modo arbitrario e la numerazione può cambiare da un
    addestramento all'altro. Ordinando i centroidi standardizzati con un criterio fisso,
    la stessa etichetta indica sempre lo stesso tipo di cliente:

    - chiave principale `frequency_scaled - recency_scaled`, decrescente;
    - a parità, `total_spent_scaled - tenure_days_scaled`, anch'essa decrescente.

    `S1` è il segmento più attivo e con la recency più bassa, `S4` quello meno attivo
    e con la recency più alta.
    """
    df_tmp = df_clean.copy()
    df_tmp["_cluster"] = cluster_labels.astype(int)
    cluster_ids = sorted(int(c) for c in set(cluster_labels))

    centroids_scaled = df_tmp.groupby("_cluster")[SCALED_FEATURE_COLS].mean()

    def _activity_key(cid: int) -> tuple[float, float]:
        row = centroids_scaled.loc[cid]
        primary = float(row["frequency_scaled"] - row["recency_scaled"])
        secondary = float(row["total_spent_scaled"] - row["tenure_days_scaled"])
        return (primary, secondary)

    ordered_clusters = sorted(cluster_ids, key=_activity_key, reverse=True)
    mapping: dict[int, str] = {}
    for rank, cid in enumerate(ordered_clusters):
        label = SEGMENT_LABELS[rank] if rank < len(SEGMENT_LABELS) else f"S{rank + 1}"
        mapping[cid] = label
    return mapping


def _format_number_it(value: float, decimals: int) -> str:
    """Formatta un numero all'italiana: punto per le migliaia, virgola per i decimali.

    Esempi: `_format_number_it(2094.67, 2)` → `"2.094,67"`, `_format_number_it(26.5, 1)` → `"26,5"`.
    """
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def build_segment_descriptions(
    df_segmented: pd.DataFrame,
) -> dict[str, str]:
    """Genera per ogni segmento una descrizione con numerosità e valori medi delle feature.

    Il testo viene salvato in `clustering_metrics.json` e mostrato nelle schede della dashboard.
    """
    descriptions: dict[str, str] = {}
    total = len(df_segmented)
    profile_hints = {
        "S1": "Segmento a massima attività e minima recency (profilo operativo Early Adopters)",
        "S2": "Segmento con frequenza regolare e spesa consolidata nel tempo (profilo Regular Users)",
        "S3": "Segmento con attività in calo e recency elevata (profilo At-Risk ad alta priorità di retention)",
        "S4": "Segmento con attività recente minima o nulla e recency massima (profilo Churned / inattivi)",
    }

    for seg in sorted(df_segmented["segmento"].unique()):
        sub = df_segmented[df_segmented["segmento"] == seg]
        pct = round(100.0 * len(sub) / total, 1) if total > 0 else 0.0
        freq_m = float(sub["frequency"].mean())
        rec_m = float(sub["recency"].mean())
        spent_m = float(sub["total_spent"].mean())
        tenure_m = float(sub["tenure_days"].mean())
        age_m = float(sub["age"].mean())
        hint = profile_hints.get(seg, f"Segmento {seg}")

        descriptions[seg] = (
            f"{hint}. Comprende {_format_number_it(len(sub), 0)} clienti ({_format_number_it(pct, 1)}% del campione) "
            f"con frequenza media {_format_number_it(freq_m, 2)} transazioni nelle ultime 12 settimane, "
            f"recency media {_format_number_it(rec_m, 1)} giorni, spesa media "
            f"{_format_number_it(spent_m, 2)} €, anzianità media {_format_number_it(tenure_m, 1)} giorni "
            f"ed età media {_format_number_it(age_m, 1)} anni."
        )
    return descriptions


def compute_normalized_churn_risk(
    X_scaled: np.ndarray,
    at_risk_centroid_scaled: np.ndarray,
    max_distance: float | None = None,
) -> tuple[np.ndarray, float]:
    """Calcola `churn_risk` in `[0, 1]` dalla distanza euclidea dal centroide di `S3`.

    `churn_risk = 1 - distanza / distanza_massima`, limitato a `[0, 1]`: vale 1 sul
    centroide di `S3` (At-Risk) e 0 alla distanza massima. In training la distanza
    massima è quella osservata sui dati e viene restituita insieme ai punteggi. In
    predizione si passa quella salvata (`max_churn_distance`), perché i nuovi clienti
    vengano misurati sulla stessa scala. È un indice di vicinanza geometrica, non una
    probabilità.
    """
    distances = np.linalg.norm(X_scaled - at_risk_centroid_scaled, axis=1)
    ref_max = float(max_distance) if max_distance and max_distance > 0.0 else float(np.max(distances))
    if ref_max <= 0.0:
        return np.zeros(len(distances), dtype=float), 1.0
    risks = np.clip(1.0 - (distances / ref_max), 0.0, 1.0)
    return np.round(risks, 4), round(ref_max, 6)


def _plot_elbow_and_silhouette(
    k_evals: list[dict[str, Any]],
    elbow_k: int,
    k_selected: int,
    save_path: Path,
) -> None:
    """Salva il grafico a doppio asse con inerzia e Silhouette al variare di K."""
    ks = [item["k"] for item in k_evals]
    inertias = [item["inertia"] for item in k_evals]
    silhouettes = [item["silhouette_score"] for item in k_evals]

    fig, ax1 = plt.subplots(figsize=(8.5, 4.6), dpi=150)
    ax2 = ax1.twinx()

    p1 = ax1.plot(ks, inertias, color="#2b5c8f", marker="o", label="Inerzia (WCSS)")
    p2 = ax2.plot(ks, silhouettes, color="#d95f02", marker="s", linestyle="--", label="Silhouette Score")

    lines = list(p1) + list(p2)
    l_elbow = ax1.axvline(x=elbow_k, color="#1b9e77", linestyle="-.", alpha=0.85, label=f"Elbow K = {elbow_k}")
    lines.append(l_elbow)
    if k_selected != elbow_k:
        l_sel = ax1.axvline(x=k_selected, color="grey", linestyle=":", alpha=0.9, label=f"K selezionato = {k_selected}")
        lines.append(l_sel)

    ax1.set_xlabel("Numero di Cluster (K)", fontsize=10)
    ax1.set_ylabel("Inerzia", color="#2b5c8f", fontsize=10)
    ax2.set_ylabel("Silhouette Score", color="#d95f02", fontsize=10)
    ax1.set_title("Analisi Scelta di K: Curva del Gomito e Silhouette Score", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(lines, [p.get_label() for p in lines], loc="upper right", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)



def _plot_rfm_scatter(df_segmented: pd.DataFrame, save_path: Path) -> None:
    """Salva lo scatter Recency / Total Spent colorato per segmento, con la spesa in scala logaritmica."""
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)
    for seg in SEGMENT_LABELS:
        subset = df_segmented[df_segmented["segmento"] == seg]
        if not subset.empty:
            ax.scatter(
                subset["recency"],
                subset["total_spent"],
                c=SEGMENT_COLORS.get(seg, "#4a7bb0"),
                label=f"{seg} ({len(subset)})",
                alpha=0.75,
                edgecolors="none",
                s=40,
            )

    ax.set_yscale("log")
    ax.set_xlabel("Recency (giorni dall'ultima attività)", fontsize=10)
    ax.set_ylabel("Total Spent (EUR - scala logaritmica)", fontsize=10)
    ax.set_title("Distribuzione Clienti per Segmento (Recency vs Total Spent)", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(title="Segmento", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_segment_profiles(df_segmented: pd.DataFrame, save_path: Path) -> None:
    """Salva i grafici a barre con recency, frequency, total_spent e tenure_days medi per segmento."""
    metrics_to_plot = ["recency", "frequency", "total_spent", "tenure_days"]
    titles = [
        "Recency Media (gg)",
        "Frequency Media",
        "Total Spent Medio (€)",
        "Tenure Media (gg)",
    ]

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), dpi=150)
    segments = [s for s in SEGMENT_LABELS if s in df_segmented["segmento"].values]

    for idx, (col, title) in enumerate(zip(metrics_to_plot, titles)):
        means = [float(df_segmented[df_segmented["segmento"] == s][col].mean()) for s in segments]
        colors = [SEGMENT_COLORS.get(s, "#4a7bb0") for s in segments]
        axes[idx].bar(segments, means, color=colors, alpha=0.85)
        axes[idx].set_title(title, fontsize=10, fontweight="bold")
        axes[idx].grid(axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("Profili Medi dei Segmenti SaaS B2B (S1–S4)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)



def run_clustering_pipeline(
    raw_data_path: Path = CUSTOMERS_RAW_PATH,
    k_selected: int = K_SELECTED,
    seed: int = SEED,
) -> dict[str, Any]:
    """Esegue la pipeline completa e restituisce le metriche salvate in `clustering_metrics.json`.

    Scrive anche `customers_cleaned.csv`, `scaler.joblib`, `kmeans_model.joblib`,
    `segmented_customers.csv` e i tre grafici in `report/figures/`.
    """
    ensure_directories()

    if not Path(raw_data_path).exists():
        raise FileNotFoundError(
            f"Dataset grezzo non trovato in {raw_data_path}: generarlo prima con python -m src.generate_data."
        )

    # 1. Caricamento e scarto dei record con più del 5% di campi mancanti
    df_raw = pd.read_csv(raw_data_path)
    df_filtered = drop_high_missing_records(df_raw, threshold=MISSING_DROP_THRESHOLD)

    # 2. Pulizia, imputazione e standardizzazione. Con fit=True lo scaler viene
    # addestrato su questi dati e salvato per la predizione.
    df_clean = clean_and_scale_features(df_filtered, fit=True, scaler_path=SCALER_PATH)
    df_clean.to_csv(CUSTOMERS_CLEANED_PATH, index=False)

    # 3. Valutazione di K da 2 a 8. elbow_k finisce nelle metriche come controllo:
    # il modello finale usa k_selected.
    X_scaled = df_clean[SCALED_FEATURE_COLS].to_numpy()
    k_evals = evaluate_k_candidates(X_scaled, k_range=K_RANGE, seed=seed)
    elbow_k = find_elbow_k(k_evals)

    # 4. Modello finale
    model = KMeans(
        n_clusters=int(k_selected),
        init="k-means++",
        max_iter=KMEANS_MAX_ITER,
        tol=KMEANS_TOL,
        n_init=N_INIT,
        random_state=seed,
    )
    cluster_labels = model.fit_predict(X_scaled)

    # 5. Stabilità su cinque seed alternativi, Silhouette e inerzia del modello finale
    stability_ari = calculate_model_stability(
        X_scaled, base_labels=cluster_labels, k=k_selected, base_seed=seed
    )
    final_sil = round(float(silhouette_score(X_scaled, cluster_labels)), 4)
    final_inertia = round(float(model.inertia_), 2)

    # 6. Etichette S1-S4 assegnate per livello di attività (vedi order_clusters_to_segments)
    cluster_to_seg = order_clusters_to_segments(df_clean, cluster_labels)
    seg_to_cluster = {v: k for k, v in cluster_to_seg.items()}

    df_segmented = df_clean.copy()
    df_segmented["cluster_id"] = cluster_labels
    df_segmented["segmento"] = [cluster_to_seg[c] for c in cluster_labels]

    # 7. churn_risk rispetto al centroide di S3. La distanza massima osservata qui
    # (max_churn_dist) viene salvata nelle metriche e riusata in predizione.
    s3_cid = seg_to_cluster.get("S3", int(cluster_labels[0]))
    at_risk_centroid_scaled = model.cluster_centers_[s3_cid]
    churn_risks, max_churn_dist = compute_normalized_churn_risk(
        X_scaled, at_risk_centroid_scaled
    )
    df_segmented["churn_risk"] = churn_risks

    # Livelli di rischio: fino a 0,25 Basso, fino a 0,50 Medio, fino a 0,75 Alto, oltre
    # Critico. Il primo limite è -0.01 per includere i clienti con churn_risk = 0.
    # predict_customer_records usa le stesse soglie: vanno cambiate in entrambi i punti.
    risk_bins = [-0.01, 0.25, 0.50, 0.75, 1.0]
    risk_labels = ["Basso", "Medio", "Alto", "Critico"]
    df_segmented["rischio_churn"] = pd.cut(
        df_segmented["churn_risk"], bins=risk_bins, labels=risk_labels
    ).astype(str)

    df_segmented.to_csv(SEGMENTED_CUSTOMERS_PATH, index=False)
    joblib.dump(model, KMEANS_MODEL_PATH)

    _plot_elbow_and_silhouette(k_evals, elbow_k, k_selected, FIGURES_DIR / "gomito_silhouette.png")
    _plot_rfm_scatter(df_segmented, FIGURES_DIR / "cluster_rfm_scatter.png")
    _plot_segment_profiles(df_segmented, FIGURES_DIR / "profili_segmenti.png")

    centroids_real: dict[str, dict[str, float]] = {}
    centroids_scaled: dict[str, dict[str, float]] = {}
    for seg in SEGMENT_LABELS:
        sub = df_segmented[df_segmented["segmento"] == seg]
        centroids_real[seg] = {
            col: round(float(sub[col].mean()), 2) if not sub.empty else 0.0
            for col in FEATURE_COLS
        }
        centroids_scaled[seg] = {
            col: round(float(sub[f"{col}_scaled"].mean()), 4) if not sub.empty else 0.0
            for col in FEATURE_COLS
        }

    descriptions = build_segment_descriptions(df_segmented)
    summary_stats = compute_summary_statistics(df_segmented[FEATURE_COLS])
    total_len = len(df_segmented)
    profiles: dict[str, dict[str, Any]] = {}
    top10_by_segment: dict[str, list[dict[str, Any]]] = {}

    for seg in SEGMENT_LABELS:
        sub = df_segmented[df_segmented["segmento"] == seg]
        n_seg = len(sub)
        pct = round(100.0 * n_seg / total_len, 2) if total_len > 0 else 0.0

        profiles[seg] = {
            "segmento": seg,
            "cluster_id": int(seg_to_cluster.get(seg, -1)),
            "count": n_seg,
            "percentage": pct,
            "age_mean": round(float(sub["age"].mean()), 2) if n_seg else 0.0,
            "tenure_days_mean": round(float(sub["tenure_days"].mean()), 2) if n_seg else 0.0,
            "total_spent_mean": round(float(sub["total_spent"].mean()), 2) if n_seg else 0.0,
            "recency_mean": round(float(sub["recency"].mean()), 2) if n_seg else 0.0,
            "frequency_mean": round(float(sub["frequency"].mean()), 2) if n_seg else 0.0,
            "churn_risk_mean": round(float(sub["churn_risk"].mean()), 4) if n_seg else 0.0,
            "top_piano": str(sub["piano_abbonamento"].mode().iloc[0]) if not sub.empty else "N/D",
            "top_zona": str(sub["zona"].mode().iloc[0]) if not sub.empty else "N/D",
        }

        if seg == "S1":
            sorted_sub = sub.sort_values(by=["frequency", "total_spent"], ascending=[False, False])
        elif seg == "S2":
            sorted_sub = sub.sort_values(by=["total_spent", "frequency"], ascending=[False, False])
        elif seg == "S3":
            sorted_sub = sub.sort_values(by=["churn_risk", "recency"], ascending=[False, False])
        else:
            sorted_sub = sub.sort_values(by=["recency", "total_spent"], ascending=[False, True])

        cols_export = [
            "customer_id",
            "nome_cognome",
            "age",
            "tenure_days",
            "total_spent",
            "recency",
            "frequency",
            "piano_abbonamento",
            "zona",
            "churn_risk",
            "rischio_churn",
            "segmento",
        ] + SCALED_FEATURE_COLS
        cols_export = [c for c in cols_export if c in sorted_sub.columns]
        top10_by_segment[seg] = sorted_sub.head(10)[cols_export].to_dict(orient="records")

    metrics_payload: dict[str, Any] = {
        "k_selected": int(k_selected),
        "elbow_k": int(elbow_k),
        "n_samples": int(total_len),
        "silhouette_score": final_sil,
        "inertia": final_inertia,
        "stability_ari_mean": stability_ari,
        "k_evaluations": k_evals,
        "cluster_to_segment": {str(k): v for k, v in cluster_to_seg.items()},
        "segment_to_cluster": {k: int(v) for k, v in seg_to_cluster.items()},
        "segment_descriptions": descriptions,
        "centroids_real": centroids_real,
        "centroids_scaled": centroids_scaled,
        "summary_statistics": summary_stats,
        "max_churn_distance": max_churn_dist,
        "at_risk_centroid_scaled": [round(float(v), 6) for v in at_risk_centroid_scaled],
        "profiles": profiles,
        "top10_by_segment": top10_by_segment,
    }

    with open(CLUSTERING_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    return metrics_payload

def predict_customer_records(
    records: list[dict[str, Any]],
    scaler: Any | None = None,
    model: KMeans | None = None,
    metrics: dict[str, Any] | None = None,
    data_riferimento: str = DATA_RIFERIMENTO,
) -> dict[str, Any]:
    """Assegna segmento S1-S4, `churn_risk` e livello di rischio a una lista di record (da 1 a 500).

    Scaler, modello e metriche vengono letti da `models/` se non sono passati come
    argomenti. La Silhouette del batch si calcola solo con almeno 2 record e un numero
    di cluster distinti compreso tra 2 e il numero di record meno uno; negli altri casi
    vale None.
    """
    if not records:
        raise ValueError("La lista di record da classificare è vuota.")

    if scaler is None:
        if not Path(SCALER_PATH).exists():
            raise FileNotFoundError("Scaler non trovato: addestrare prima il modello (POST /api/train).")
        scaler = joblib.load(SCALER_PATH)

    if model is None:
        if not Path(KMEANS_MODEL_PATH).exists():
            raise FileNotFoundError("Modello K-Means non trovato: addestrare prima il modello (POST /api/train).")
        model = joblib.load(KMEANS_MODEL_PATH)

    if metrics is None:
        if not Path(CLUSTERING_METRICS_PATH).exists():
            raise FileNotFoundError("Metriche di clustering non trovate: addestrare prima il modello (POST /api/train).")
        with open(CLUSTERING_METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    cluster_to_seg = {int(k): v for k, v in metrics["cluster_to_segment"].items()}
    at_risk_centroid_scaled = np.array(metrics["at_risk_centroid_scaled"], dtype=float)
    max_churn_distance = float(metrics.get("max_churn_distance", 1.0))

    df_in = pd.DataFrame(records)
    df_clean = clean_and_scale_features(
        df_in, fit=False, scaler=scaler, data_riferimento=data_riferimento
    )
    X_scaled = df_clean[SCALED_FEATURE_COLS].to_numpy()

    cluster_preds = model.predict(X_scaled)
    churn_risks, _ = compute_normalized_churn_risk(
        X_scaled, at_risk_centroid_scaled, max_distance=max_churn_distance
    )

    unique_clusters = set(cluster_preds)
    sil_score: float | None = None
    if len(records) >= 2 and 2 <= len(unique_clusters) < len(records):
        try:
            sil_score = round(float(silhouette_score(X_scaled, cluster_preds)), 4)
        except Exception:
            sil_score = None

    predictions: list[dict[str, Any]] = []
    for idx in range(len(records)):
        cid = int(cluster_preds[idx])
        seg = cluster_to_seg.get(cid, f"S{cid+1}")
        c_risk = float(churn_risks[idx])
        # Stesse soglie di pd.cut in run_clustering_pipeline.
        if c_risk <= 0.25:
            livello = "Basso"
        elif c_risk <= 0.50:
            livello = "Medio"
        elif c_risk <= 0.75:
            livello = "Alto"
        else:
            livello = "Critico"

        predictions.append(
            {
                "cluster_id": cid,
                "segmento": seg,
                "churn_risk": round(c_risk, 4),
                "rischio_churn": livello,
            }
        )

    return {
        "predictions": predictions,
        "silhouette_score": sil_score,
        "n_records": len(records),
    }


def main() -> None:
    """Addestra la pipeline da terminale (python -m src.clustering)."""
    print("Avvio della pipeline di clustering K-Means per SaaS B2B...")
    metrics = run_clustering_pipeline()
    print("Pipeline completata con successo.")
    print(f"K selezionato: {metrics['k_selected']} (Elbow automatico: {metrics['elbow_k']})")
    print(f"Silhouette score: {metrics['silhouette_score']}")
    print(f"Inerzia: {metrics['inertia']}")
    print(f"Stabilità ARI (multi-seed): {metrics['stability_ari_mean']}")
    print(f"Modello salvato in: {KMEANS_MODEL_PATH}")
    print(f"Metriche salvate in: {CLUSTERING_METRICS_PATH}")
    print(f"Dataset segmentato salvato in: {SEGMENTED_CUSTOMERS_PATH}")


if __name__ == "__main__":
    main()



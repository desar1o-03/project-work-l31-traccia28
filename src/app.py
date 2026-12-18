"""Dashboard Streamlit per la segmentazione clienti SaaS B2B (FR-5).

La dashboard non legge i file in `models/` e non carica il modello: ottiene tutto dalle
API FastAPI di src/api.py.

- GET /api/metrics: metriche K-Means, Silhouette, centroidi e profili dei segmenti;
- GET /api/customers: clienti segmentati con feature e rischio churn;
- POST /api/predict: classificazione di un nuovo profilo cliente.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import API_HOST, API_PORT

API_BASE_URL: str = f"http://{API_HOST}:{API_PORT}"

# Colori dei segmenti nella dashboard.
COLOR_MAP: dict[str, str] = {
    "S1": "#10B981",  # Verde smeraldo - Early Adopters
    "S2": "#3B82F6",  # Blu elettrico - Regular Users
    "S3": "#F59E0B",  # Ambra - At-Risk
    "S4": "#EF4444",  # Rosso - Churned
}

SEGMENT_NAMES: dict[str, str] = {
    "S1": "Early Adopters",
    "S2": "Regular Users",
    "S3": "At-Risk",
    "S4": "Churned",
}

# Ordine dei piani di abbonamento nel filtro della barra laterale.
PLAN_ORDER: list[str] = ["Starter", "Professional", "Enterprise"]

SEGMENT_ACTIONS: dict[str, dict[str, str]] = {
    "S1": {
        "title": "Early Adopters (Alta Frequenza, Bassa Recency)",
        "strategy": (
            "Attivare programmi di retention anticipata, offrire anteprime esclusive di nuove feature "
            "e canali di onboarding VIP. Ottimizzare l'esperienza per trasformarli in brand ambassador."
        ),
        "risk_level": "Basso / Medio",
        "color": "#10B981",
    },
    "S2": {
        "title": "Regular Users (Frequenza Costante, Spesa Consolidata)",
        "strategy": (
            "Puntare su campagne di up-selling e cross-selling verso piani Enterprise o componenti add-on. "
            "Introdurre incentivi di fedeltà e contratti pluriennali."
        ),
        "risk_level": "Medio",
        "color": "#3B82F6",
    },
    "S3": {
        "title": "At-Risk (Attività in Calo, Recency Elevata)",
        "strategy": (
            "Intervento proattivo e immediato del Customer Success Team: outreach diretto, indagine sulle difficoltà "
            "d'uso, sessioni di retraining e offerte di rinnovo scontate per prevenire l'abbandono definitivo."
        ),
        "risk_level": "Alto / Critico",
        "color": "#F59E0B",
    },
    "S4": {
        "title": "Churned (Clienti Inattivi / Silenti)",
        "strategy": (
            "Analisi causale di root cause (exit survey), campagne di win-back con promozioni aggressive "
            "e comunicazioni mirate sulle nuove migliorie e integrazioni della piattaforma SaaS."
        ),
        "risk_level": "Churned (indice calcolato rispetto a S3)",
        "color": "#EF4444",
    },
}

st.set_page_config(
    page_title="SaaS B2B Customer Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS: nasconde menu e footer di Streamlit e dà uno stile alle card dei KPI e al badge
# di stato delle API.
CUSTOM_CSS = """
<style>
/* Nasconde il footer e il menu nativo di Streamlit */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* KPI Cards stilizzate */
div[data-testid="stMetric"] {
    background-color: #131A2A;
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 14px 18px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.25);
    transition: transform 0.15s ease, border-color 0.15s ease;
}

div[data-testid="stMetric"]:hover {
    border-color: #38BDF8;
    transform: translateY(-2px);
}

div[data-testid="stMetric"] label {
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: #94A3B8 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    font-size: 1.8rem !important;
    font-weight: 700 !important;
    color: #F8FAFC !important;
}

/* Badge di stato API FastAPI */
.api-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 5px 12px;
    border-radius: 9999px;
}
.api-badge-online {
    background-color: rgba(16, 185, 129, 0.15);
    color: #10B981;
    border: 1px solid rgba(16, 185, 129, 0.4);
}
.api-badge-offline {
    background-color: rgba(239, 68, 68, 0.15);
    color: #EF4444;
    border: 1px solid rgba(239, 68, 68, 0.4);
}
</style>
"""
st.html(CUSTOM_CSS)


def format_plotly_figure(fig: go.Figure, height: int = 400) -> go.Figure:
    """Applica a un grafico Plotly sfondo trasparente e colori adatti al tema scuro."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC", family="sans-serif"),
        height=height,
        margin=dict(l=20, r=20, t=45, b=30),
        legend=dict(
            font=dict(color="#F8FAFC"),
            bgcolor="rgba(19, 26, 42, 0.6)",
            bordercolor="#1E293B",
            borderwidth=1,
        ),
    )
    return fig


def style_2d_axes(fig: go.Figure) -> go.Figure:
    """Dà ad assi e griglie dei grafici 2D colori a basso contrasto."""
    fig.update_xaxes(
        gridcolor="#1E293B",
        zerolinecolor="#334155",
        tickfont=dict(color="#94A3B8"),
        title_font=dict(color="#F8FAFC"),
    )
    fig.update_yaxes(
        gridcolor="#1E293B",
        zerolinecolor="#334155",
        tickfont=dict(color="#94A3B8"),
        title_font=dict(color="#F8FAFC"),
    )
    return fig

# Recupero dei dati dalle API
#
# Le risposte restano in cache per 60 secondi, perché Streamlit riesegue l'intero
# script a ogni interazione. "Ricarica Dati API" svuota la cache.


@st.cache_data(ttl=60, show_spinner=False)
def fetch_api_metrics(base_url: str) -> dict[str, Any]:
    """Restituisce la risposta di GET /api/metrics."""
    url = f"{base_url}/api/metrics"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_api_customers(base_url: str) -> pd.DataFrame:
    """Restituisce i clienti di GET /api/customers come DataFrame.

    Accetta sia una lista JSON sia un oggetto con la chiave `customers` (o `records`).
    """
    url = f"{base_url}/api/customers"
    # limit=500 copre il dataset attuale (479 clienti validi); con un CSV più grande
    # la dashboard mostrerebbe solo i primi 500.
    resp = requests.get(url, params={"limit": 500}, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, list):
        df = pd.DataFrame(data)
    elif isinstance(data, dict):
        records = data.get("customers", data.get("records", []))
        df = pd.DataFrame(records)
    else:
        df = pd.DataFrame()
    return df


def load_backend_data() -> tuple[dict[str, Any], pd.DataFrame, bool, str]:
    """Carica metriche e clienti dalle API.

    Restituisce `(metriche, clienti, api_online, dettaglio_errore)`. Se una chiamata
    fallisce non solleva eccezioni: restituisce dati vuoti e il messaggio di errore,
    che la pagina mostra al posto della dashboard.
    """
    try:
        metrics_data = fetch_api_metrics(API_BASE_URL)
        customers_df = fetch_api_customers(API_BASE_URL)
        return metrics_data, customers_df, True, ""
    except Exception as exc:
        return {}, pd.DataFrame(), False, str(exc)


# Filtri della barra laterale


def normalize_period(value: Any, min_date: date, max_date: date) -> tuple[date, date]:
    """Converte il valore di st.date_input in un intervallo (inizio, fine).

    Mentre l'utente sceglie l'intervallo, st.date_input restituisce solo la data iniziale
    (tupla di lunghezza 1): in quel caso il periodo arriva fino all'ultima data disponibile.
    Un intervallo vuoto vale come intervallo completo.
    """
    if value is None:
        dates: tuple[date, ...] = ()
    elif isinstance(value, (list, tuple)):
        dates = tuple(value)
    else:
        dates = (value,)
    if not dates:
        return min_date, max_date
    if len(dates) == 1:
        return dates[0], max_date
    return dates[0], dates[1]


def apply_customer_filters(
    df: pd.DataFrame,
    zone: list[str],
    piani: list[str],
    periodo: tuple[date, date] | None,
) -> pd.DataFrame:
    """Restituisce i clienti che rispettano i filtri della barra laterale, senza modificare `df`.

    Le righe con signup_date non valida vengono escluse solo quando il periodo non copre
    l'intero intervallo delle date di iscrizione presenti in `df`.
    """
    mask = pd.Series(True, index=df.index)
    if "zona" in df.columns:
        mask &= df["zona"].isin(zone)
    if "piano_abbonamento" in df.columns:
        mask &= df["piano_abbonamento"].isin(piani)
    if periodo is not None and "signup_date" in df.columns:
        signup = pd.to_datetime(df["signup_date"], errors="coerce")
        if signup.notna().any():
            start, end = periodo
            full_range = start <= signup.min().date() and end >= signup.max().date()
            if not full_range:
                # NaT non rientra in nessun intervallo: between restituisce False.
                mask &= signup.dt.normalize().between(pd.Timestamp(start), pd.Timestamp(end))
    return df.loc[mask]


metrics, df_cust, is_api_online, error_detail = load_backend_data()

# Intestazione con il badge di stato delle API
header_col1, header_col2 = st.columns([3, 1], vertical_alignment="center")
with header_col1:
    st.markdown(
        "<h2 style='margin-bottom: 2px; font-weight: 700; color: #F8FAFC;'>Customer Intelligence Dashboard</h2>"
        "<p style='color: #94A3B8; margin-top: 0; font-size: 0.95rem;'>"
        "Segmentazione K-Means & Churn Prevention per Startup SaaS B2B"
        "</p>",
        unsafe_allow_html=True,
    )
with header_col2:
    if is_api_online:
        st.markdown(
            f"<div style='text-align: right;'>"
            f"<span class='api-badge api-badge-online'>● FastAPI Online ({API_HOST}:{API_PORT})</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div style='text-align: right;'>"
            "<span class='api-badge api-badge-offline'>○ FastAPI Offline</span>"
            "</div>",
            unsafe_allow_html=True,
        )

st.markdown("<hr style='border: 0; border-top: 1px solid #1E293B; margin: 6px 0 16px 0;'>", unsafe_allow_html=True)

# Senza API la dashboard non ha dati da mostrare: spiego come avviare il backend
# e fermo lo script.
if not is_api_online:
    st.error(
        f"**Il backend FastAPI non risponde su `{API_BASE_URL}`.**\n\n"
        "Avviare il server API in un altro terminale:\n\n"
        "```bash\n"
        "uvicorn src.api:app --host 127.0.0.1 --port 8000\n"
        "```\n\n"
        f"Errore: `{error_detail}`"
    )
    if st.button("Riprova Connessione", type="primary"):
        st.cache_data.clear()
        st.rerun()
    st.stop()

if not metrics or df_cust.empty:
    st.warning("Le API hanno risposto senza dati: addestrare prima il modello con POST /api/train.")
    st.stop()

# Barra laterale
st.sidebar.markdown(
    "<h3 style='margin-bottom: 2px; color: #38BDF8;'>Pannello SaaS</h3>"
    "<p style='font-size: 0.8rem; color: #94A3B8; margin-top: 0;'>Progetto L-31 · Traccia PW 28</p>",
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    "Navigazione",
    [
        "Panoramica",
        "Analisi K & Silhouette",
        "Scatter 3D",
        "Centroidi & Descrizioni",
        "Top 10 Clienti",
        "Predizione",
    ],
    index=0,
)

# Filtri clienti: valgono per Panoramica e Scatter 3D. df_cust resta invariato.
st.sidebar.markdown("<hr style='border-top: 1px solid #1E293B; margin: 15px 0;'>", unsafe_allow_html=True)
st.sidebar.subheader("Filtri clienti")
st.sidebar.caption("I filtri si applicano alle viste Panoramica e Scatter 3D.")

zone_options: list[str] = (
    sorted(df_cust["zona"].dropna().astype(str).unique().tolist()) if "zona" in df_cust.columns else []
)
zone_sel = st.sidebar.multiselect("Zona", zone_options, default=zone_options, key="filtro_zona")

piani_presenti: set[str] = (
    set(df_cust["piano_abbonamento"].dropna().astype(str)) if "piano_abbonamento" in df_cust.columns else set()
)
# Piani nell'ordine Starter, Professional, Enterprise; eventuali altri piani in coda.
piani_options: list[str] = [p for p in PLAN_ORDER if p in piani_presenti] + sorted(piani_presenti - set(PLAN_ORDER))
piani_sel = st.sidebar.multiselect(
    "Piano di abbonamento", piani_options, default=piani_options, key="filtro_piano"
)

signup_dates = (
    pd.to_datetime(df_cust["signup_date"], errors="coerce")
    if "signup_date" in df_cust.columns
    else pd.Series(dtype="datetime64[ns]")
)
periodo: tuple[date, date] | None = None
periodo_completo: tuple[date, date] | None = None
if signup_dates.notna().any():
    periodo_completo = (signup_dates.min().date(), signup_dates.max().date())
    periodo_input = st.sidebar.date_input(
        "Periodo di iscrizione",
        value=periodo_completo,
        min_value=periodo_completo[0],
        max_value=periodo_completo[1],
        format="DD/MM/YYYY",
        key="filtro_periodo",
    )
    periodo = normalize_period(periodo_input, *periodo_completo)

df_filtered = apply_customer_filters(df_cust, zone_sel, piani_sel, periodo)
filtri_attivi = (
    set(zone_sel) != set(zone_options)
    or set(piani_sel) != set(piani_options)
    or periodo != periodo_completo
)

st.sidebar.markdown("<hr style='border-top: 1px solid #1E293B; margin: 15px 0;'>", unsafe_allow_html=True)
st.sidebar.caption(f"Backend API: `{API_BASE_URL}`")
if st.sidebar.button("Ricarica Dati API", width="stretch"):
    st.cache_data.clear()
    st.rerun()

# Vista 1: Panoramica
if page == "Panoramica":
    st.header("Panoramica della Segmentazione Clientela")

    c1, c2, c3, c4 = st.columns(4)
    total_customers = metrics.get("n_samples", len(df_cust))
    c1.metric("Clienti Validi", f"{total_customers:,}")
    c2.metric("K Ottimale", metrics.get("k_selected", 4))
    sil_score = metrics.get("silhouette_score")
    c3.metric("Silhouette Score", f"{sil_score:.4f}" if sil_score is not None else "N/A")
    ari_score = metrics.get("stability_ari_mean")
    c4.metric("Stabilità ARI (5 run)", f"{ari_score:.4f}" if ari_score is not None else "N/A")

    # I KPI restano globali: sono metriche del modello addestrato su tutti i clienti.
    st.markdown(
        f"Clienti mostrati con i filtri attivi: **{len(df_filtered):,}** su {len(df_cust):,} "
        "(K, Silhouette e ARI si riferiscono al modello su tutti i clienti)"
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Profili medi e numerosità dei segmenti
    st.subheader("Riepilogo Segmenti S1–S4")
    profiles = metrics.get("profiles", {})
    if profiles:
        df_p = pd.DataFrame(list(profiles.values()))
        col_prof, col_bar = st.columns([1.1, 1.0], vertical_alignment="top")

        with col_prof:
            st.markdown("**Caratteristiche Medie per Segmento:**")
            display_cols = [
                c
                for c in [
                    "segmento",
                    "count",
                    "percentage",
                    "frequency_mean",
                    "recency_mean",
                    "total_spent_mean",
                    "top_piano",
                    "top_zona",
                ]
                if c in df_p.columns
            ]
            st.dataframe(
                df_p[display_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "segmento": st.column_config.TextColumn("Segmento"),
                    "count": st.column_config.NumberColumn("N. Clienti"),
                    "percentage": st.column_config.TextColumn("Percentuale"),
                    "frequency_mean": st.column_config.NumberColumn("Freq. Media", format="%.2f"),
                    "recency_mean": st.column_config.NumberColumn("Recency Media (gg)", format="%.1f"),
                    "total_spent_mean": st.column_config.NumberColumn("Spesa Media", format="€ %.2f"),
                    "top_piano": st.column_config.TextColumn("Piano Popolare"),
                    "top_zona": st.column_config.TextColumn("Zona Principale"),
                },
            )

        with col_bar:
            fig_bar = px.bar(
                df_p,
                x="segmento",
                y="count",
                color="segmento",
                text="count",
                title="Distribuzione Numerica Clienti per Segmento",
                color_discrete_map=COLOR_MAP,
                category_orders={"segmento": ["S1", "S2", "S3", "S4"]},
                labels={"segmento": "Segmento", "count": "Numero Clienti"},
            )
            fig_bar.update_traces(textposition="outside", textfont=dict(color="#F8FAFC"))
            format_plotly_figure(fig_bar, height=300)
            style_2d_axes(fig_bar)
            st.plotly_chart(fig_bar, width="stretch")

    st.markdown("<hr style='border: 0; border-top: 1px solid #1E293B; margin: 20px 0;'>", unsafe_allow_html=True)

    # Distribuzione delle feature per segmento
    st.subheader("Distribuzione Comportamentale delle Feature per Segmento")
    st.markdown(
        "Analisi della dispersione per ciascuna delle quattro feature fondamentali (`total_spent`, `recency`, "
        "`frequency`, `tenure_days`) suddivise per segmento `S1–S4`."
    )

    chart_type = st.segmented_control(
        "Modalità di visualizzazione:",
        ["Box Plot", "Istogrammi Sovrapposti"],
        default="Box Plot",
    )
    # segmented_control restituisce None se l'utente deseleziona l'opzione attiva.
    chart_type = chart_type or "Box Plot"

    features_info = [
        ("total_spent", "Spesa Totale (€)", "€ %.2f"),
        ("recency", "Recency (giorni dall'ultima attività)", "%.1f gg"),
        ("frequency", "Frequenza (transazioni / 12 settimane)", "%.1f"),
        ("tenure_days", "Anzianità Account (giorni di iscrizione)", "%.0f gg"),
    ]

    # Box plot e istogrammi usano i clienti filtrati; senza clienti i grafici non vengono disegnati.
    if df_filtered.empty:
        st.info("Nessun cliente corrisponde ai filtri selezionati")

    col_g1, col_g2 = st.columns(2)

    for idx, (col_name, label_title, _) in enumerate(features_info):
        target_col = col_g1 if idx % 2 == 0 else col_g2
        with target_col:
            if col_name in df_filtered.columns and not df_filtered.empty:
                if chart_type == "Box Plot":
                    fig_dist = px.box(
                        df_filtered,
                        x="segmento",
                        y=col_name,
                        color="segmento",
                        color_discrete_map=COLOR_MAP,
                        category_orders={"segmento": ["S1", "S2", "S3", "S4"]},
                        points="outliers",
                        title=f"Distribuzione: {label_title}",
                        labels={"segmento": "Segmento", col_name: label_title},
                    )
                else:
                    fig_dist = px.histogram(
                        df_filtered,
                        x=col_name,
                        color="segmento",
                        barmode="overlay",
                        opacity=0.6,
                        marginal="box",
                        color_discrete_map=COLOR_MAP,
                        category_orders={"segmento": ["S1", "S2", "S3", "S4"]},
                        title=f"Istogramma: {label_title}",
                        labels={"segmento": "Segmento", col_name: label_title},
                    )

                format_plotly_figure(fig_dist, height=360)
                style_2d_axes(fig_dist)
                st.plotly_chart(fig_dist, width="stretch")

# Vista 2: Analisi K & Silhouette
elif page == "Analisi K & Silhouette":
    st.header("Analisi Ottimizzazione Cluster K & Silhouette")
    st.markdown(
        "Per scegliere il numero di cluster `K` si confrontano i valori da 2 a 8 con due criteri. "
        "Il **metodo del gomito** guarda l'inerzia intra-cluster (WCSS) e prende il K più lontano dalla retta "
        "che unisce gli estremi della curva. La **Silhouette** misura quanto ogni cliente è vicino al proprio "
        "cluster rispetto agli altri."
    )

    k_evals = metrics.get("k_evaluations", [])
    if k_evals:
        df_e = pd.DataFrame(k_evals)

        col_tbl, col_plot = st.columns([1.0, 1.6], vertical_alignment="top")

        with col_tbl:
            st.markdown("**Metriche di Valutazione per K:**")
            st.dataframe(
                df_e,
                width="stretch",
                hide_index=True,
                column_config={
                    "k": st.column_config.NumberColumn("Cluster K"),
                    "inertia": st.column_config.NumberColumn("Inerzia WCSS", format="%.2f"),
                    "silhouette_score": st.column_config.NumberColumn("Silhouette Score", format="%.4f"),
                },
            )
            elbow_val = metrics.get("elbow_k", 4)
            k_sel_val = metrics.get("k_selected", 4)
            sil_k_val = metrics.get("silhouette_score")
            sil_k_str = f"{sil_k_val:.4f}" if sil_k_val is not None else "N/A"
            st.info(
                f"**Verdetto Pipeline:**\n"
                f"- **Elbow K identificato:** `{elbow_val}`\n"
                f"- **K selezionato per segmentazione:** `{k_sel_val}`\n"
                f"- **Silhouette a K={k_sel_val}:** `{sil_k_str}`"
            )

        with col_plot:
            fig_comb = make_subplots(specs=[[{"secondary_y": True}]])
            fig_comb.add_trace(
                go.Scatter(
                    x=df_e["k"],
                    y=df_e["inertia"],
                    name="Inerzia WCSS (Elbow)",
                    mode="lines+markers",
                    line=dict(color="#38BDF8", width=3),
                    marker=dict(size=8, color="#38BDF8"),
                ),
                secondary_y=False,
            )
            fig_comb.add_trace(
                go.Scatter(
                    x=df_e["k"],
                    y=df_e["silhouette_score"],
                    name="Silhouette Score",
                    mode="lines+markers",
                    line=dict(color="#10B981", width=3, dash="dash"),
                    marker=dict(size=8, color="#10B981"),
                ),
                secondary_y=True,
            )

            # Linea verticale sul K selezionato
            fig_comb.add_vline(
                x=k_sel_val,
                line_dash="dot",
                line_color="#F59E0B",
                line_width=2,
                annotation_text=f"K={k_sel_val} Scelto",
                annotation_position="top left",
                annotation_font_color="#F59E0B",
            )

            fig_comb.update_layout(
                title=dict(
                    text=f"Curva di Inerzia (WCSS) & Silhouette vs K (Elbow={elbow_val}, K={k_sel_val})",
                    font=dict(color="#F8FAFC", size=15),
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F8FAFC"),
                height=450,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.05,
                    xanchor="center",
                    x=0.5,
                    bgcolor="rgba(19, 26, 42, 0.6)",
                    bordercolor="#1E293B",
                ),
            )
            fig_comb.update_xaxes(title_text="Numero di Cluster (K)", dtick=1, gridcolor="#1E293B")
            fig_comb.update_yaxes(title_text="Inerzia WCSS", secondary_y=False, gridcolor="#1E293B")
            fig_comb.update_yaxes(title_text="Silhouette Score", secondary_y=True, gridcolor="rgba(0,0,0,0)")

            st.plotly_chart(fig_comb, width="stretch")

# Vista 3: Scatter 3D
elif page == "Scatter 3D":
    st.header("Visualizzazione Tridimensionale dei Cluster S1–S4")
    st.markdown(
        "Esplorazione spaziale 3D dei clienti mappati nelle tre direzioni comportamentali primarie: "
        "**Recency** (asse X), **Frequency** (asse Y) e **Total Spent** (asse Z). "
        "Ogni segmento adotta la palette cromatica dedicata."
    )

    required_3d = {"recency", "frequency", "total_spent", "segmento"}
    if df_filtered.empty:
        st.info("Nessun cliente corrisponde ai filtri selezionati")
    elif required_3d.issubset(df_filtered.columns):
        hover_features = [
            c
            for c in ["customer_id", "nome_cognome", "churn_risk", "rischio_churn", "piano_abbonamento", "zona"]
            if c in df_filtered.columns
        ]

        fig3d = px.scatter_3d(
            df_filtered,
            x="recency",
            y="frequency",
            z="total_spent",
            color="segmento",
            color_discrete_map=COLOR_MAP,
            category_orders={"segmento": ["S1", "S2", "S3", "S4"]},
            hover_data=hover_features,
            labels={
                "recency": "Recency (gg)",
                "frequency": "Frequency",
                "total_spent": "Total Spent (€)",
                "segmento": "Segmento",
            },
        )

        fig3d.update_traces(
            marker=dict(size=4.5, opacity=0.85, line=dict(width=0.5, color="#1E293B"))
        )

        fig3d.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            scene=dict(
                bgcolor="rgba(0,0,0,0)",
                xaxis=dict(
                    backgroundcolor="rgba(19, 26, 42, 0.45)",
                    gridcolor="#1E293B",
                    showbackground=True,
                    title_text="Recency (gg)",
                    tickfont=dict(color="#94A3B8"),
                    title_font=dict(color="#F8FAFC"),
                ),
                yaxis=dict(
                    backgroundcolor="rgba(19, 26, 42, 0.45)",
                    gridcolor="#1E293B",
                    showbackground=True,
                    title_text="Frequency",
                    tickfont=dict(color="#94A3B8"),
                    title_font=dict(color="#F8FAFC"),
                ),
                zaxis=dict(
                    backgroundcolor="rgba(19, 26, 42, 0.45)",
                    gridcolor="#1E293B",
                    showbackground=True,
                    title_text="Total Spent (€)",
                    tickfont=dict(color="#94A3B8"),
                    title_font=dict(color="#F8FAFC"),
                ),
            ),
            font=dict(color="#F8FAFC"),
            height=650,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(
                bgcolor="rgba(19, 26, 42, 0.7)",
                bordercolor="#1E293B",
                borderwidth=1,
                font=dict(color="#F8FAFC"),
            ),
        )

        st.plotly_chart(fig3d, width="stretch")

        # Scatter 2D: spesa totale su scala logaritmica, così i clienti con spesa bassa restano distinguibili.
        st.subheader("Recency e spesa totale")
        fig2d = px.scatter(
            df_filtered,
            x="recency",
            y="total_spent",
            color="segmento",
            color_discrete_map=COLOR_MAP,
            category_orders={"segmento": ["S1", "S2", "S3", "S4"]},
            hover_data=hover_features,
            log_y=True,
            labels={
                "recency": "Recency (giorni dall'ultima interazione)",
                "total_spent": "Spesa totale (€, scala logaritmica)",
                "segmento": "Segmento",
            },
        )
        fig2d.update_traces(marker=dict(size=7, opacity=0.8, line=dict(width=0.5, color="#1E293B")))
        format_plotly_figure(fig2d, height=450)
        style_2d_axes(fig2d)
        st.plotly_chart(fig2d, width="stretch")
    else:
        st.warning("Mancano le colonne recency, frequency, total_spent o segmento: lo scatter 3D non si può disegnare.")

# Vista 4: Centroidi & Descrizioni
elif page == "Centroidi & Descrizioni":
    st.header("Centroidi & Profili Qualitativi dei Segmenti S1–S4")
    st.markdown(
        "Caratterizzazione dettagliata dei 4 profili identificati dalla pipeline non supervisionata. "
        "Include il **Radar Chart** comparativo basato sui centroidi standardizzati."
    )

    seg_descriptions = metrics.get("segment_descriptions", {})
    if seg_descriptions:
        st.subheader("Profili Operativi dei Segmenti")
        card_cols = st.columns(2)
        for i, (seg_key, desc_text) in enumerate(seg_descriptions.items()):
            col_target = card_cols[i % 2]
            seg_color = COLOR_MAP.get(seg_key, "#38BDF8")
            seg_info = SEGMENT_ACTIONS.get(seg_key, {})
            with col_target:
                st.markdown(
                    f"""
                    <div style="background-color: #131A2A; border-left: 5px solid {seg_color}; border-radius: 8px; padding: 16px; margin-bottom: 14px; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                            <h4 style="margin: 0; color: {seg_color}; font-size: 1.1rem; font-weight: 700;">{seg_key} — {seg_info.get('title', '')}</h4>
                            <span style="font-size: 0.78rem; background-color: rgba(255,255,255,0.06); padding: 3px 8px; border-radius: 4px; color: #94A3B8;">Rischio: <b>{seg_info.get('risk_level', '')}</b></span>
                        </div>
                        <p style="margin: 0; font-size: 0.9rem; color: #CBD5E1; line-height: 1.45;">{desc_text}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("Confronto Profili Centroidali (Radar Chart)")
    centroids_scaled = metrics.get("centroids_scaled", {})
    if centroids_scaled:
        feature_keys = ["age", "tenure_days", "total_spent", "recency", "frequency"]
        feature_labels = ["Età (Age)", "Anzianità (Tenure)", "Spesa Totale (Spent)", "Recency", "Frequenza (Frequency)"]
        # Ripeto il primo punto in coda per chiudere il poligono del radar.
        categories_closed = feature_labels + [feature_labels[0]]

        fig_radar = go.Figure()

        for seg_id in ["S1", "S2", "S3", "S4"]:
            if seg_id in centroids_scaled:
                vals = [centroids_scaled[seg_id].get(k, 0.0) for k in feature_keys]
                vals_closed = vals + [vals[0]]
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=vals_closed,
                        theta=categories_closed,
                        name=f"{seg_id}: {SEGMENT_NAMES.get(seg_id, '')}",
                        line=dict(color=COLOR_MAP.get(seg_id, "#38BDF8"), width=2.5),
                        fill="toself",
                        opacity=0.3,
                    )
                )

        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, gridcolor="#1E293B", linecolor="#1E293B", tickfont=dict(color="#94A3B8", size=10)),
                angularaxis=dict(gridcolor="#1E293B", linecolor="#1E293B", tickfont=dict(color="#F8FAFC", size=12)),
                bgcolor="rgba(0,0,0,0)",
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC"),
            height=520,
            margin=dict(l=40, r=40, t=30, b=40),
            legend=dict(font=dict(color="#F8FAFC"), orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5, bgcolor="rgba(19, 26, 42, 0.7)", bordercolor="#1E293B"),
        )
        st.plotly_chart(fig_radar, width="stretch")

    col_tr, col_ts = st.columns(2)
    with col_tr:
        st.subheader("Centroidi Reali (Unscaled)")
        c_real = metrics.get("centroids_real", {})
        if c_real:
            df_cr = pd.DataFrame(c_real).T
            df_cr.index.name = "Segmento"
            st.dataframe(
                df_cr,
                width="stretch",
                column_config={
                    "age": st.column_config.NumberColumn("Età Media", format="%.2f"),
                    "tenure_days": st.column_config.NumberColumn("Tenure Media (gg)", format="%.2f"),
                    "total_spent": st.column_config.NumberColumn("Spesa Media", format="€ %.2f"),
                    "recency": st.column_config.NumberColumn("Recency Media (gg)", format="%.2f"),
                    "frequency": st.column_config.NumberColumn("Frequenza Media", format="%.2f"),
                },
            )

    with col_ts:
        st.subheader("Centroidi Standardizzati (Z-Score)")
        if centroids_scaled:
            df_cs = pd.DataFrame(centroids_scaled).T
            df_cs.index.name = "Segmento"
            st.dataframe(
                df_cs,
                width="stretch",
                column_config={
                    "age": st.column_config.NumberColumn("Età Scalata", format="%.4f"),
                    "tenure_days": st.column_config.NumberColumn("Tenure Scalata", format="%.4f"),
                    "total_spent": st.column_config.NumberColumn("Spesa Scalata", format="%.4f"),
                    "recency": st.column_config.NumberColumn("Recency Scalata", format="%.4f"),
                    "frequency": st.column_config.NumberColumn("Frequenza Scalata", format="%.4f"),
                },
            )

# Vista 5: Top 10 Clienti
elif page == "Top 10 Clienti":
    st.header("Top 10 Clienti per Segmento")
    st.markdown(
        "Esplorazione dei clienti più rappresentativi per ciascun cluster, comprensivi di feature normalizzate "
        "e calcolo del rischio churn individuale stimato."
    )

    selected_seg = st.segmented_control(
        "Seleziona Segmento:",
        ["S1", "S2", "S3", "S4"],
        default="S1",
    )
    selected_seg = selected_seg or "S1"  # None se l'utente deseleziona il segmento

    # La classifica arriva da clustering_metrics.json ed è globale: i filtri non la cambiano.
    if filtri_attivi:
        st.caption("Classifica calcolata su tutti i clienti, i filtri non si applicano")

    seg_info = SEGMENT_ACTIONS.get(selected_seg, {})
    st.info(
        f"**{selected_seg} — {seg_info.get('title', '')}**\n\n"
        f"Azione strategica raccomandata: {seg_info.get('strategy', '')}"
    )

    top10_dict = metrics.get("top10_by_segment", {})
    top10_records = top10_dict.get(selected_seg, [])

    # Se le metriche non contengono la classifica, mostro i primi 10 clienti del segmento
    # nell'ordine del dataset.
    if not top10_records and not df_cust.empty:
        df_sub = df_cust[df_cust["segmento"] == selected_seg]
        top10_records = df_sub.head(10).to_dict(orient="records")

    if top10_records:
        df_top10 = pd.DataFrame(top10_records)

        col_cfg: dict[str, Any] = {
            "total_spent": st.column_config.NumberColumn(
                "Spesa Totale",
                format="€ %.2f",
                help="Spesa complessiva del cliente, in euro",
            ),
            "churn_risk": st.column_config.ProgressColumn(
                "Rischio Churn",
                min_value=0.0,
                max_value=1.0,
                format="%.2f",
                help="Vicinanza al centroide di S3 (At-Risk): 1 sul centroide, 0 alla distanza massima osservata in training. Non è una probabilità.",
            ),
            "customer_id": st.column_config.TextColumn("ID Cliente"),
            "nome_cognome": st.column_config.TextColumn("Nome"),
            "age": st.column_config.NumberColumn("Età"),
            "tenure_days": st.column_config.NumberColumn("Tenure (gg)"),
            "recency": st.column_config.NumberColumn("Recency (gg)", format="%.1f"),
            "frequency": st.column_config.NumberColumn("Frequenza", format="%.1f"),
            "piano_abbonamento": st.column_config.TextColumn("Piano"),
            "zona": st.column_config.TextColumn("Zona"),
            "rischio_churn": st.column_config.TextColumn("Livello"),
            "segmento": st.column_config.TextColumn("Segmento"),
        }

        st.dataframe(
            df_top10,
            column_config=col_cfg,
            width="stretch",
            hide_index=True,
        )
    else:
        st.warning(f"Nessun cliente nel segmento {selected_seg}.")

# Vista 6: Predizione
elif page == "Predizione":
    st.header("Predizione Segmento & Stima Rischio Churn")
    st.markdown(
        "Inserisci i dati comportamentali del cliente da valutare. Il modulo invia una richiesta HTTP `POST` "
        f"all'endpoint `{API_BASE_URL}/api/predict` con tutti e 5 i campi obbligatori "
        "(`age`, `tenure_days`, `total_spent`, `recency`, `frequency`), restituendo il segmento stimato e "
        "il livello di rischio churn con relativa azione operativa."
    )

    with st.form("prediction_form"):
        col_f1, col_f2 = st.columns(2)

        with col_f1:
            age = st.number_input(
                "Età anagrafica (age)",
                min_value=18,
                max_value=100,
                value=35,
                step=1,
                help="Tra 18 e 100 anni",
            )
            tenure_days = st.number_input(
                "Anzianità account in giorni (tenure_days)",
                min_value=0,
                max_value=3000,
                value=120,
                step=1,
                help="Giorni trascorsi dall'iscrizione. Non può essere minore di recency.",
            )
            total_spent = st.number_input(
                "Spesa totale accumulata in € (total_spent)",
                min_value=0.0,
                max_value=50000.0,
                value=850.50,
                step=25.0,
                format="%.2f",
                help="Spesa complessiva del cliente, in euro",
            )

        with col_f2:
            recency = st.number_input(
                "Giorni dall'ultimo accesso/attività (recency)",
                min_value=0.0,
                max_value=2000.0,
                value=15.0,
                step=1.0,
                format="%.1f",
                help="Giorni trascorsi dall'ultima interazione. Non può superare tenure_days.",
            )
            frequency = st.number_input(
                "Transazioni nelle ultime 12 settimane (frequency)",
                min_value=0.0,
                max_value=200.0,
                value=12.0,
                step=1.0,
                format="%.1f",
                help="Numero di transazioni nelle ultime 12 settimane",
            )

        submit_btn = st.form_submit_button(
            "Elabora Predizione Profilo",
            type="primary",
            width="stretch",
        )

    if submit_btn:
        # Lo stesso controllo è nel validatore di /api/predict: ripeterlo qui mostra
        # l'errore senza chiamare le API.
        if tenure_days < recency:
            st.error(
                "**Dati incoerenti:** `tenure_days` ("
                f"{tenure_days}) non può essere minore di `recency` ({recency:.1f}): un cliente non può essere "
                "inattivo da più tempo di quanto sia iscritto."
            )
        else:
            payload = [
                {
                    "age": int(age),
                    "tenure_days": int(tenure_days),
                    "total_spent": float(total_spent),
                    "recency": float(recency),
                    "frequency": float(frequency),
                }
            ]

            try:
                with st.spinner("Interrogazione backend FastAPI POST /api/predict..."):
                    resp = requests.post(
                        f"{API_BASE_URL}/api/predict",
                        json=payload,
                        timeout=10,
                    )

                if resp.status_code == 200:
                    pred_res = resp.json()["predictions"][0]
                    predicted_seg = pred_res["segmento"]
                    churn_risk_val = float(pred_res["churn_risk"])
                    rischio_label = pred_res["rischio_churn"]

                    action_meta = SEGMENT_ACTIONS.get(
                        predicted_seg,
                        {
                            "title": f"Segmento {predicted_seg}",
                            "strategy": "Monitorare il cliente secondo i protocolli standard.",
                            "risk_level": rischio_label,
                            "color": "#38BDF8",
                        },
                    )
                    pred_color = COLOR_MAP.get(predicted_seg, "#38BDF8")
                    # Indice tra 0 e 1 con quattro decimali e la virgola (es. 0,4567).
                    churn_risk_str = f"{churn_risk_val:.4f}".replace(".", ",")

                    st.markdown(
                        f"""
                        <div style="background-color: #131A2A; border: 2px solid {pred_color}; border-radius: 12px; padding: 22px; margin-top: 20px; margin-bottom: 18px; box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);">
                            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 16px;">
                                <div>
                                    <span style="background-color: {pred_color}; color: #0B0F19; font-weight: 800; font-size: 0.8rem; padding: 4px 10px; border-radius: 6px; text-transform: uppercase;">
                                        Segmento Predetto
                                    </span>
                                    <h2 style="margin: 8px 0 0 0; color: #F8FAFC; font-weight: 700;">
                                        {predicted_seg} — {action_meta['title']}
                                    </h2>
                                </div>
                                <div style="text-align: right;">
                                    <span style="font-size: 0.85rem; color: #94A3B8;">Stato Churn</span>
                                    <div style="font-size: 1.5rem; font-weight: 800; color: {pred_color};">
                                        {rischio_label}
                                    </div>
                                </div>
                            </div>
                            <div style="margin-bottom: 6px;">
                                <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                                    <span style="font-size: 0.9rem; color: #94A3B8; font-weight: 600;">Indice di rischio churn (vicinanza a S3):</span>
                                    <span style="font-size: 0.95rem; font-weight: 700; color: #F8FAFC;">{churn_risk_str}</span>
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # st.progress accetta solo valori tra 0 e 1.
                    st.progress(min(max(churn_risk_val, 0.0), 1.0))

                    st.markdown(
                        f"""
                        <div style="background-color: rgba(30, 41, 59, 0.6); border-left: 4px solid {pred_color}; padding: 16px; border-radius: 0 8px 8px 0; margin-top: 14px;">
                            <h4 style="margin: 0 0 6px 0; color: #F8FAFC; font-size: 1.05rem;">Azione Operativa Consigliata</h4>
                            <p style="margin: 0; color: #CBD5E1; font-size: 0.95rem; line-height: 1.5;">
                                {action_meta['strategy']}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.error(
                        f"Le API hanno risposto con il codice di errore {resp.status_code}: {resp.text}"
                    )
            except Exception as exc:
                st.error(
                    f"Errore nella comunicazione con il backend FastAPI: `{exc}`\n\n"
                    "Verificare che il server sia avviato (`uvicorn src.api:app --host 127.0.0.1 --port 8000`)."
                )



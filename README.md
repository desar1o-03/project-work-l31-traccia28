# Segmentazione clienti per una startup SaaS B2B

Elaborato del Project Work per il corso di laurea in Informatica per le aziende digitali (L-31), traccia PW 28.

Il progetto divide in quattro segmenti (S1–S4) i clienti di una startup SaaS B2B con K-Means (K = 4), su un dataset sintetico di 500 record con data di riferimento `2026-12-01`. Un backend FastAPI espone modello e risultati come API REST. La dashboard Streamlit legge tutto attraverso queste API e non accede direttamente ai file del modello.

## Struttura del repository

```text
project-work-l31/
├── .streamlit/
│   └── config.toml             # Tema della dashboard Streamlit
├── data/
│   ├── customers_raw.csv       # Dataset sintetico grezzo (500 record)
│   ├── customers_cleaned.csv   # Dataset filtrato e pulito (479 record)
│   └── ground_truth.csv        # Profili latenti di riferimento (uso diagnostico)
├── models/
│   ├── kmeans_model.joblib     # Modello K-Means serializzato
│   ├── scaler.joblib           # StandardScaler addestrato sulle 5 feature
│   ├── clustering_metrics.json # Metriche, centroidi e mappatura S1–S4
│   └── segmented_customers.csv # Clienti segmentati con indice churn_risk
├── report/
│   └── figures/
│       ├── gomito_silhouette.png
│       ├── cluster_rfm_scatter.png
│       └── profili_segmenti.png
├── src/
│   ├── __init__.py
│   ├── api.py                  # Backend REST FastAPI (porta 8000)
│   ├── app.py                  # Dashboard Streamlit (porta 8501)
│   ├── clustering.py           # Clustering K-Means, scelta di K e metriche
│   ├── data_preprocess.py      # Pulizia, imputazione e standardizzazione
│   └── generate_data.py        # Generatore sintetico (500 record, seed 42)
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py        # Suite pytest (26 test)
├── .coveragerc                 # Configurazione pytest-cov
├── .gitignore
├── config.py                   # Percorsi, soglie e parametri centralizzati
├── pytest.ini                  # Configurazione di pytest
├── requirements.txt            # Dipendenze Python
└── README.md
```

## Risultati principali

Valori tratti da `models/clustering_metrics.json`, generato con `SEED = 42` e `DATA_RIFERIMENTO = 2026-12-01`:

- Clienti validi: 479 su 500 (21 record esclusi perché hanno più del 5% di campi mancanti)
- Numero di cluster: K = 4, che coincide con il gomito della curva di inerzia (K valutati da 2 a 8)
- Silhouette Score: 0,4442
- Inerzia (WCSS): 516,92
- Stabilità ARI media: 1,0 (su 5 seed alternativi)

I clienti si distribuiscono così: 127 in S1 (Early Adopters, 26,51%), 137 in S2 (Regular Users, 28,60%), 136 in S3 (At-Risk, 28,39%) e 79 in S4 (Churned, 16,49%).

## Installazione ed esecuzione

Dalla cartella principale del progetto, con Python 3.11 o superiore (meglio in un ambiente virtuale):

1. Installare le dipendenze:
   ```bash
   pip install -r requirements.txt
   ```

2. Generare il dataset sintetico (500 record):
   ```bash
   python -m src.generate_data
   ```

3. Addestrare il modello e aggiornare metriche e grafici:
   ```bash
   python -m src.clustering
   ```

4. Avviare il backend FastAPI sulla porta 8000:
   ```bash
   uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
   ```

5. In un secondo terminale, avviare la dashboard Streamlit:
   ```bash
   streamlit run src/app.py
   ```

6. Eseguire i 26 test automatici con il calcolo della copertura (90% complessivo sui moduli in `src`; `.coveragerc` esclude la dashboard `app.py`):
   ```bash
   python -m pytest tests/test_pipeline.py --cov=src --cov-report=term-missing -v
   ```

Alcuni test riaddestrano la pipeline e riscrivono i file in `data/`, `models/` e `report/figures/`. Per tornare alla versione del repository: `git checkout -- data models report`.

## Endpoint REST

Il backend risponde su `http://127.0.0.1:8000`. La documentazione OpenAPI interattiva è su `/docs`.

| Metodo | Endpoint | Descrizione | Parametri |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | Verifica dello stato del servizio e della disponibilità del modello | — |
| `GET` | `/api/metrics` | Metriche di clustering e profili dei segmenti S1–S4 | — |
| `GET` | `/api/customers` | Elenco dei clienti segmentati con filtri opzionali e un limite sul numero di risultati (`limit`) | `segmento`, `zona`, `rischio_churn`, `piano_abbonamento`, `limit` |
| `POST` | `/api/customers` | Caricamento CSV clienti, validazione (minimo 20 righe valide dopo lo scarto dei record con >5% NaN) e riaddestramento | `file` (CSV multipart) |
| `POST` | `/api/predict` | Classificazione singola o batch (1–500 record) con segmento assegnato e indice `churn_risk` | Array JSON con i 5 parametri quantitativi |
| `POST` | `/api/train` | Riesecuzione completa della pipeline di clustering su `data/customers_raw.csv` | — |

## Scelte metodologiche

### Spazio delle feature (5 dimensioni)
K-Means lavora su cinque variabili standardizzate con lo Z-score: `recency`, `frequency` (numero di transazioni nelle ultime 12 settimane), `total_spent`, `age` e `tenure_days`. Con le sole tre variabili RFM i cluster sarebbero più separati: a K = 4 la Silhouette è 0,6328, contro 0,4442 nello spazio a cinque dimensioni. Ho aggiunto età e anzianità contrattuale perché descrivono meglio il ciclo di vita dei clienti SaaS B2B. `POST /api/predict` richiede tutte e cinque le feature, perché lo `StandardScaler` e il modello sono addestrati su queste cinque colonne.

### Gestione dei valori mancanti
Nel dataset grezzo manca l'1,80% dei valori sulle cinque feature numeriche (45 celle su 2.500) e l'1,24% sull'intero dataset (62 celle su 5.000). Il generatore parte da un tasso nominale del 2,5%, ma una parte dei valori mancanti finisce nelle colonne categoriche.

Prima dell'imputazione, la pipeline scarta i record con più del 5% di campi mancanti sulle dieci colonne. Con dieci colonne basta un solo campo vuoto per superare la soglia, e restano 479 clienti su 500: ho preferito perdere 21 record piuttosto che stimarne i valori. La mediana serve poi per quattro delle cinque anomalie negative, che il preprocessing trasforma in valori mancanti; la quinta, su `tenure_days`, viene ricalcolata da `signup_date`.

### Indice di rischio (`churn_risk`)
`churn_risk` misura quanto un cliente è vicino al centroide di S3 (At-Risk) nello spazio standardizzato a cinque dimensioni: `churn_risk = 1 - d / d_max`, dove `d` è la distanza euclidea dal centroide e `d_max` è la distanza massima osservata in training (4,648609). L'indice vale 1 sul centroide e 0 alla distanza massima; in predizione si usa lo stesso `d_max` e il risultato viene limitato a `[0, 1]`. Il livello `rischio_churn` è Basso fino a 0,25, Medio fino a 0,50, Alto fino a 0,75 e Critico oltre.

È un indice geometrico che serve a decidere a quali clienti dare priorità nelle azioni di retention. Non è una probabilità calibrata da un modello supervisionato.

## Riproducibilità e dati

`SEED = 42` e la data di riferimento `2026-12-01` sono fissati in `config.py`: rieseguendo generatore e pipeline con le stesse versioni delle librerie si ottengono gli stessi dati e lo stesso modello. I dati sono sintetici e non contengono informazioni personali reali. Il progetto ha finalità didattiche.

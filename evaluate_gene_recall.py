"""
evaluate_gene_recall.py

Dossier autonome, pense pour tourner A L'HOPITAL (pas avant - les donnees
hopital n'existent que la-bas). Question posee : "pour chaque patient
hopital dont on connait le gene causal, quand on cherche ses voisins les
plus similaires (parmi TOUS les patients disponibles - hopital ET
SHEPHERD reunis), retrouve-t-on des patients qui partagent ce meme gene,
et est-ce que ces bons voisins viennent de la cohorte hopital elle-meme
ou de SHEPHERD ?"

PRINCIPE : POOL DE VOISINS HOPITAL + SHEPHERD, MAIS EVALUATION SUR
L'HOPITAL SEULEMENT
------------------------------------------------------------------------
- Les deux matrices binaires (hopital + SHEPHERD) sont alignees sur
  l'UNION de leurs colonnes HPO (terme absent d'un cote -> 0), puis
  empilees en une seule matrice "pool" : chaque patient (hopital ou
  SHEPHERD) peut donc etre le voisin de n'importe quel autre.
- Seuls les patients HOPITAL dont le gene causal est connu sont evalues
  (query). Les patients hopital sans gene connu et les patients SHEPHERD
  ne sont jamais des points de requete (on ne peut pas verifier un
  "meme gene" sans verite terrain), mais ils comptent comme voisins
  potentiels pour les autres.
- Chaque patient garde une colonne `source` ("hospital" ou "shepherd").
  Les resultats separent explicitement les voisins-du-meme-gene trouves
  cote hopital de ceux trouves cote SHEPHERD (hits_at_k_hospital vs
  hits_at_k_shepherd), en plus du total.

METRIQUES DE SIMILARITE (SIMILARITY_METHOD)
------------------------------------------------------------------------
- "cosine" : cosine_similarity sur la matrice binaire brute (pool entier).
- "resnik" : similarite semantique ontologique HPO (Resnik, via IC +
             MICA, IC calcule sur le pool entier), projetee au niveau
             patient puis cosine. Logique ontologique incluse directement
             ici (pas d'import croise), pour que ce dossier reste
             copiable/exportable tout seul.

L'AUTOENCODEUR N'EST PAS INCLUS POUR L'INSTANT (retire a la demande).

METRIQUE D'EVALUATION (Recall@k / Precision@k)
------------------------------------------------
Convention IR standard :
  - Pour chaque patient hopital i avec gene connu, on classe TOUS les
    autres patients du pool (hopital + SHEPHERD, lui-meme exclu) par
    distance croissante.
  - hits_at_k          = nb de voisins parmi les k plus proches qui
                          partagent le meme gene causal (toutes sources).
  - hits_at_k_hospital  = parmi ceux-la, combien viennent de la cohorte
                          hopital.
  - hits_at_k_shepherd  = parmi ceux-la, combien viennent de SHEPHERD.
  - total_relevant_i    = nb TOTAL d'autres patients du pool (hopital +
                          SHEPHERD) qui partagent ce gene.
  - precision@k = hits_at_k / k
  - recall@k    = hits_at_k / total_relevant_i
Un patient n'est evalue que si total_relevant_i >= 1.

STRUCTURE DE CE DOSSIER
--------------------------
similarity_metrics_eval/
    evaluate_gene_recall.py    <- ce fichier
    build_shepherd_sample.py   <- genere shepherd_binary_matrix.csv / shepherd_gene_labels.csv
                                   a partir de shepherd_patients_raw.csv, en priorisant les
                                   genes deja connus cote hopital (voir son propre docstring)
    requirements.txt           <- dependances (voir "uv" plus bas)
    data/
        hp.obo                        <- ontologie HPO (utilisee par "resnik")
        shepherd_patients_raw.csv     <- cohorte SHEPHERD brute complete (source pour build_shepherd_sample.py)
        hospital_binary_matrix.csv    <- matrice binaire patient x HPO, HOPITAL (a deposer a l'hopital)
        hospital_gene_labels.csv      <- patient_id, true_gene (vide/NaN si inconnu) (a deposer a l'hopital)
        shepherd_binary_matrix.csv    <- genere par build_shepherd_sample.py
        shepherd_gene_labels.csv      <- genere par build_shepherd_sample.py
    cache/     <- genere automatiquement (ancetres/IC/matrice Resnik)
    output/    <- genere automatiquement (resultats + plots)

ORDRE D'EXECUTION A L'HOPITAL
--------------------------------
    1. Deposer hospital_binary_matrix.csv + hospital_gene_labels.csv dans data/
    2. python build_shepherd_sample.py   (priorise les genes hopital, voir son docstring)
    3. python evaluate_gene_recall.py

ENVIRONNEMENT (uv, classique - pas de pyproject.toml)
--------------------------------------------------------
    cd similarity_metrics_eval
    uv venv
    source .venv/bin/activate          # .venv\\Scripts\\activate sous Windows
    uv pip install -r requirements.txt
    python evaluate_gene_recall.py

WHAT YOU NEED TO CHECK
--------------------------
- HOSPITAL_MATRIX_CSV / HOSPITAL_GENE_LABELS_CSV : le gene peut etre vide
  (NaN) pour la plupart des patients hopital (~379/1098 connus) - c'est
  attendu, ces patients sont quand meme inclus dans le pool comme voisins
  potentiels, juste jamais evalues comme query.
- SIMILARITY_METHOD : "cosine" ou "resnik".
- Cout memoire : la matrice de distance est n_total x n_total (hopital +
  SHEPHERD). Avec SHEPHERD complet (~42k) + hopital (~1k) ca fait
  ~43k x 43k x 8 octets ~= 14.8 Go en RAM. Sous-echantillonne SHEPHERD en
  amont si la machine ne suit pas (voir import_shepherd_dataset.py).
"""

import os
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import obonet
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# Config
# ============================================================

HOSPITAL_MATRIX_CSV = "data/hospital_binary_matrix.csv"
HOSPITAL_GENE_LABELS_CSV = "data/hospital_gene_labels.csv"

SHEPHERD_MATRIX_CSV = "data/shepherd_binary_matrix.csv"
SHEPHERD_GENE_LABELS_CSV = "data/shepherd_gene_labels.csv"

GENE_COLUMN = "true_gene"
ID_COLUMN = "patient_id"

SIMILARITY_METHOD = "cosine"  # "cosine" ou "resnik"

HPO_OBO_PATH = "data/hp.obo"
CACHE_DIR = "cache"

K_VALUES = [1, 5, 10, 20]

OUTPUT_DIR = "output"
OUT_SUMMARY = os.path.join(OUTPUT_DIR, f"gene_recall_summary_{SIMILARITY_METHOD}.csv")
OUT_PER_PATIENT = os.path.join(OUTPUT_DIR, f"gene_recall_per_patient_{SIMILARITY_METHOD}.csv")
OUT_PLOT = os.path.join(OUTPUT_DIR, f"gene_recall_plot_{SIMILARITY_METHOD}.png")


# ============================================================
# Chargement + fusion hopital / SHEPHERD
# ============================================================

def load_matrix(csv_path):
    df = pd.read_csv(csv_path, index_col=0)
    df.index = df.index.astype(str)
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0)
    return df


def load_labels(csv_path, id_column, gene_column):
    df = pd.read_csv(csv_path)
    df[id_column] = df[id_column].astype(str)
    return df.set_index(id_column)[gene_column]


def build_pool(hospital_matrix_csv, hospital_labels_csv,
                shepherd_matrix_csv, shepherd_labels_csv,
                id_column, gene_column):
    print(f"Chargement matrice hopital : {hospital_matrix_csv}")
    hosp_df = load_matrix(hospital_matrix_csv)
    print(f"  shape={hosp_df.shape}")

    print(f"Chargement matrice SHEPHERD : {shepherd_matrix_csv}")
    shep_df = load_matrix(shepherd_matrix_csv)
    print(f"  shape={shep_df.shape}")

    # Union des colonnes HPO : un terme absent d'un cote vaut 0 (pas
    # d'approximation - c'est exactement ce que "colonne absente" signifie
    # dans une matrice binaire de presence/absence).
    all_terms = sorted(set(hosp_df.columns) | set(shep_df.columns))
    hosp_df = hosp_df.reindex(columns=all_terms, fill_value=0)
    shep_df = shep_df.reindex(columns=all_terms, fill_value=0)
    print(f"Union des termes HPO : {len(all_terms)} colonnes "
          f"({len(hosp_df.columns) - len(set(hosp_df.columns) & set(shep_df.columns))} uniquement hopital, "
          f"{len(shep_df.columns) - len(set(hosp_df.columns) & set(shep_df.columns))} uniquement SHEPHERD)")

    print(f"Chargement labels genes hopital : {hospital_labels_csv}")
    hosp_genes = load_labels(hospital_labels_csv, id_column, gene_column).reindex(hosp_df.index)
    n_known_hosp = hosp_genes.notna().sum()
    print(f"  {n_known_hosp}/{len(hosp_genes)} patients hopital avec gene causal connu")

    print(f"Chargement labels genes SHEPHERD : {shepherd_labels_csv}")
    shep_genes = load_labels(shepherd_labels_csv, id_column, gene_column).reindex(shep_df.index)

    pool_df = pd.concat([hosp_df, shep_df], axis=0)
    patient_ids = pool_df.index.tolist()
    terms = pool_df.columns.tolist()
    X = pool_df.to_numpy(dtype=np.float64)

    sources = np.array(["hospital"] * len(hosp_df) + ["shepherd"] * len(shep_df))

    # Genes hopital inconnus -> sentinelle UNIQUE par patient, pour qu'ils
    # ne "matchent" jamais accidentellement entre eux (NaN == NaN est
    # False en comparaison numpy standard, mais on force l'unicite
    # explicitement pour que ce soit sans ambiguite).
    genes_list = []
    for pid, g in zip(hosp_df.index, hosp_genes):
        genes_list.append(g if pd.notna(g) else f"__UNKNOWN_HOSP_{pid}")
    for pid, g in zip(shep_df.index, shep_genes):
        genes_list.append(g if pd.notna(g) else f"__UNKNOWN_SHEP_{pid}")
    genes = np.array(genes_list, dtype=object)

    # Masque des patients evalues comme query : hopital ET gene reellement connu.
    query_mask = (sources == "hospital") & np.array(
        [not str(g).startswith("__UNKNOWN_") for g in genes]
    )

    print(f"\nPool total : {len(patient_ids)} patients "
          f"({(sources == 'hospital').sum()} hopital, {(sources == 'shepherd').sum()} SHEPHERD)")
    print(f"Patients evalues (hopital, gene connu) : {query_mask.sum()}")

    return X, terms, patient_ids, genes, sources, query_mask


# ============================================================
# cosine (raw)
# ============================================================

def _compute_cosine_distance(X):
    sim = cosine_similarity(X)
    sim = np.clip(sim, -1.0, 1.0)
    return 1.0 - sim


# ============================================================
# resnik : ontologie HPO -> IC -> matrice terme x terme -> projection
# patient -> cosine. Logique incluse ici directement (pas d'import
# croise), pour que ce dossier reste autonome/exportable. IC calcule sur
# le POOL entier (hopital + SHEPHERD), pour refleter la vraie frequence
# des termes dans la population de recherche.
# ============================================================

def load_hpo_graph(obo_path):
    g = obonet.read_obo(str(obo_path))
    return nx.DiGraph(g)


def ancestors_inclusive(G_rev, node):
    if node not in G_rev:
        return set()
    anc = nx.ancestors(G_rev, node)
    anc.add(node)
    return anc


def precompute_ancestors_cache(G_rev, terms, cache_path):
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    anc_cache = {t: ancestors_inclusive(G_rev, t) for t in terms}
    with open(cache_path, "wb") as f:
        pickle.dump(anc_cache, f)
    return anc_cache


def compute_term_ic(X, terms, anc_cache, cache_path):
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    n_patients = X.shape[0]
    counts = {}
    for i in range(n_patients):
        idx = np.where(X[i] > 0)[0]
        propagated = set()
        for j in idx:
            propagated.update(anc_cache.get(terms[j], set()))
        for t in propagated:
            counts[t] = counts.get(t, 0) + 1

    ic = {t: -np.log(max(c / n_patients, 1e-12)) for t, c in counts.items()}
    with open(cache_path, "wb") as f:
        pickle.dump(ic, f)
    return ic


def mica_of_two(a, b, anc_cache, ic):
    common = anc_cache.get(a, set()) & anc_cache.get(b, set())
    if not common:
        return None
    return max(common, key=lambda x: ic.get(x, 0.0))


def compute_resnik_matrix(terms, anc_cache, ic, cache_path):
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)["mat"]

    n = len(terms)
    mat = np.zeros((n, n), dtype=np.float32)
    for i, a in enumerate(terms):
        for j in range(i, n):
            b = terms[j]
            if a == b:
                s = ic.get(a, 0.0)
            else:
                mica = mica_of_two(a, b, anc_cache, ic)
                s = ic.get(mica, 0.0) if mica is not None else 0.0
            mat[i, j] = s
            mat[j, i] = s

    with open(cache_path, "wb") as f:
        pickle.dump({"terms": terms, "mat": mat}, f)
    return mat


def project_through_term_similarity(X, term_sim):
    return X @ term_sim


def _compute_resnik_distance(X, terms, cache_dir, obo_path):
    cache_dir.mkdir(parents=True, exist_ok=True)

    nonzero_mask = X.sum(axis=0) > 0
    terms_reduced = [t for t, keep in zip(terms, nonzero_mask) if keep]
    X_reduced = X[:, nonzero_mask]
    print(f"Termes HPO effectivement presents : {len(terms_reduced)}/{len(terms)}")

    print(f"Chargement de l'ontologie HPO : {obo_path}")
    G = load_hpo_graph(obo_path)
    G_rev = G.reverse(copy=True)

    print("Calcul du cache d'ancetres...")
    anc_cache = precompute_ancestors_cache(G_rev, terms_reduced, cache_dir / "ancestors_cache.pkl")

    print("Calcul de l'IC par terme (propage via les ancetres, sur le pool entier)...")
    ic = compute_term_ic(X_reduced, terms_reduced, anc_cache, cache_dir / "ic_term_cache.pkl")

    print(f"Calcul de la matrice Resnik terme x terme ({len(terms_reduced)} termes)...")
    resnik_mat = compute_resnik_matrix(terms_reduced, anc_cache, ic, cache_dir / "resnik_matrix.pkl")

    X_sem = project_through_term_similarity(X_reduced, resnik_mat)
    sim = cosine_similarity(X_sem)
    sim = np.clip(sim, -1.0, 1.0)
    return 1.0 - sim


# ============================================================
# Dispatch
# ============================================================

def compute_distance_matrix(X, terms, method):
    if method == "cosine":
        distance = _compute_cosine_distance(X)
    elif method == "resnik":
        distance = _compute_resnik_distance(X, terms, Path(CACHE_DIR), Path(HPO_OBO_PATH))
    else:
        raise ValueError(f"SIMILARITY_METHOD inconnu : {method!r} (attendu 'cosine' ou 'resnik')")
    np.fill_diagonal(distance, np.inf)
    return distance


# ============================================================
# Recall@k / Precision@k, avec repartition hopital vs SHEPHERD des hits
# ============================================================

def gene_recall_at_k(genes, sources, distance, query_mask, k_values, patient_ids):
    n = len(genes)
    max_k = max(k_values)

    gene_counts = pd.Series(genes).value_counts()
    total_relevant = np.array([gene_counts[g] - 1 for g in genes])  # -1 = exclut soi-meme

    neighbor_idx = np.argsort(distance, axis=1)[:, :max_k]
    neighbor_genes = genes[neighbor_idx]           # (n, max_k)
    neighbor_sources = sources[neighbor_idx]        # (n, max_k)
    same_gene = (neighbor_genes == genes[:, None])  # (n, max_k)

    per_patient_rows = []
    results = {k: {"precision": [], "recall": []} for k in k_values}

    query_indices = np.where(query_mask)[0]
    for i in query_indices:
        if total_relevant[i] < 1:
            continue
        row = {
            "patient_id": patient_ids[i], "gene": genes[i], "total_relevant": total_relevant[i],
        }
        for k in k_values:
            hit_mask_k = same_gene[i, :k]
            hits_at_k = int(hit_mask_k.sum())
            hits_hospital = int(np.sum(hit_mask_k & (neighbor_sources[i, :k] == "hospital")))
            hits_shepherd = int(np.sum(hit_mask_k & (neighbor_sources[i, :k] == "shepherd")))

            precision = hits_at_k / k
            recall = hits_at_k / total_relevant[i]
            results[k]["precision"].append(precision)
            results[k]["recall"].append(recall)

            row[f"hits_at_{k}"] = hits_at_k
            row[f"hits_at_{k}_hospital"] = hits_hospital
            row[f"hits_at_{k}_shepherd"] = hits_shepherd
        per_patient_rows.append(row)

    summary = {}
    for k in k_values:
        prec = results[k]["precision"]
        rec = results[k]["recall"]
        summary[k] = {
            "precision": float(np.mean(prec)) if prec else float("nan"),
            "recall": float(np.mean(rec)) if rec else float("nan"),
            "n_evaluated": len(prec),
        }

    per_patient_df = pd.DataFrame(per_patient_rows)

    # Repartition agregee des hits (utile pour repondre a "est-ce que ca
    # vient surtout de SHEPHERD ou de ma propre cohorte ?").
    source_breakdown = {}
    if not per_patient_df.empty:
        for k in k_values:
            total_hits = per_patient_df[f"hits_at_{k}"].sum()
            hosp_hits = per_patient_df[f"hits_at_{k}_hospital"].sum()
            shep_hits = per_patient_df[f"hits_at_{k}_shepherd"].sum()
            source_breakdown[k] = {
                "total_hits": int(total_hits),
                "hits_from_hospital": int(hosp_hits),
                "hits_from_shepherd": int(shep_hits),
                "frac_hits_from_shepherd": float(shep_hits / total_hits) if total_hits > 0 else float("nan"),
            }

    return summary, per_patient_df, source_breakdown


def plot_results(summary_df, method, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric in zip(axes, ["precision", "recall"]):
        ax.bar(summary_df["k"].astype(str), summary_df[metric], color="steelblue")
        ax.set_title(f"{metric.capitalize()}@k ({method})")
        ax.set_xlabel("k")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        for x, y in zip(summary_df["k"].astype(str), summary_df[metric]):
            ax.text(x, y + 0.02, f"{y:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    X, terms, patient_ids, genes, sources, query_mask = build_pool(
        HOSPITAL_MATRIX_CSV, HOSPITAL_GENE_LABELS_CSV,
        SHEPHERD_MATRIX_CSV, SHEPHERD_GENE_LABELS_CSV,
        ID_COLUMN, GENE_COLUMN,
    )

    print(f"\nCalcul de la matrice de distance (methode = {SIMILARITY_METHOD})...")
    distance = compute_distance_matrix(X, terms, SIMILARITY_METHOD)
    print(f"Matrice de distance : shape={distance.shape}")

    print(f"\nEvaluation Recall@k / Precision@k (k={K_VALUES})...")
    summary, per_patient_df, source_breakdown = gene_recall_at_k(
        genes, sources, distance, query_mask, K_VALUES, patient_ids
    )

    n_skipped = int(query_mask.sum()) - (len(per_patient_df) if not per_patient_df.empty else 0)
    print(f"[INFO] {n_skipped} patients hopital ignores (gene unique dans le pool, aucun voisin possible)")

    summary_rows = []
    for k in K_VALUES:
        s = summary[k]
        b = source_breakdown.get(k, {})
        print(f"  k={k:>3d}  Precision@k={s['precision']:.4f}  Recall@k={s['recall']:.4f}  "
              f"(n_evaluated={s['n_evaluated']})  "
              f"hits: {b.get('hits_from_hospital', 0)} hopital / {b.get('hits_from_shepherd', 0)} shepherd "
              f"({b.get('frac_hits_from_shepherd', float('nan')):.1%} shepherd)")
        summary_rows.append({
            "method": SIMILARITY_METHOD, "k": k,
            "precision": s["precision"], "recall": s["recall"], "n_evaluated": s["n_evaluated"],
            "hits_from_hospital": b.get("hits_from_hospital"),
            "hits_from_shepherd": b.get("hits_from_shepherd"),
            "frac_hits_from_shepherd": b.get("frac_hits_from_shepherd"),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_SUMMARY, index=False)
    print(f"\n[OK] Resume sauvegarde : {OUT_SUMMARY}")

    per_patient_df.to_csv(OUT_PER_PATIENT, index=False)
    print(f"[OK] Detail par patient sauvegarde : {OUT_PER_PATIENT}")

    plot_results(summary_df, SIMILARITY_METHOD, OUT_PLOT)
    print(f"[OK] Plot sauvegarde : {OUT_PLOT}")


if __name__ == "__main__":
    main()

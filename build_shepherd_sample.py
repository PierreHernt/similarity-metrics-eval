"""
build_shepherd_sample.py

Construit shepherd_binary_matrix.csv + shepherd_gene_labels.csv (les
fichiers attendus par evaluate_gene_recall.py) a partir de la cohorte
SHEPHERD brute (data/shepherd_patients_raw.csv), en PRIORISANT les
patients dont le gene causal correspond a un gene deja connu dans la
cohorte hopital (data/hospital_gene_labels.csv) - puisque ce sont
exactement les genes pour lesquels un "bon voisin" SHEPHERD est utile a
evaluate_gene_recall.py (un patient hopital ne peut avoir un hit que si
au moins un autre patient du pool - hopital ou SHEPHERD - partage son
gene).

STRATEGIE D'ECHANTILLONNAGE
------------------------------
1. Genes "prioritaires" = tous les genes presents dans
   hospital_gene_labels.csv (colonne true_gene, non vide). Pour ces
   genes-la, on garde TOUS les patients SHEPHERD disponibles, jusqu'a
   MAX_PATIENTS_PER_PRIORITY_GENE (pas de minimum - meme un seul patient
   supplementaire aide un patient hopital a avoir un voisin).
2. Le budget restant (N_SHEPHERD_PATIENTS moins ce qui a deja ete garde a
   l'etape 1) est rempli par un echantillonnage stratifie sur les AUTRES
   genes (memes bornes MIN/MAX_PATIENTS_PER_OTHER_GENE que l'ancienne
   version de ce script), pour garder une diversite de "distracteurs"
   realistes plutot qu'un pool uniquement compose des genes hopital -
   important pour que precision@k reste interpretable (sinon tout serait
   artificiellement "pertinent").
3. Si les patients prioritaires depassent a eux seuls N_SHEPHERD_PATIENTS,
   ils sont TOUS gardes quand meme (la priorite gene-hopital passe avant
   la taille cible) - un avertissement est affiche dans ce cas.
4. Si data/hospital_gene_labels.csv n'existe pas encore (pas encore a
   l'hopital), le script bascule automatiquement sur un echantillonnage
   purement stratifie (aucun gene prioritaire) - utile pour un premier
   test local.

CHOIX DES TERMES HPO (HPO_TERM_SOURCE)
------------------------------------------
La cohorte SHEPHERD brute encode plusieurs types de termes par patient :
  - hpos                                        : termes POSITIFS (verite terrain)
  - hneg_distractor / hneg_universal_distractor : termes "DISTRACTEURS"
    (symptomes d'une AUTRE maladie, ajoutes pour simuler un cas clinique
    ambigu - cf. distractor_genes dans le fichier source)
  - hneg_init / hneg_noisy                      : termes NEGATIFS
    (absence clinique explicite + negatifs "bruites")
  - hneg                                        : union complete de tous
    les negatifs ci-dessus (deja precalculee dans le fichier source)

HPO_TERM_SOURCE choisit quelle(s) colonne(s) deviennent les "1" de la
matrice binaire du patient :
  "positive"   -> hpos seul (comportement historique, par defaut)
  "distractor" -> hneg_distractor + hneg_universal_distractor
  "negative"   -> hneg_init + hneg_noisy
  "all"        -> hpos + hneg (tout, positif et negatif confondu)

WHAT YOU NEED TO CHECK
--------------------------
- N_SHEPHERD_PATIENTS : taille cible. Voir evaluate_gene_recall.py pour
  le cout memoire de la matrice de distance en fonction de cette taille.
- HPO_TERM_SOURCE : quel type de termes utiliser (voir ci-dessus).
- MAX_PATIENTS_PER_PRIORITY_GENE : plafond par gene hopital.

Run avec :
    python build_shepherd_sample.py
"""

import ast
import os

import numpy as np
import pandas as pd

# ============================================================
# Config
# ============================================================

RAW_SHEPHERD_CSV = "data/shepherd_patients_raw.csv"
HOSPITAL_GENE_LABELS_CSV = "data/hospital_gene_labels.csv"

ID_COLUMN = "id"
GENE_COLUMN = "true_gene"
GENE_SYMBOL_COLUMN = "gene_symbol"

HPO_TERM_SOURCE = "positive"  # "positive", "distractor", "negative" ou "all"

TERM_SOURCE_COLUMNS = {
    "positive": ["hpos"],
    "distractor": ["hneg_distractor", "hneg_universal_distractor"],
    "negative": ["hneg_init", "hneg_noisy"],
    "all": ["hpos", "hneg"],
}

N_SHEPHERD_PATIENTS = 10000  # taille cible totale (peut etre depassee si beaucoup de genes prioritaires, voir point 3 ci-dessus)

MAX_PATIENTS_PER_PRIORITY_GENE = 20  # gene hopital : combien de patients SHEPHERD max par gene
MIN_PATIENTS_PER_OTHER_GENE = 2      # gene non-prioritaire : idem que l'ancienne version
MAX_PATIENTS_PER_OTHER_GENE = 10

RANDOM_SEED = 42

OUT_MATRIX = "data/shepherd_binary_matrix.csv"
OUT_GENE_LABELS = "data/shepherd_gene_labels.csv"


def parse_hpo_list(value):
    """Les listes de HPO sont ecrites en CSV comme des chaines du type
    "['HP:0001250', 'HP:0002011']" (repr de liste Python)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return value
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def load_priority_genes(hospital_labels_csv, gene_column):
    if not os.path.exists(hospital_labels_csv):
        print(f"[WARN] {hospital_labels_csv} introuvable - aucun gene prioritaire, "
              f"echantillonnage purement stratifie (comme avant).")
        return set()
    df = pd.read_csv(hospital_labels_csv)
    genes = set(df[gene_column].dropna().unique())
    print(f"Genes prioritaires (presents dans la cohorte hopital) : {len(genes)}")
    return genes


def sample_priority(df, gene_col, priority_genes, max_per_gene, seed):
    if not priority_genes:
        return df.iloc[0:0]
    rng = np.random.default_rng(seed)
    kept_idx = []
    priority_subset = df[df[gene_col].isin(priority_genes)]
    for gene, group in priority_subset.groupby(gene_col):
        idx = group.index.to_numpy()
        if len(idx) > max_per_gene:
            idx = rng.choice(idx, size=max_per_gene, replace=False)
        kept_idx.extend(idx.tolist())
    return df.loc[sorted(kept_idx)]


def sample_stratified_other(df, gene_col, min_per_gene, max_per_gene, seed, budget):
    rng = np.random.default_rng(seed)
    kept_idx = []
    for gene, group in df.groupby(gene_col):
        idx = group.index.to_numpy()
        if len(idx) < min_per_gene:
            continue
        if len(idx) > max_per_gene:
            idx = rng.choice(idx, size=max_per_gene, replace=False)
        kept_idx.extend(idx.tolist())

    kept_idx = sorted(kept_idx)
    if budget is not None and len(kept_idx) > budget:
        kept_idx = sorted(rng.choice(kept_idx, size=budget, replace=False).tolist())
    return df.loc[kept_idx]


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if HPO_TERM_SOURCE not in TERM_SOURCE_COLUMNS:
        raise ValueError(f"HPO_TERM_SOURCE inconnu : {HPO_TERM_SOURCE!r} "
                          f"(attendu : {list(TERM_SOURCE_COLUMNS)})")
    term_cols = TERM_SOURCE_COLUMNS[HPO_TERM_SOURCE]
    print(f"Termes HPO utilises ({HPO_TERM_SOURCE}) : colonnes {term_cols}")

    print(f"\nChargement cohorte SHEPHERD brute : {RAW_SHEPHERD_CSV}")
    df = pd.read_csv(RAW_SHEPHERD_CSV)
    for col in [ID_COLUMN, GENE_COLUMN, GENE_SYMBOL_COLUMN] + term_cols:
        if col not in df.columns:
            raise ValueError(f"Colonne '{col}' introuvable. Colonnes disponibles : {list(df.columns)}")
    print(f"  {len(df)} patients, {df[GENE_COLUMN].nunique()} genes distincts")

    priority_genes = load_priority_genes(HOSPITAL_GENE_LABELS_CSV, GENE_COLUMN)

    priority_df = sample_priority(df, GENE_COLUMN, priority_genes, MAX_PATIENTS_PER_PRIORITY_GENE, RANDOM_SEED)
    n_priority_genes_found = priority_df[GENE_COLUMN].nunique() if len(priority_df) else 0
    print(f"\nPatients gardes (genes prioritaires hopital) : {len(priority_df)} "
          f"({n_priority_genes_found} genes prioritaires effectivement trouves dans SHEPHERD "
          f"sur {len(priority_genes)})")

    remaining_budget = max(0, N_SHEPHERD_PATIENTS - len(priority_df))
    if len(priority_df) > N_SHEPHERD_PATIENTS:
        print(f"[WARN] Les patients prioritaires ({len(priority_df)}) depassent deja "
              f"N_SHEPHERD_PATIENTS={N_SHEPHERD_PATIENTS} - ils sont tous gardes quand meme, "
              f"aucun patient 'autre gene' ajoute.")

    other_df = df.drop(priority_df.index)
    if remaining_budget > 0:
        other_sample = sample_stratified_other(
            other_df, GENE_COLUMN, MIN_PATIENTS_PER_OTHER_GENE, MAX_PATIENTS_PER_OTHER_GENE,
            RANDOM_SEED, budget=remaining_budget,
        )
    else:
        other_sample = other_df.iloc[0:0]
    print(f"Patients gardes (autres genes, distracteurs stratifies) : {len(other_sample)}")

    final_df = pd.concat([priority_df, other_sample]).reset_index(drop=True)
    print(f"\nEchantillon final : {len(final_df)} patients, {final_df[GENE_COLUMN].nunique()} genes distincts")

    def combine_terms(row):
        terms = set()
        for col in term_cols:
            terms.update(parse_hpo_list(row[col]))
        return sorted(terms)

    final_df["hpos_parsed"] = final_df.apply(combine_terms, axis=1)

    vocab = sorted({hpo for hpos in final_df["hpos_parsed"] for hpo in hpos})
    print(f"Vocabulaire HPO : {len(vocab)} termes distincts")
    hpo_to_col = {hpo: i for i, hpo in enumerate(vocab)}

    patient_ids = final_df[ID_COLUMN].astype(str).tolist()
    X = np.zeros((len(final_df), len(vocab)), dtype=np.int8)
    for row_i, hpos in enumerate(final_df["hpos_parsed"]):
        for hpo in hpos:
            X[row_i, hpo_to_col[hpo]] = 1

    matrix_df = pd.DataFrame(X, index=patient_ids, columns=vocab)
    matrix_df.to_csv(OUT_MATRIX)
    print(f"[OK] Matrice binaire sauvegardee : {OUT_MATRIX}  shape={matrix_df.shape}")

    labels_df = final_df[[ID_COLUMN, GENE_COLUMN, GENE_SYMBOL_COLUMN]].copy()
    labels_df.columns = ["patient_id", "true_gene", "gene_symbol"]
    labels_df["patient_id"] = labels_df["patient_id"].astype(str)
    labels_df.to_csv(OUT_GENE_LABELS, index=False)
    print(f"[OK] Labels genes sauvegardes : {OUT_GENE_LABELS}  ({len(labels_df)} lignes)")


if __name__ == "__main__":
    main()

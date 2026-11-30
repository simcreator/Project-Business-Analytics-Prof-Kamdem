# ###########################################################################
# BUS 445 Term Project, Topic 9                                             #
# Round 2 survey: which contacts students know, and which they would ask    #
# for career advice. Network analysis and advice-link prediction.           #
#                                                                           #
# Input:  data/processed/round2_connections.csv (anonymous IDs only)        #
#         fields: id, survey_date, major, knows_M1..knows_M6,               #
#                 advice_M1..advice_M6  (0 / 1)                             #
# Output: results/round2_*.csv, figures/round2_network.png,                 #
#         figures/round2_model_auc.png                                      #
# Usage:  python src/survey_round2.py                                       #
# ###########################################################################

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # write figures to files, no window
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms import bipartite, community
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# project folder: the parent of src/ when run from the repo,
# otherwise the folder the script sits in
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "src" else HERE
OUT, FIG = ROOT / "results", ROOT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

SEED = 1975
CONTACTS = [f"M{i}" for i in range(1, 7)]
TOP_K = 5
FEATURES = ["jaccard", "contact_rate", "student_rate", "same_major_rate",
            "student_contacts", "contact_popularity", "pref_attachment"]


# ---------------------------------------------------------------------------
# 1. Load the survey and build student-contact pairs
# ---------------------------------------------------------------------------
def load_survey():
    path = ROOT / "data" / "processed" / "round2_connections.csv"
    if not path.exists():
        sys.exit(f"Round 2 data not found: {path}\n"
                 "Export the Round 2 form responses, replace names with S01.. and "
                 "M1..M6, and save them in this file (see data/README.md).")
    df = pd.read_csv(path)
    rows = []
    for _, r in df.iterrows():
        for m in CONTACTS:
            if r[f"knows_{m}"] == 1:                 # a pair exists only if s knows m
                rows.append({"student": r["id"], "contact": m,
                             "advice": int(r[f"advice_{m}"])})
    pairs = pd.DataFrame(rows)
    knows_sets = pairs.groupby("student")["contact"].apply(set).to_dict()
    majors = df.set_index("id")["major"].to_dict()
    return df, pairs, knows_sets, majors


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 0.0


# ---------------------------------------------------------------------------
# 2. Features. Anything that uses advice answers is computed ONLY from the
#    reference (training) pairs, and a pair never uses its own answer.
# ---------------------------------------------------------------------------
def pair_features(target, ref, knows_sets, majors):
    global_rate = ref["advice"].mean()
    popularity = {m: sum(m in k for k in knows_sets.values()) for m in CONTACTS}
    rows = []
    for s, m in zip(target["student"], target["contact"]):
        others = ref[ref["student"] != s]
        with_m = others[others["contact"] == m]

        # Jaccard baseline: students who know the same contacts as s, weighted by
        # how similar they are. Did THEY ask m for advice?
        weights = np.array([jaccard(knows_sets[s], knows_sets[o]) for o in with_m.student])
        if weights.sum() > 0:
            jac = float((weights * with_m.advice.to_numpy()).sum() / weights.sum())
        else:
            jac = global_rate

        own = ref[(ref["student"] == s) & (ref["contact"] != m)]
        same = with_m[with_m["student"].map(majors) == majors[s]]
        n_s = len(knows_sets[s])
        rows.append({
            "jaccard": jac,
            "contact_rate": with_m["advice"].mean() if len(with_m) else global_rate,
            "student_rate": own["advice"].mean() if len(own) else global_rate,
            "same_major_rate": same["advice"].mean() if len(same) else global_rate,
            "student_contacts": n_s,
            "contact_popularity": popularity[m],
            "pref_attachment": n_s * popularity[m],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Network description
# ---------------------------------------------------------------------------
def describe(df, pairs, majors):
    B = nx.Graph()
    B.add_nodes_from(df["id"], kind="student")
    B.add_nodes_from(CONTACTS, kind="contact")
    B.add_edges_from(zip(pairs["student"], pairs["contact"]))
    students = list(df["id"])

    S = bipartite.weighted_projected_graph(B, students)      # share >= 1 contact
    louvain = community.louvain_communities(S, seed=SEED)
    by_major = {}
    for s in students:
        by_major.setdefault(majors[s], set()).add(s)

    n_s, n_c = len(students), len(CONTACTS)
    summary = {
        "students": n_s, "contacts": n_c,
        "knows_links": len(pairs), "knows_density": len(pairs) / (n_s * n_c),
        "advice_links": int(pairs["advice"].sum()),
        "advice_share": pairs["advice"].mean(),
        "mean_contacts": len(pairs) / n_s,
        "mean_advice_contacts": pairs["advice"].sum() / n_s,
        "student_links": S.number_of_edges(), "student_density": nx.density(S),
        "louvain_communities": len(louvain),
        "modularity_louvain": community.modularity(S, louvain),
        "modularity_by_major": community.modularity(S, by_major.values()),
    }
    btw = nx.betweenness_centrality(B)
    contacts = (pairs.groupby("contact")
                .agg(know=("advice", "size"), advice=("advice", "sum")))
    contacts["advice_rate"] = contacts["advice"] / contacts["know"]
    contacts["betweenness"] = [btw[m] for m in contacts.index]
    contacts = contacts.sort_values(["advice", "advice_rate"], ascending=False)
    comm_of = {s: i for i, c in enumerate(louvain) for s in c}
    return B, summary, contacts, comm_of


# ---------------------------------------------------------------------------
# 4. Evaluation: 4-fold stratified CV repeated 5 times = 20 runs
# ---------------------------------------------------------------------------
def precision_at_k(y, score, k=TOP_K):
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(np.asarray(y)[top].mean())


def metrics(y, score, pred):
    return {"roc_auc": roc_auc_score(y, score), "precision_at_5": precision_at_k(y, score),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0)}


def evaluate(pairs, knows_sets, majors):
    splitter = RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=SEED)
    rng_guess = np.random.default_rng(SEED + 1)
    records, chosen, importances = [], [], []

    for rep, (tr, te) in enumerate(splitter.split(pairs, pairs["advice"])):
        train_pairs, test_pairs = pairs.iloc[tr], pairs.iloc[te]
        train = pair_features(train_pairs, train_pairs, knows_sets, majors)
        test = pair_features(test_pairs, train_pairs, knows_sets, majors)
        y_train, y = train_pairs["advice"].to_numpy(), test_pairs["advice"].to_numpy()

        # scores that need no training; a pair counts as an advice link when
        # its score is at least the training median
        for name, col in [("Jaccard (baseline)", "jaccard"),
                          ("Contact advisory rate", "contact_rate"),
                          ("Preferential attachment", "pref_attachment")]:
            cut = train[col].median()
            records.append({"rep": rep, "model": name,
                            **metrics(y, test[col], (test[col] >= cut).astype(int))})
        guess = rng_guess.random(len(y))
        records.append({"rep": rep, "model": "Random guess",
                        **metrics(y, guess, (guess >= 0.5).astype(int))})

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        models = {
            "Decision tree": GridSearchCV(DecisionTreeClassifier(random_state=SEED),
                                          {"max_depth": [1, 2, 3, 4, 5]},
                                          cv=cv, scoring="roc_auc"),
            "kNN": GridSearchCV(Pipeline([("scale", StandardScaler()),
                                          ("knn", KNeighborsClassifier())]),
                                {"knn__n_neighbors": [3, 5, 7, 9]},
                                cv=cv, scoring="roc_auc"),
        }
        for name, m in models.items():
            m.fit(train[FEATURES], y_train)
            prob = m.predict_proba(test[FEATURES])[:, 1]
            records.append({"rep": rep, "model": name,
                            **metrics(y, prob, (prob >= 0.5).astype(int))})
            chosen.append({"model": name, **m.best_params_})
            if name == "Decision tree":
                importances.append(dict(zip(FEATURES, m.best_estimator_.feature_importances_)))

    return pd.DataFrame(records), pd.DataFrame(chosen), pd.DataFrame(importances)


# ---------------------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------------------
def draw_network(B, pairs, comm_of, path):
    left = sorted([s for s, c in comm_of.items() if c == 0])
    right = sorted([s for s, c in comm_of.items() if c != 0])
    pos = {s: (0, -i) for i, s in enumerate(left)}
    pos.update({s: (2, -i) for i, s in enumerate(right)})
    step = max(len(left), len(right)) / len(CONTACTS)
    pos.update({m: (1, -i * step) for i, m in enumerate(CONTACTS)})
    fig, ax = plt.subplots(figsize=(7, 8))
    adv = [(s, m) for s, m, a in pairs[["student", "contact", "advice"]].itertuples(index=False) if a]
    knw = [(s, m) for s, m, a in pairs[["student", "contact", "advice"]].itertuples(index=False) if not a]
    nx.draw_networkx_edges(B, pos, edgelist=adv, ax=ax, width=1.4, alpha=0.6)
    nx.draw_networkx_edges(B, pos, edgelist=knw, ax=ax, width=1, alpha=0.5, style="dotted")
    nx.draw_networkx_nodes(B, pos, nodelist=left, node_color="#2a6fdb", node_size=220, ax=ax)
    nx.draw_networkx_nodes(B, pos, nodelist=right, node_color="#e07a1f", node_size=220, ax=ax)
    nx.draw_networkx_nodes(B, pos, nodelist=CONTACTS, node_color="#b8436b",
                           node_shape="s", node_size=900, ax=ax)
    nx.draw_networkx_labels(B, pos, font_size=7, ax=ax)
    ax.set_title("Left: community 0 | squares: contacts M1-M6 | right: community 1\n"
                 "solid line = asks for advice, dotted line = only knows", fontsize=9)
    ax.axis("off")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_auc(table, path):
    order = table.sort_values("roc_auc_mean").index
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.errorbar(table.loc[order, "roc_auc_mean"], order, xerr=table.loc[order, "roc_auc_std"],
                fmt="o", color="#2a6fdb", ecolor="#2a6fdb", capsize=3)
    ax.axvline(0.5, color="#888", ls="--", lw=1)
    ax.axvline(0.6, color="#c0392b", ls=":", lw=1)
    ax.set_xlabel("ROC AUC (mean of 20 runs, whiskers = 1 SD)")
    ax.set_title("Advice-link prediction on our survey")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    df, pairs, knows_sets, majors = load_survey()
    B, summary, contacts, comm_of = describe(df, pairs, majors)
    results, chosen, importances = evaluate(pairs, knows_sets, majors)

    table = results.drop(columns="rep").groupby("model").agg(["mean", "std"])
    table.columns = [f"{m}_{s}" for m, s in table.columns]
    table = table.sort_values("roc_auc_mean", ascending=False)

    pv = results.pivot(index="rep", columns="model", values=["roc_auc", "precision_at_5"])
    gains = []
    for m in ["kNN", "Decision tree"]:
        d_auc = pv["roc_auc"][m] - pv["roc_auc"]["Jaccard (baseline)"]
        d_p5 = pv["precision_at_5"][m] - pv["precision_at_5"]["Jaccard (baseline)"]
        gains.append({"model": m, "auc_gain": d_auc.mean(), "runs_better": int((d_auc > 0).sum()),
                      "p_at_5_gain": d_p5.mean(),
                      "target_met": bool(d_auc.mean() >= 0.05 and d_p5.mean() >= 0.05)})
    gains = pd.DataFrame(gains)

    (OUT / "round2_network_summary.json").write_text(json.dumps(summary, indent=2))
    contacts.round(4).to_csv(OUT / "round2_contacts.csv")
    results.round(4).to_csv(OUT / "round2_prediction_by_run.csv", index=False)
    table.round(4).to_csv(OUT / "round2_prediction_summary.csv")
    gains.round(4).to_csv(OUT / "round2_gain_over_jaccard.csv", index=False)
    importances.mean().round(4).to_csv(OUT / "round2_tree_importance.csv", header=["importance"])
    draw_network(B, pairs, comm_of, FIG / "round2_network.png")
    draw_auc(table, FIG / "round2_model_auc.png")

    pd.set_option("display.width", 140)
    print("Round 2 network summary")
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print("\nContacts\n", contacts.round(3).to_string())
    print("\nAdvice-link prediction (20 runs)\n", table.round(3).to_string())
    print("\nGain over Jaccard (target >= 0.05)\n", gains.round(3).to_string(index=False))
    print("\nChosen settings\n", chosen.melt(id_vars="model").dropna()
          .groupby(["model", "variable", "value"]).size().to_string())
    print("\nDecision tree importance\n", importances.mean().round(3).to_string())


if __name__ == "__main__":
    main()

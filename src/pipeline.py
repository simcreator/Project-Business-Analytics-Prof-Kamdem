# ###########################################################################
# BUS 445 Term Project, Topic 9                                             #
# Link Prediction for AI/Data-Science Career Pathways                       #
# Final pipeline: network construction, descriptive SNA, link prediction    #
#                                                                           #
# Usage:                                                                    #
#   python src/pipeline.py                 # public network (default)       #
#   python src/pipeline.py --data survey   # our survey edge list, when     #
#                                          # data/processed/edges.csv exists#
# ###########################################################################

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # write figures to files, no window
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms import community
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# project folder: the parent of src/ when run from the repo,
# otherwise the folder the script sits in (so it also runs as a single file)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "src" else HERE
OUT = ROOT / "results"
FIG = ROOT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

SEED = 1975          # course seed convention
TEST_SHARE = 0.25    # share of edges hidden as test positives in each split
N_REPEATS = 20       # repeated random splits (small network -> unstable single split)
TOP_K = 5            # recommendations per person (precision at 5)


# ---------------------------------------------------------------------------
# 1. Data ingestion and network construction
# ---------------------------------------------------------------------------
def load_network(source):
    """Return an undirected graph whose nodes carry a 'group' attribute.

    karate: Zachary's (1977) karate club network, shipped with NetworkX.
            34 members, 78 ties; 'group' = the faction each member joined.
    survey: our anonymized survey files in data/processed/
            (nodes.csv: id, group, ...; edges.csv: source, target).
    """
    if source == "karate":
        G = nx.karate_club_graph()
        for n, d in G.nodes(data=True):
            d["group"] = d.pop("club")
        G = nx.relabel_nodes(G, {n: f"K{n + 1:02d}" for n in G.nodes})
        return G

    nodes = pd.read_csv(ROOT / "data" / "processed" / "nodes.csv")
    edges = pd.read_csv(ROOT / "data" / "processed" / "edges.csv")
    G = nx.Graph()
    for _, row in nodes.iterrows():
        G.add_node(row["id"], group=row.get("group", "unknown"))
    G.add_edges_from(edges[["source", "target"]].itertuples(index=False))
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


# ---------------------------------------------------------------------------
# 2. Descriptive network analysis
# ---------------------------------------------------------------------------
def describe(G):
    louvain = community.louvain_communities(G, seed=SEED)
    summary = {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "density": nx.density(G),
        "average_degree": 2 * G.number_of_edges() / G.number_of_nodes(),
        "average_clustering": nx.average_clustering(G),
        "connected_components": nx.number_connected_components(G),
        "diameter": nx.diameter(G) if nx.is_connected(G) else None,
        "louvain_communities": len(louvain),
        "modularity_louvain": community.modularity(G, louvain),
    }
    # modularity of the real-world split (the faction each member joined)
    groups = {}
    for n, g in G.nodes(data="group"):
        groups.setdefault(g, set()).add(n)
    summary["modularity_actual_groups"] = community.modularity(G, groups.values())

    comm_of = {n: i for i, c in enumerate(louvain) for n in c}
    cent = pd.DataFrame({
        "degree": nx.degree_centrality(G),
        "betweenness": nx.betweenness_centrality(G),
        "closeness": nx.closeness_centrality(G),
        "eigenvector": nx.eigenvector_centrality(G, max_iter=1000),
    })
    cent["community"] = cent.index.map(comm_of)
    cent["group"] = cent.index.map(dict(G.nodes(data="group")))
    cent.index.name = "id"
    cent = cent.sort_values("betweenness", ascending=False)

    # how well Louvain communities line up with the real factions
    crosstab = pd.crosstab(cent["community"], cent["group"])
    return summary, cent, louvain, crosstab


# ---------------------------------------------------------------------------
# 3. Link prediction features (always computed on the TRAINING graph)
# ---------------------------------------------------------------------------
FEATURES = ["common_neighbors", "jaccard", "adamic_adar", "pref_attachment",
            "same_group", "same_community"]


def pair_features(graph, pairs, comm_of):
    pairs = list(pairs)
    jac = {(u, v): s for u, v, s in nx.jaccard_coefficient(graph, pairs)}
    aa = {(u, v): s for u, v, s in nx.adamic_adar_index(graph, pairs)}
    pa = {(u, v): s for u, v, s in nx.preferential_attachment(graph, pairs)}
    rows = []
    for u, v in pairs:
        rows.append({
            "u": u, "v": v,
            "common_neighbors": len(list(nx.common_neighbors(graph, u, v))),
            "jaccard": jac[(u, v)],
            "adamic_adar": aa[(u, v)],
            "pref_attachment": pa[(u, v)],
            "same_group": int(graph.nodes[u]["group"] == graph.nodes[v]["group"]),
            "same_community": int(comm_of[u] == comm_of[v]),
        })
    return pd.DataFrame(rows)


def precision_at_k(cand, score, k=TOP_K):
    """Mean share of true (hidden) links among each person's top-k candidates."""
    df = cand.assign(_s=np.asarray(score))
    long = pd.concat([df.rename(columns={"u": "p"}), df.rename(columns={"v": "p"})])
    hits = [g.nlargest(k, "_s")["label"].mean()
            for _, g in long.groupby("p") if g["label"].sum() > 0]
    return float(np.mean(hits)) if hits else np.nan


def metrics(y, score, pred, cand, cand_score):
    return {
        "roc_auc": roc_auc_score(y, score),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "precision_at_5": precision_at_k(cand, cand_score),
    }


# ---------------------------------------------------------------------------
# 4. Experimental setup: repeated hold-out with leakage prevention
# ---------------------------------------------------------------------------
def evaluate(G):
    rng = np.random.default_rng(SEED)
    rng_guess = np.random.default_rng(SEED + 1)    # separate, so other results are unchanged
    # sorted, so the seeded shuffles pick the same pairs on every run
    # (NetworkX returns non-edges in hash order, which changes between runs)
    all_edges = sorted(tuple(sorted(e)) for e in G.edges())
    non_edges = sorted(tuple(sorted(e)) for e in nx.non_edges(G))
    records, chosen, importances = [], [], []

    for rep in range(N_REPEATS):
        idx = rng.permutation(len(all_edges))
        n_test = int(round(TEST_SHARE * len(all_edges)))
        test_pos = [all_edges[i] for i in idx[:n_test]]
        train_pos = [all_edges[i] for i in idx[n_test:]]

        # training graph: hidden test edges REMOVED before any feature is computed
        G_train = G.copy()
        G_train.remove_edges_from(test_pos)
        # communities are also re-detected on the training graph only
        comm_of = {n: i for i, c in enumerate(
            community.louvain_communities(G_train, seed=SEED + rep)) for n in c}

        neg_idx = rng.permutation(len(non_edges))
        test_neg = [non_edges[i] for i in neg_idx[:n_test]]
        train_neg = [non_edges[i] for i in neg_idx[n_test:n_test + len(train_pos)]]

        train = pair_features(G_train, train_pos + train_neg, comm_of)
        train["label"] = [1] * len(train_pos) + [0] * len(train_neg)
        test = pair_features(G_train, test_pos + test_neg, comm_of)
        test["label"] = [1] * len(test_pos) + [0] * len(test_neg)
        y = test["label"].to_numpy()

        # ranking pool: every pair unconnected in the training graph
        hidden = set(map(frozenset, test_pos))
        cand = pair_features(G_train, test_pos + non_edges, comm_of)
        cand["label"] = [int(frozenset(p) in hidden) for p in zip(cand["u"], cand["v"])]

        # unsupervised baselines: rank by a single similarity score
        for name, col in [("Jaccard (baseline)", "jaccard"),
                          ("Common neighbors", "common_neighbors"),
                          ("Adamic-Adar", "adamic_adar")]:
            res = metrics(y, test[col], (test[col] > 0).astype(int), cand, cand[col])
            records.append({"rep": rep, "model": name, **res})

        # random guess as a reference point
        guess, cand_guess = rng_guess.random(len(y)), rng_guess.random(len(cand))
        res = metrics(y, guess, (guess >= 0.5).astype(int), cand, cand_guess)
        records.append({"rep": rep, "model": "Random guess", **res})

        # supervised classifiers, tuned by 5-fold CV on training pairs only
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        models = {
            "Decision tree": GridSearchCV(
                DecisionTreeClassifier(random_state=SEED),
                {"max_depth": [1, 2, 3, 4, 5]}, cv=cv, scoring="roc_auc"),
            "kNN": GridSearchCV(
                Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier())]),
                {"knn__n_neighbors": [3, 5, 7, 9]}, cv=cv, scoring="roc_auc"),
        }
        for name, m in models.items():
            m.fit(train[FEATURES], train["label"])
            prob = m.predict_proba(test[FEATURES])[:, 1]
            res = metrics(y, prob, (prob >= 0.5).astype(int),
                          cand, m.predict_proba(cand[FEATURES])[:, 1])
            records.append({"rep": rep, "model": name, **res})
            chosen.append({"rep": rep, "model": name, **m.best_params_})
            if name == "Decision tree":
                importances.append(dict(zip(
                    FEATURES, m.best_estimator_.feature_importances_)))

    return pd.DataFrame(records), pd.DataFrame(chosen), pd.DataFrame(importances)


# ---------------------------------------------------------------------------
# 5. Inference: top-5 recommendations for one person (live demo function)
# ---------------------------------------------------------------------------
def recommend(G, person, k=TOP_K):
    """Rank everyone `person` is not yet connected to, by Adamic-Adar then Jaccard."""
    comm_of = {n: i for i, c in enumerate(
        community.louvain_communities(G, seed=SEED)) for n in c}
    pairs = [(person, v) for v in G.nodes if v != person and not G.has_edge(person, v)]
    feats = pair_features(G, pairs, comm_of)
    return (feats.sort_values(["adamic_adar", "jaccard"], ascending=False)
                 .head(k)[["v", "common_neighbors", "jaccard", "adamic_adar"]]
                 .rename(columns={"v": "recommended"}))


# ---------------------------------------------------------------------------
# 6. Figures
# ---------------------------------------------------------------------------
def draw_network(G, cent, louvain, path):
    pos = nx.spring_layout(G, seed=SEED)
    comm_of = {n: i for i, c in enumerate(louvain) for n in c}
    palette = ["#2a6fdb", "#e07a1f", "#2e9e5b", "#b8436b", "#7a5cc2", "#8a8a8a"]
    colors = [palette[comm_of[n] % len(palette)] for n in G.nodes]
    sizes = [150 + 2500 * cent.loc[n, "betweenness"] for n in G.nodes]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.35, width=0.8)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=sizes,
                           edgecolors="white", linewidths=0.8)
    top = cent.head(5).index
    nx.draw_networkx_labels(G, pos, {n: n for n in top}, ax=ax, font_size=8)
    ax.set_title("Network colored by Louvain community; size = betweenness")
    ax.axis("off")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_results(summary, path):
    order = summary.sort_values("roc_auc_mean").index
    fig, ax = plt.subplots(figsize=(7, 3.6))
    # dot = mean, whisker = 1 SD (an axis not starting at 0 rules out bars)
    ax.errorbar(summary.loc[order, "roc_auc_mean"], order,
                xerr=summary.loc[order, "roc_auc_std"], fmt="o", color="#2a6fdb",
                ecolor="#2a6fdb", elinewidth=1.2, capsize=3, markersize=7)
    ax.axvline(0.5, color="#888", ls="--", lw=1)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("ROC AUC (mean of 20 splits, whiskers = 1 SD)")
    ax.set_title("Link prediction performance by model")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["karate", "survey"], default="karate")
    args = ap.parse_args()

    G = load_network(args.data)
    summary, cent, louvain, crosstab = describe(G)
    results, chosen, importances = evaluate(G)

    table = (results.drop(columns="rep").groupby("model")
             .agg(["mean", "std"]))
    table.columns = [f"{m}_{s}" for m, s in table.columns]
    table = table.sort_values("roc_auc_mean", ascending=False)

    base = table.loc["Jaccard (baseline)"]
    targets = []
    for model in ["Decision tree", "kNN"]:
        row = table.loc[model]
        targets.append({
            "model": model,
            "auc_gain_vs_jaccard": row["roc_auc_mean"] - base["roc_auc_mean"],
            "p_at_5_gain_vs_jaccard": row["precision_at_5_mean"] - base["precision_at_5_mean"],
        })
    targets = pd.DataFrame(targets)

    demo_person = cent.index[cent["degree"].rank(method="first") == 1][0]
    demo = recommend(G, demo_person)

    # save everything the report uses
    (OUT / "network_summary.json").write_text(json.dumps(summary, indent=2))
    cent.round(4).to_csv(OUT / "centrality.csv")
    crosstab.to_csv(OUT / "community_vs_group.csv")
    results.round(4).to_csv(OUT / "link_prediction_by_split.csv", index=False)
    table.round(4).to_csv(OUT / "link_prediction_summary.csv")
    targets.round(4).to_csv(OUT / "success_targets.csv", index=False)
    chosen.to_csv(OUT / "chosen_hyperparameters.csv", index=False)
    importances.mean().sort_values(ascending=False).round(4).to_csv(
        OUT / "decision_tree_feature_importance.csv", header=["importance"])
    demo.round(4).to_csv(OUT / f"demo_recommendations_{demo_person}.csv", index=False)
    draw_network(G, cent, louvain, FIG / "network_map.png")
    draw_results(table, FIG / "model_comparison_auc.png")

    pd.set_option("display.width", 140)
    print(f"Data source: {args.data}")
    print("\nNetwork summary")
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print("\nTop 5 by betweenness\n", cent.head(5).round(4).to_string())
    print("\nLouvain community vs actual group\n", crosstab.to_string())
    print(f"\nLink prediction ({N_REPEATS} splits)\n", table.round(4).to_string())
    print("\nSuccess targets (gain over Jaccard, target >= 0.05)\n",
          targets.round(4).to_string(index=False))
    print("\nChosen hyperparameters (count over splits)")
    print(chosen.melt(id_vars=["rep", "model"]).dropna()
          .groupby(["model", "variable", "value"]).size().to_string())
    print("\nDecision tree feature importance (mean)\n",
          importances.mean().sort_values(ascending=False).round(4).to_string())
    print(f"\nDemo: top-{TOP_K} recommendations for {demo_person}\n",
          demo.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

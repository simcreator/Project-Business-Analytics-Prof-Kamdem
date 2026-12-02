# BUS 445 Term Project - Topic 9 - ALL IN ONE FILE
# Link Prediction for AI / Data Science Career Pathways
# Group: Jasnoor Singh, Sarthak Bector, Muhammad Haider, Matthew D. Tuohy
#
# This one file does everything (the survey data is inside the file):
#   PART 1  Round 1 survey: "AI is bad" ratings (20 students)
#   PART 2  Round 2 survey: network of 25 students and 6 contacts (M1-M6),
#           and prediction of which contacts students go to for career advice
#   PART 3  Live demo: a new student gets a ranked list of contacts
#
# How to run:
#   pip install networkx scikit-learn pandas numpy matplotlib
#   python bus445_all_in_one.py                              -> runs everything, demo = CS student who knows M2, M4
#   python bus445_all_in_one.py "Psychology" M5              -> same, but the demo uses your new student
#   python bus445_all_in_one.py demo                         -> only the demo, it asks you the questions
#
# Output: tables go to the "results" folder, pictures go to the "figures" folder
# (both are made next to this file). Takes about 10 seconds.

import io
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save pictures to files, do not open a window
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms import community
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ---------------- settings ----------------
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

SEED = 1975   # same seed every time, so we always get the same numbers
TOP_K = 5
FEATURES = ["student_contacts", "contact_popularity", "pref_attachment",
            "contact_advice_rate", "student_advice_rate", "jaccard_score", "same_major_rate"]

# ---------------- the survey data (anonymous codes only) ----------------
# Round 1: rating of "AI is bad", 1 = strongly disagree ... 5 = strongly agree
ROUND1_RATINGS = [5, 4, 5, 3, 4, 5, 2, 4, 5, 1, 4, 5, 4, 3, 5, 2, 4, 1, 5, 4]

# Round 2: 1 = the student knows / would ask that contact for career advice
ROUND2_DATA = """
id,survey_date,major,knows_M1,knows_M2,knows_M3,knows_M4,knows_M5,knows_M6,advice_M1,advice_M2,advice_M3,advice_M4,advice_M5,advice_M6
S01,2026-11-27,Computer Science,1,0,1,1,0,0,1,0,1,0,0,0
S02,2026-11-27,Business Administration,0,1,1,0,1,0,0,1,0,0,1,0
S03,2026-11-27,Mechanical Engineering,1,1,0,1,0,1,1,0,0,1,0,0
S04,2026-11-27,Psychology,0,1,0,0,1,1,0,1,0,0,1,0
S05,2026-11-27,Biology,1,0,0,1,0,0,1,0,0,1,0,0
S06,2026-11-27,Economics,0,1,1,1,0,0,0,1,1,0,0,0
S07,2026-11-27,Computer Science,1,0,0,0,1,0,1,0,0,0,1,0
S08,2026-11-27,Mathematics,0,0,1,1,0,1,0,0,1,0,0,1
S09,2026-11-27,Business Administration,0,1,0,1,1,0,0,1,0,0,1,0
S10,2026-11-27,Mechanical Engineering,1,1,1,0,0,0,1,0,1,0,0,0
S11,2026-11-27,Psychology,0,0,1,0,1,1,0,0,0,0,1,0
S12,2026-11-27,Biology,1,0,0,1,0,0,1,0,0,0,0,0
S13,2026-11-28,Economics,0,1,1,0,1,0,0,1,0,0,1,0
S14,2026-11-28,Computer Science,1,1,0,1,0,1,1,1,0,1,0,0
S15,2026-11-28,Mathematics,0,0,0,1,1,0,0,0,0,1,0,0
S16,2026-11-28,Business Administration,0,1,1,1,0,0,0,1,1,0,0,0
S17,2026-11-28,Mechanical Engineering,1,0,1,0,0,1,1,0,1,0,0,1
S18,2026-11-28,Psychology,0,1,0,1,1,0,0,1,0,1,0,0
S19,2026-11-28,Biology,1,0,1,0,0,0,1,0,1,0,0,0
S20,2026-11-28,Economics,0,1,0,1,0,1,0,1,0,0,0,1
S21,2026-11-28,Computer Science,1,1,0,0,1,0,1,0,0,0,1,0
S22,2026-11-28,Mathematics,0,0,1,1,0,0,0,0,1,1,0,0
S23,2026-11-28,Business Administration,0,1,1,0,1,1,0,1,0,0,1,0
S24,2026-11-28,Mechanical Engineering,1,0,0,1,0,0,1,0,0,1,0,0
S25,2026-11-28,Psychology,0,1,0,0,1,0,0,1,0,0,1,0
"""


# =====================================================================
# PART 1: ROUND 1 SURVEY
# =====================================================================
def run_round1():
    ratings = pd.Series(ROUND1_RATINGS, name="ai_is_bad_rating")
    scores = [5, 4, 3, 2, 1]
    views = ["Negative", "Negative", "Neutral", "Positive", "Positive"]
    counts = [int((ratings == s).sum()) for s in scores]
    percents = [round(100 * c / len(ratings), 1) for c in counts]
    summary = pd.DataFrame({"rating": scores, "view": views, "count": counts, "percent": percents})
    summary.to_csv(RESULTS / "round1_summary.csv", index=False)

    print("=" * 60 + "\nROUND 1: how students feel about AI\n" + "=" * 60)
    print(summary.to_string(index=False))
    print("\nn =", len(ratings), "| mean =", round(ratings.mean(), 2),
          "| median =", ratings.median(), "| SD =", round(ratings.std(), 2))
    print("Negative (4-5):", (ratings >= 4).sum(), "| Neutral (3):", (ratings == 3).sum(),
          "| Positive (1-2):", (ratings <= 2).sum())

    colour = {"Negative": "#b8436b", "Neutral": "#8a8a8a", "Positive": "#2e9e5b"}
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar([str(s) for s in scores], counts, color=[colour[v] for v in views])
    for i in range(len(scores)):
        ax.text(i, counts[i] + 0.15, str(counts[i]), ha="center", fontsize=9)
    ax.set_xlabel('Rating of "AI is bad" (5 = strongly agree)')
    ax.set_ylabel("Students")
    ax.set_title("Round 1 survey, n = " + str(len(ratings)))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / "round1_ratings.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# PART 2: ROUND 2 SURVEY (network + advice-link prediction)
# =====================================================================
# ---------- ROUND 2, STEP 1: load the survey ----------------
def load_survey():
    df = pd.read_csv(io.StringIO(ROUND2_DATA))
    contacts = [c.replace("knows_", "") for c in df.columns if c.startswith("knows_")]
    rows = []  # one row for every (student, contact) pair the student KNOWS
    for _, r in df.iterrows():
        for m in contacts:
            if r["knows_" + m] == 1:
                rows.append({"student": r["id"], "contact": m, "major": r["major"],
                             "advice": int(r["advice_" + m])})
    pairs = pd.DataFrame(rows)
    return df, contacts, pairs


def build_network(df, contacts):
    # two kinds of nodes: students and contacts. A link = "student knows contact"
    B = nx.Graph()
    for _, r in df.iterrows():
        B.add_node(r["id"], kind="student", major=r["major"])
    for m in contacts:
        B.add_node(m, kind="contact")
    for _, r in df.iterrows():
        for m in contacts:
            if r["knows_" + m] == 1:
                B.add_edge(r["id"], m)
    return B


# ---------- ROUND 2, STEP 2: describe the network ----------------
def describe(df, contacts, B, pairs):
    students = list(df["id"])
    betweenness = nx.betweenness_centrality(B)

    contact_table = pd.DataFrame({
        "contact": contacts,
        "students_who_know": [B.degree(m) for m in contacts],
        "advice_links": [int(pairs[(pairs.contact == m)].advice.sum()) for m in contacts],
        "betweenness": [betweenness[m] for m in contacts],
    })
    contact_table["advice_rate"] = contact_table["advice_links"] / contact_table["students_who_know"]
    contact_table = contact_table.sort_values("advice_links", ascending=False)

    # student network: two students are linked if they know at least one same contact
    S = nx.bipartite.weighted_projected_graph(B, students)
    louvain = community.louvain_communities(S, weight="weight", seed=SEED)
    comm_of = {}
    for number, group in enumerate(louvain):
        for s in group:
            comm_of[s] = number

    majors = {}
    for s in students:
        majors.setdefault(B.nodes[s]["major"], set()).add(s)

    summary = {
        "students": len(students),
        "contacts": len(contacts),
        "knows_links": B.number_of_edges(),
        "advice_links": int(pairs.advice.sum()),
        "advice_share_of_knows": pairs.advice.mean(),
        "density_knows": B.number_of_edges() / (len(students) * len(contacts)),
        "avg_contacts_per_student": B.number_of_edges() / len(students),
        "avg_advice_per_student": pairs.advice.sum() / len(students),
        "student_network_links": S.number_of_edges(),
        "student_network_density": nx.density(S),
        "student_network_avg_degree": 2 * S.number_of_edges() / S.number_of_nodes(),
        "louvain_communities": len(louvain),
        "modularity_louvain": community.modularity(S, louvain, weight="weight"),
        "modularity_by_major": community.modularity(S, majors.values(), weight="weight"),
    }
    comm_table = pd.crosstab(pd.Series([comm_of[s] for s in students], name="community"),
                             pd.Series([B.nodes[s]["major"] for s in students], name="major"))
    # which contacts each community knows most
    know_by_comm = pd.DataFrame(
        [[sum(B.has_edge(s, m) for s in group) for m in contacts] for group in louvain],
        columns=contacts)
    know_by_comm.index.name = "community"
    know_by_comm["students"] = [len(g) for g in louvain]
    return summary, contact_table, comm_table, know_by_comm, comm_of


# ---------- ROUND 2, STEP 3: features for each pair ----------------
def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 0.0


def pair_features(test_pairs, train_pairs, knows_sets, majors):
    # Every feature only uses the TRAINING labels. When a pair is itself in the
    # training data, it is left out of its own feature (so it cannot see its own answer).
    global_rate = train_pairs["advice"].mean()
    rows = []
    for _, p in test_pairs.iterrows():
        s, m = p["student"], p["contact"]
        others = train_pairs[~((train_pairs.student == s) & (train_pairs.contact == m))]

        with_m = others[others.contact == m]          # other students who know m
        with_s = others[others.student == s]          # s with other contacts
        same_major = with_m[with_m.student.map(majors) == majors[s]]

        # Jaccard baseline: students who know the same contacts as s, weighted by
        # how similar they are. Did THEY ask m for advice?
        weights = np.array([jaccard(knows_sets[s], knows_sets[o]) for o in with_m.student])
        if weights.sum() > 0:
            jac = float((weights * with_m.advice.to_numpy()).sum() / weights.sum())
        else:
            jac = global_rate

        n_s, n_m = len(knows_sets[s]), sum(m in k for k in knows_sets.values())
        rows.append({
            "student": s, "contact": m,
            "student_contacts": n_s,
            "contact_popularity": n_m,
            "pref_attachment": n_s * n_m,
            "contact_advice_rate": with_m.advice.mean() if len(with_m) else global_rate,
            "student_advice_rate": with_s.advice.mean() if len(with_s) else global_rate,
            "jaccard_score": jac,
            "same_major_rate": same_major.advice.mean() if len(same_major) else
                               (with_m.advice.mean() if len(with_m) else global_rate),
        })
    return pd.DataFrame(rows)


def make_models():
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    tree = GridSearchCV(DecisionTreeClassifier(random_state=SEED),
                        {"max_depth": [1, 2, 3, 4, 5]}, cv=cv, scoring="roc_auc")
    knn = GridSearchCV(Pipeline([("scale", StandardScaler()),
                                 ("knn", KNeighborsClassifier())]),
                       {"knn__n_neighbors": [3, 5, 7, 9]}, cv=cv, scoring="roc_auc")
    return {"Decision tree": tree, "kNN": knn}


def precision_at_k(y, score, k=TOP_K):
    # of the k pairs the model is most sure about, how many are real advice links?
    order = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(np.asarray(y)[order].mean())


# ---------- ROUND 2, STEP 4: hide links and test the models ----------------
def evaluate(pairs, knows_sets, majors):
    # 4 folds x 5 repeats = 20 runs; each run hides 25% of the pairs
    splitter = RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=SEED)
    rng_guess = np.random.default_rng(SEED + 1)
    records, chosen, importances = [], [], []

    for rep, (tr, te) in enumerate(splitter.split(pairs, pairs["advice"])):
        train_pairs, test_pairs = pairs.iloc[tr], pairs.iloc[te]
        train = pair_features(train_pairs, train_pairs, knows_sets, majors)
        test = pair_features(test_pairs, train_pairs, knows_sets, majors)
        y_train, y = train_pairs["advice"].to_numpy(), test_pairs["advice"].to_numpy()

        def score_row(name, score, pred):
            records.append({"rep": rep, "model": name,
                            "roc_auc": roc_auc_score(y, score),
                            "precision_at_5": precision_at_k(y, score),
                            "precision": precision_score(y, pred, zero_division=0),
                            "recall": recall_score(y, pred, zero_division=0),
                            "f1": f1_score(y, pred, zero_division=0)})

        # simple scores: predict "advice" if the score is above its training median
        for name, col in [("Jaccard (baseline)", "jaccard_score"),
                          ("Contact advice rate", "contact_advice_rate"),
                          ("Preferential attachment", "pref_attachment")]:
            cut = train[col].median()
            score_row(name, test[col], (test[col] > cut).astype(int))

        guess = rng_guess.random(len(test))
        score_row("Random guess", guess, (guess >= 0.5).astype(int))

        for name, model in make_models().items():
            model.fit(train[FEATURES], y_train)
            prob = model.predict_proba(test[FEATURES])[:, 1]
            score_row(name, prob, (prob >= 0.5).astype(int))
            chosen.append({"rep": rep, "model": name, **model.best_params_})
            if name == "Decision tree":
                importances.append(dict(zip(FEATURES,
                                            model.best_estimator_.feature_importances_)))

    return pd.DataFrame(records), pd.DataFrame(chosen), pd.DataFrame(importances)


# ---------- ROUND 2, STEP 5: pictures ----------------
def draw_network(B, contacts, pairs, comm_of, path):
    students = [n for n in B.nodes if B.nodes[n]["kind"] == "student"]
    # three columns: community 0 on the left, contacts in the middle, community 1 on the right
    pos = {}
    for i, m in enumerate(contacts):
        pos[m] = (0, -i * 2.0)
    for c, x in [(0, -1), (1, 1)]:
        group = sorted(s for s in students if comm_of[s] == c)
        for i, s in enumerate(group):
            pos[s] = (x, -i * 10.0 / max(len(group) - 1, 1))
    colours = ["#2a6fdb", "#e07a1f", "#2e9e5b", "#7a5cc2", "#8a8a8a"]
    advice = set(zip(pairs[pairs.advice == 1].student, pairs[pairs.advice == 1].contact))
    adv_edges = [e for e in B.edges if (e[0], e[1]) in advice or (e[1], e[0]) in advice]
    other_edges = [e for e in B.edges if e not in adv_edges]

    fig, ax = plt.subplots(figsize=(7, 7.5))
    nx.draw_networkx_edges(B, pos, edgelist=other_edges, ax=ax, style="dotted", alpha=0.5)
    nx.draw_networkx_edges(B, pos, edgelist=adv_edges, ax=ax, alpha=0.6, width=1.3)
    nx.draw_networkx_nodes(B, pos, nodelist=students, ax=ax, node_size=170,
                           node_color=[colours[comm_of[s] % len(colours)] for s in students],
                           edgecolors="white")
    nx.draw_networkx_nodes(B, pos, nodelist=contacts, ax=ax, node_shape="s",
                           node_size=[250 + 60 * B.degree(m) for m in contacts],
                           node_color="#b8436b", edgecolors="white")
    nx.draw_networkx_labels(B, pos, {m: m for m in contacts}, ax=ax, font_size=9,
                            font_color="white", font_weight="bold")
    nx.draw_networkx_labels(B, pos, {s: s for s in students}, ax=ax, font_size=6.5)
    ax.set_title("Left: community 0   |   squares: contacts M1-M6   |   right: community 1\n"
                 "solid line = asks for advice, dotted line = only knows", fontsize=10)
    ax.axis("off")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_results(table, path):
    table = table.sort_values("roc_auc_mean")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.errorbar(table["roc_auc_mean"], table.index, xerr=table["roc_auc_std"],
                fmt="o", color="#2a6fdb", elinewidth=1.2, capsize=3, markersize=7)
    ax.axvline(0.5, color="#888", ls="--", lw=1)
    ax.axvline(0.6, color="#b8436b", ls=":", lw=1)
    ax.set_xlim(0.2, 1.0)
    ax.set_xlabel("ROC AUC (mean of 20 runs, whiskers = 1 SD)")
    ax.set_title("Round 2 survey: predicting career-advice links")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)



def run_round2():
    df, contacts, pairs = load_survey()
    B = build_network(df, contacts)
    knows_sets = {s: {m for m in contacts if B.has_edge(s, m)} for s in df["id"]}
    majors = dict(zip(df["id"], df["major"]))

    summary, contact_table, comm_table, know_by_comm, comm_of = describe(df, contacts, B, pairs)
    results, chosen, importances = evaluate(pairs, knows_sets, majors)

    table = results.drop(columns="rep").groupby("model").agg(["mean", "std"])
    table.columns = [m + "_" + s for m, s in table.columns]
    table = table.sort_values("roc_auc_mean", ascending=False)

    base = results[results.model == "Jaccard (baseline)"].set_index("rep")
    targets = []
    for name in ["Decision tree", "kNN"]:
        mod = results[results.model == name].set_index("rep")
        auc_gain = mod["roc_auc"] - base["roc_auc"]
        p5_gain = mod["precision_at_5"] - base["precision_at_5"]
        targets.append({"model": name,
                        "auc_gain": auc_gain.mean(), "auc_gain_sd": auc_gain.std(),
                        "runs_auc_better": int((auc_gain > 0).sum()),
                        "p_at_5_gain": p5_gain.mean(), "p_at_5_gain_sd": p5_gain.std(),
                        "runs_p5_better": int((p5_gain > 0).sum())})
    targets = pd.DataFrame(targets)
    hyper = chosen.melt(id_vars=["rep", "model"]).dropna()
    hyper = hyper.groupby(["model", "variable", "value"]).size().reset_index(name="times_chosen")
    imp_mean = importances.mean().sort_values(ascending=False)

    (RESULTS / "round2_network_summary.json").write_text(json.dumps(summary, indent=2))
    contact_table.round(4).to_csv(RESULTS / "round2_contacts.csv", index=False)
    comm_table.to_csv(RESULTS / "round2_community_vs_major.csv")
    know_by_comm.to_csv(RESULTS / "round2_community_contacts.csv")
    results.round(4).to_csv(RESULTS / "round2_link_prediction_by_run.csv", index=False)
    table.round(4).to_csv(RESULTS / "round2_link_prediction_summary.csv")
    targets.round(4).to_csv(RESULTS / "round2_success_targets.csv", index=False)
    hyper.to_csv(RESULTS / "round2_chosen_hyperparameters.csv", index=False)
    imp_mean.round(4).to_csv(RESULTS / "round2_feature_importance.csv", header=["importance"])
    draw_network(B, contacts, pairs, comm_of, FIGURES / "round2_network.png")
    draw_results(table, FIGURES / "round2_model_comparison.png")

    pd.set_option("display.width", 160)
    print("\n" + "=" * 60 + "\nROUND 2: who students go to for career advice\n" + "=" * 60)
    print("Network summary")
    for key, value in summary.items():
        print("  " + key + ":", round(value, 4) if isinstance(value, float) else value)
    print("\nContacts\n", contact_table.round(3).to_string(index=False))
    print("\nStudent communities vs major\n", comm_table.to_string())
    print("\nContacts known by each community\n", know_by_comm.to_string())
    print("\nAdvice-link prediction (mean and SD over 20 runs)\n", table.round(3).to_string())
    print("\nSuccess targets (gain over Jaccard, target 0.05 or more)\n",
          targets.round(3).to_string(index=False))
    print("\nChosen settings\n", hyper.to_string(index=False))
    print("\nDecision tree feature importance (mean)\n", imp_mean.round(3).to_string())




# =====================================================================
# PART 3: LIVE DEMO - suggestions for a new student
# =====================================================================
# We rank contacts with the Jaccard score, the best model on our survey:
# "students who know the same people as you - did they go to this contact for advice?"
def run_demo(major, known):
    df, contacts, pairs = load_survey()
    known = [m.upper() for m in known if m.upper() in contacts]
    if len(known) == 0:
        print("Please give at least one contact from:", " ".join(contacts))
        return

    knows_sets = {s: set(pairs[pairs.student == s].contact) for s in df["id"]}
    new_set = set(known)
    rows = []
    for m in contacts:
        others = pairs[pairs.contact == m]  # students who know m, and if they ask m for advice
        weights = [jaccard(new_set, knows_sets[s]) for s in others.student]
        total = sum(weights)
        score = sum(w * a for w, a in zip(weights, others.advice)) / total if total > 0 else 0.0
        same_major = others[others.major == major]
        rows.append({
            "contact": m,
            "already_knows": "yes" if m in new_set else "no",
            "jaccard_score": score,
            "similar_students": sum(w > 0 for w in weights),
            "advice_rate_all": others.advice.mean(),
            "advice_rate_same_major": same_major.advice.mean() if len(same_major) else float("nan"),
        })
    table = pd.DataFrame(rows).sort_values(["jaccard_score", "advice_rate_all"], ascending=False)
    table.insert(0, "rank", range(1, len(table) + 1))

    print("\n" + "=" * 60 + "\nLIVE DEMO: suggestions for a new student\n" + "=" * 60)
    print("New student:", major, "| knows:", ", ".join(known))
    print("\nContacts ranked for career advice")
    print(table.round(3).to_string(index=False))
    top_known = table[table.already_knows == "yes"].head(1)
    top_new = table[table.already_knows == "no"].head(1)
    print("\nSuggestion:")
    if len(top_known):
        print("  - Ask", top_known.contact.iloc[0], "for career advice (you already know them).")
    if len(top_new):
        print("  - Career centre could introduce you to", top_new.contact.iloc[0], "(new contact).")


# =====================================================================
# RUN
# =====================================================================
if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["demo"]:
        major = input("Major of the new student (e.g. Psychology): ").strip()
        known = input("Which contacts does the student know? (e.g. M1 M3): ").split()
        run_demo(major, known)
    else:
        run_round1()
        run_round2()
        if len(args) >= 2:
            run_demo(args[0], args[1:])
        else:
            run_demo("Computer Science", ["M2", "M4"])
        print("\nDone. Tables saved in results/, pictures saved in figures/")
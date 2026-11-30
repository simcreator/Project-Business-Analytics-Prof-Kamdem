# ###########################################################################
# BUS 445 Term Project, Topic 9                                             #
# Round 1 survey: attitude toward AI ("AI is bad", 1 to 5, 5 = agree most)  #
# Input:  data/processed/round1_ai_attitude.csv (anonymous IDs only)        #
# Output: results/round1_summary.csv, figures/round1_ratings.png            #
# ###########################################################################

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# project folder: the parent of src/ when run from the repo,
# otherwise the folder the script sits in (so it also runs as a single file)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "src" else HERE
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "figures").mkdir(exist_ok=True)

# Round 1 ratings, P01 to P20 (same values as data/processed/round1_ai_attitude.csv)
ROUND1 = {"P01": 5, "P02": 2, "P03": 4, "P04": 5, "P05": 3, "P06": 4, "P07": 5,
          "P08": 1, "P09": 4, "P10": 5, "P11": 4, "P12": 2, "P13": 5, "P14": 4,
          "P15": 3, "P16": 5, "P17": 4, "P18": 5, "P19": 4, "P20": 1}

csv = ROOT / "data" / "processed" / "round1_ai_attitude.csv"
if csv.exists():
    df = pd.read_csv(csv)
else:
    df = pd.DataFrame({"id": list(ROUND1), "ai_is_bad_rating": list(ROUND1.values())})
r = df["ai_is_bad_rating"]

# classify each rating: 4-5 negative view of AI, 3 neutral, 1-2 positive
view = pd.cut(r, bins=[0, 2, 3, 5], labels=["Positive", "Neutral", "Negative"])

counts = r.value_counts().reindex([5, 4, 3, 2, 1], fill_value=0)
summary = pd.DataFrame({
    "rating": counts.index,
    "view": ["Negative", "Negative", "Neutral", "Positive", "Positive"],
    "count": counts.values,
    "percent": (100 * counts.values / len(r)).round(1),
})
summary.to_csv(ROOT / "results" / "round1_summary.csv", index=False)

print(summary.to_string(index=False))
print(f"\nn = {len(r)}, mean = {r.mean():.2f}, median = {r.median():.0f}, SD = {r.std():.2f}")
print(view.value_counts().reindex(["Negative", "Neutral", "Positive"]).to_string())

fig, ax = plt.subplots(figsize=(6, 3.2))
colors = {"Negative": "#b8436b", "Neutral": "#8a8a8a", "Positive": "#2e9e5b"}
ax.bar(summary["rating"].astype(str), summary["count"],
       color=[colors[v] for v in summary["view"]])
for x, c in zip(summary["rating"].astype(str), summary["count"]):
    ax.text(x, c + 0.15, str(c), ha="center", fontsize=9)
ax.set_xlabel('Rating of "AI is bad" (5 = strongly agree)')
ax.set_ylabel("Respondents")
ax.set_title(f"Round 1 survey, n = {len(r)}")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.savefig(ROOT / "figures" / "round1_ratings.png", dpi=200, bbox_inches="tight")

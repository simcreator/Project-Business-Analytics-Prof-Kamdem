# Link Prediction for AI/Data-Science Career Pathways

BUS 445 Advanced Business Analytics, Fall 2026, Professor Bruno Kamdem
Term Group Project, Topic 9

**Team:** Jasnoor Singh (Team Leader), Sarthak Bector, Muhammad Haider, Matthew D. Tuohy

## Summary

Career-services offices could recommend networking and mentoring connections instead of leaving them to chance. We build a social network, describe it with centrality and community measures, and compare similarity scores (Jaccard, common neighbors, Adamic-Adar) with two supervised classifiers (decision tree, kNN) for predicting which ties will form.

**Data.** Our Round 1 survey (20 students) measured attitudes toward AI but did not collect connections. The network analysis therefore runs on a public, cited social network: Zachary's (1977) karate club network (34 members, 78 ties), which ships with NetworkX. The same code runs on our own survey edge list with `--data survey` once those files exist.

## Setup

Tested with Python 3.13. Exact package versions are pinned in `requirements.txt` so the numbers in the report reproduce.

```bash
git clone https://github.com/simcreator/Project-Business-Analytics-Prof-Kamdem.git
cd Project-Business-Analytics-Prof-Kamdem
pip install -r requirements.txt
```

## Run

```bash
python src/survey_round1.py      # Round 1 survey summary and chart (Table 2)
python src/survey_round2.py      # Round 2 network and advice-link prediction (Tables 3-6, Figures 2-3)
python src/demo_survey.py "Computer Science" M2 M4   # live demo (Table 7)
python src/pipeline.py           # karate club validation (Table 8, about 10 seconds)
python bus445_all_in_one.py      # Round 1, Round 2 and the demo in one file (the code in the report's appendix)
```

Or open `notebooks/final_analysis.ipynb` in JupyterLab and run all cells.

All randomness uses seed 1975, so results reproduce exactly. Outputs are written to `results/` (CSV and JSON tables) and `figures/` (PNG).

## Repository structure

```
.
├── README.md                  setup, run instructions, method summary
├── bus445_all_in_one.py       Round 1, Round 2 and demo in one file (report appendix)
├── requirements.txt           Python packages
├── data/
│   ├── README.md              data sources, access, data dictionary
│   ├── raw/                   raw survey exports with names (never committed)
│   └── processed/
│       ├── round1_ai_attitude.csv   anonymized Round 1 ratings
│       └── round2_connections.csv   anonymized Round 2 answers (add before running Round 2)
├── src/
│   ├── survey_round1.py       Round 1 descriptive analysis
│   ├── survey_round2.py       Round 2 network and advice-link prediction
│   ├── demo_survey.py         live demo: rank contacts for a new student
│   └── pipeline.py            karate club validation
├── notebooks/
│   └── final_analysis.ipynb   both scripts, run step by step
├── results/                   output tables
├── figures/                   output charts
└── report/
    └── BUS445_Final_Report_Topic9.docx   final report
```

**Round 2 data.** The anonymized Round 2 answers are in `data/processed/round2_connections.csv` (format in `data/README.md`) and, with the same values, inside `bus445_all_in_one.py`. `src/survey_round2.py` and `src/demo_survey.py` run Parts 2 and 3 of that file.

## Method

1. **Ingestion and network construction.** Undirected graph; each node carries a `group` attribute (the faction each karate club member joined).
2. **Descriptive analysis.** Density, average degree, clustering, diameter; degree, betweenness, closeness, eigenvector centrality; Louvain communities and modularity.
3. **Features.** Common neighbors, Jaccard, Adamic-Adar, preferential attachment, same group, same community.
4. **Models.** Jaccard baseline, common neighbors, Adamic-Adar (unsupervised); decision tree (`max_depth` 1 to 5) and kNN (`k` 3, 5, 7, 9), tuned by 5-fold cross-validation on training pairs.
5. **Evaluation.** 20 repeated splits. Each split hides 25% of ties; every feature, including communities, is computed on the training graph with those ties removed, so no test information leaks into the features. Metrics: ROC AUC (primary), precision at 5, precision, recall, F1.
6. **Inference.** `recommend(G, person)` returns a person's top 5 suggested connections.

## Privacy

No names enter this repository. Round 1 respondents are stored as P01 to P20. The karate club data is public and already anonymized.

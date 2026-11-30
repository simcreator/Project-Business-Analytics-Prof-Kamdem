# ###########################################################################
# BUS 445 Term Project, Topic 9                                             #
# Live demo: rank the six contacts for a new student                        #
#                                                                           #
# Usage:  python src/demo_survey.py "Computer Science" M2 M4                #
#         (the student's major, then the contacts they already know)        #
# ###########################################################################

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from survey_round2 import CONTACTS, jaccard, load_survey   # noqa: E402


def rank_contacts(major, known):
    df, pairs, knows_sets, majors = load_survey()
    known = set(known)
    global_rate = pairs["advice"].mean()
    rows = []
    for m in CONTACTS:
        with_m = pairs[pairs["contact"] == m]
        # Jaccard score: did students whose contacts look like this student's
        # ask m for advice? (weighted by Jaccard similarity)
        w = [jaccard(known, knows_sets[o]) for o in with_m["student"]]
        total = sum(w)
        score = (sum(wi * a for wi, a in zip(w, with_m["advice"])) / total
                 if total > 0 else global_rate)
        rows.append({"contact": m, "already_knows": "Yes" if m in known else "No",
                     "jaccard_score": round(score, 3),
                     "advice_rate_all": f"{with_m['advice'].mean():.0%}" if len(with_m) else "n/a"})
    ranked = pd.DataFrame(rows).sort_values("jaccard_score", ascending=False, kind="stable")
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked


def main():
    if len(sys.argv) < 2:
        sys.exit('Usage: python src/demo_survey.py "Major" M1 M2 ...')
    major, known = sys.argv[1], [c.upper() for c in sys.argv[2:]]
    bad = [c for c in known if c not in CONTACTS]
    if bad:
        sys.exit(f"Unknown contact(s): {bad}. Use M1 to M6.")
    ranked = rank_contacts(major, known)
    print(f"New student: {major}, knows {', '.join(known) or 'nobody yet'}\n")
    print(ranked.to_string(index=False))
    ask = ranked[ranked["already_knows"] == "Yes"].head(1)
    meet = ranked[ranked["already_knows"] == "No"].head(1)
    if len(ask):
        print(f"\nAsk for advice: {ask.iloc[0]['contact']} (someone they already know)")
    if len(meet):
        print(f"Introduce them to: {meet.iloc[0]['contact']}")


if __name__ == "__main__":
    main()

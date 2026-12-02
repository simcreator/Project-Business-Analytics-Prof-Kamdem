# ###########################################################################
# BUS 445 Term Project, Topic 9                                             #
# Round 2 survey: network of 25 students and 6 contacts, and prediction of  #
# which contacts students go to for career advice (Tables 3-6, Figs 2-3).   #
#                                                                           #
# Runs Part 2 of bus445_all_in_one.py, the code shown in the report's       #
# appendix. Data: data/processed/round2_connections.csv (same values).      #
# Usage:  python src/survey_round2.py                                       #
# ###########################################################################

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bus445_all_in_one as project   # noqa: E402

if __name__ == "__main__":
    project.run_round2()

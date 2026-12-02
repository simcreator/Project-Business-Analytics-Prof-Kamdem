# ###########################################################################
# BUS 445 Term Project, Topic 9                                             #
# Live demo: rank the six contacts for a new student (Table 7)              #
#                                                                           #
# Usage:  python src/demo_survey.py "Computer Science" M2 M4                #
#         (the student's major, then the contacts they already know)        #
# Runs Part 3 of bus445_all_in_one.py.                                      #
# ###########################################################################

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bus445_all_in_one as project   # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python src/demo_survey.py "Major" M1 M2 ...')
    project.run_demo(sys.argv[1], [c.upper() for c in sys.argv[2:]])

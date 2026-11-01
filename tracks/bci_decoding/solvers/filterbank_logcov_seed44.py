"""Exact NB-026 FilterBankLogCov replication under Benchopt seed 44."""

import sys
from pathlib import Path

SOLVER_DIR = Path(__file__).resolve().parent
if str(SOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVER_DIR))

from filterbank_logcov import Solver as FilterBankLogCovSolver


class Solver(FilterBankLogCovSolver):
    """Separate output namespace prevents checkpoint reuse across seeds."""

    name = "FilterBankLogCovSeed44"

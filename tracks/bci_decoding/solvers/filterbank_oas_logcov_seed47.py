"""Exact NB-030 OAS FilterBankLogCov replication under Benchopt seed 47."""

import sys
from pathlib import Path

SOLVER_DIR = Path(__file__).resolve().parent
if str(SOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVER_DIR))

from filterbank_oas_logcov import Solver as FilterBankOASLogCovSolver


class Solver(FilterBankOASLogCovSolver):
    """Separate output namespace prevents NB-030 checkpoint reuse."""

    name = "FilterBankOASLogCovSeed47"

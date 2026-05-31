"""Marquee agent-evaluation harness (Prime Intellect Verifiers bounty).

Scores the live Pulse/Signal/Cue agents with Verifiers-style rubrics: forecast
invariants + narrative grounding. Uses the ``verifiers`` framework when installed,
a faithful local scorer otherwise.

    from marquee.verify import run_suite
    run_suite()                       # all demo businesses
    python -m marquee.verify          # CLI
    GET /api/verify                   # judge-facing pass-rate
"""

from marquee.verify.environment import VERIFIERS_AVAILABLE, Rubric
from marquee.verify.suite import evaluate_business, run_suite

__all__ = ["run_suite", "evaluate_business", "Rubric", "VERIFIERS_AVAILABLE"]

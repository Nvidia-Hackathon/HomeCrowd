"""CLI: ``python -m marquee.verify [--json] [--business <id> ...]``."""

from __future__ import annotations

import argparse
import json
import sys

from marquee.verify.suite import run_suite


def main() -> None:
    p = argparse.ArgumentParser(
        prog="python -m marquee.verify",
        description="Marquee agent-evaluation suite (Verifiers rubrics)",
    )
    p.add_argument("--business", action="append", default=None,
                   help="Limit to these business ids (repeatable)")
    p.add_argument("--json", action="store_true", help="Emit the full JSON report")
    args = p.parse_args()

    report = run_suite(args.business)

    if args.json:
        print(json.dumps(report, indent=2))
        return

    print(f"\nMarquee agent eval — framework: {report['framework']}")
    print(f"Overall score {report['overall_score']:.3f} · "
          f"pass-rate {report['pass_rate']*100:.0f}% "
          f"(threshold {report['pass_threshold']:.2f})\n")
    for r in report["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  [{mark}] {r['business_name']:<28} score={r['score']:.3f}")
        fc, na = r["forecast"]["rewards"], r["narrative"]["rewards"]
        print(f"         forecast  {fc}")
        print(f"         narrative {na}  (scored_by={r['narrative']['scored_by']})")
    print()


if __name__ == "__main__":
    main()

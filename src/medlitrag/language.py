import argparse
import json


def spanish_readiness_report(
    native_spanish_ratio: float = 0.0,
    licence_confirmed: bool = False,
    english_recall_at_10: float = 0.0,
    spanish_recall_at_10: float = 0.0,
) -> dict:
    report = {
        "native_spanish_ratio": native_spanish_ratio,
        "licence_confirmed": licence_confirmed,
        "recall_at_10_gap": english_recall_at_10 - spanish_recall_at_10,
        "native_spanish_pass": native_spanish_ratio >= 0.95,
        "licence_pass": licence_confirmed,
        "recall_pass": (english_recall_at_10 - spanish_recall_at_10) <= 0.10,
    }
    report["enabled"] = (
        report["native_spanish_pass"] and report["licence_pass"] and report["recall_pass"]
    )
    return report


def spanish_readiness_main() -> None:
    parser = argparse.ArgumentParser(description="Check Spanish partition readiness")
    parser.add_argument("--native-spanish-ratio", type=float, default=0.0)
    parser.add_argument("--licence-confirmed", action="store_true")
    parser.add_argument("--english-recall-at-10", type=float, default=0.0)
    parser.add_argument("--spanish-recall-at-10", type=float, default=0.0)
    parser.add_argument("--output", default="data/spanish_readiness.json")
    args = parser.parse_args()
    report = spanish_readiness_report(
        args.native_spanish_ratio,
        args.licence_confirmed,
        args.english_recall_at_10,
        args.spanish_recall_at_10,
    )
    print(json.dumps(report, indent=2))

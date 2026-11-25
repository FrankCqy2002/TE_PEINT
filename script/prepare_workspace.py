"""Create empty output directories behind the checked-in experiment links."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    for directory in ("script", "reports"):
        for path in (ROOT / directory).rglob("*"):
            if path.is_symlink():
                target = path.resolve()
                if target.is_relative_to(results):
                    # Result files have extensions. Other links name output directories.
                    folder = target.parent if target.suffix else target
                    folder.mkdir(parents=True, exist_ok=True)

    for dataset in ("ltr10_evolution", "ltr10_primates", "evo2"):
        (ROOT / "data" / dataset / "raw").mkdir(parents=True, exist_ok=True)
    for dataset in ("ltr10_evolution", "ltr10_primates"):
        (ROOT / "data" / dataset / "processed").mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()

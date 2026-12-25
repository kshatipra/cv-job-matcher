"""Ranks jobs for a CV: python3 main.py examples/cv.txt examples/jobs"""

import argparse
from pathlib import Path

from matcher import rank_jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cv", nargs="?", default="examples/cv.txt", help="your CV as a text file")
    parser.add_argument("jobs", nargs="?", default="examples/jobs", help="folder with one .txt per job")
    arguments = parser.parse_args()

    jobs = {path.stem: path.read_text() for path in sorted(Path(arguments.jobs).glob("*.txt"))}
    if not jobs:
        raise SystemExit(f"No .txt files in {arguments.jobs}")

    for place, match in enumerate(rank_jobs(Path(arguments.cv).read_text(), jobs), start=1):
        print(f"{place}. {match.name}  (score {match.score:.2f})")
        print(f"   in both:         {', '.join(match.shared_words) or '-'}")
        print(f"   only in the job: {', '.join(match.missing_words) or '-'}\n")


if __name__ == "__main__":
    main()

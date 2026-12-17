"""Build provisional case or site-period metadata before target review."""

import argparse
import re
from pathlib import Path

from cscience.features.benchmark.optimization.inputs import Gallery, verify_selection
from cscience.features.benchmark.optimization.review import freeze


def source_group(dataset, filename):
    stem = Path(filename).stem
    if dataset == "mvk":
        match = re.fullmatch(r"([A-Za-z]+)\d*_([A-Za-z]*\d{4})_\d+", stem)
        if not match:
            raise ValueError(f"Check site and session for {filename}")
        site, period = match.groups()
        return {"site": site, "group": f"{site}_{period}"}
    if dataset == "lhe" and re.fullmatch(r"LHE\d+", stem):
        return {"site": "LHE", "group": stem}
    raise ValueError(f"Check case for {filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for dataset in ("lhe", "mvk"):
        gallery = Gallery.open(args.workspace.resolve(), dataset, "full-v1")
        ids = {sid for _, _, sid in gallery.variants() if sid}
        refs = set().union(*(verify_selection(gallery, sid) for sid in ids))
        sources = {row["sha256"]: row["path"] for row in gallery.samples.values()}
        records = {
            sha: dict(source_group(dataset, path), reference=sha in refs) for sha, path in sources.items()
        }
        freeze(args.output / f"{dataset}.json", records)
        print(
            dataset,
            len(records),
            "videos,",
            len({r["group"] for r in records.values()}),
            "provisional groups,",
            len(refs),
            "reference videos. Confirm before testing.",
        )


if __name__ == "__main__":
    main()

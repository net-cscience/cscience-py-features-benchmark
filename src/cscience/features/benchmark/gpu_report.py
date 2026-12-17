"""Summarize a completed SPOT GPU group from its parent summary and child JSONL journals."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median


def intervals(spans, frequency):
    """Count distinct workers. Half-open intervals that just touch never overlap."""
    changes = defaultdict(list)
    total = 0
    for worker, begin, end in spans:
        if end < begin or frequency <= 0:
            raise ValueError("Invalid monotonic interval")
        changes[begin].append((worker, 1))
        changes[end].append((worker, -1))
        total += end - begin
    active = defaultdict(int)
    union = simultaneous = 0
    previous = None
    for tick, updates in sorted(changes.items()):
        if previous is not None:
            if active:
                union += tick - previous
            if len(active) > 1:
                simultaneous += tick - previous
        for worker, change in updates:
            active[worker] += change
            if not active[worker]:
                del active[worker]
        previous = tick
    return dict(work_s=total / frequency, active_s=union / frequency, simultaneous_s=simultaneous / frequency)


def journals(path, group):
    for item in path.parent.glob("index-*.jsonl"):
        with item.open(encoding="utf-8-sig") as stream:
            first = stream.readline()
            if group not in first:
                continue
            head = json.loads(first)
            if head.get("groupId") == group:
                yield head, stream


def report(path):
    meta = json.loads(path.read_text(encoding="utf-8-sig"))
    frequency = meta["frequency"]
    seconds = (meta["drained"] - meta["begin"]) / frequency
    if meta["code"] != 0 or meta["paused"] or seconds <= 0:
        raise ValueError("Only successful uninterrupted runs can be compared")
    seen, sources, features = set(), {}, {}
    spans, cuda, stage_times = defaultdict(list), defaultdict(list), defaultdict(float)
    for first, stream in journals(path, meta["group"]):
        gpu = first["gpu"]
        if gpu in seen or gpu not in meta["uuids"]:
            raise ValueError("Duplicate or unassigned GPU journal")
        seen.add(gpu)
        last = None
        published = 0
        for event in _events(first, stream):
            if (event["groupId"] != meta["group"] or event["runId"] != first["runId"]
                    or event["gpu"] != gpu or event["frequency"] != frequency or event["schemaId"] != meta["schema"]
                    or (last and last["stage"] == "index")):
                raise ValueError("Inconsistent run or clock")
            last = event
            stage = event["stage"]
            if stage not in ("feature", "gpu.batch", "source"):
                continue
            row = event["counts"]
            source = event["sourceId"]
            if not source or event["outcome"] != "succeeded":
                raise ValueError("Invalid source event")
            if stage == "source":
                if source in sources:
                    raise ValueError("Duplicate committed source")
                sources[source] = (row["frames"], row["pairs"], row["resultRows"])
                published += 1
                continue
            name = row["feature"]
            if stage == "gpu.batch":
                if row["cudaMs"] is not None:
                    cuda[name].append(row["cudaMs"])
                for field in ("encodeMs", "bridgeMs", "convertMs"):
                    stage_times[field] += row[field]
                continue
            key = (source, name)
            if key in features or not meta["begin"] <= event["startTicks"] <= event["endTicks"] <= meta["drained"]:
                raise ValueError("Duplicate or out-of-range feature interval")
            features[key] = row["frames"]
            spans[name].append((gpu, event["startTicks"], event["endTicks"]))
        if (last is None or last["stage"] != "index" or last["outcome"] != "succeeded"
                or last["counts"]["dropped"] or last["counts"]["throughput"]["publishedSources"] != published):
            raise ValueError("Incomplete or failed worker journal")
    if len(seen) != len(meta["uuids"]) or not sources or len(sources) != meta["sources"]:
        raise ValueError("Missing worker journal or incomplete manifest")
    if not features or any(src not in sources or n != sources[src][0] for (src, _), n in features.items()):
        raise ValueError("Feature and publication counts disagree")

    all_spans = [span for group in spans.values() for span in group]
    workload = json.dumps([sorted(sources.items()), sorted(features.items())])
    return dict(group=meta["group"], devices=sorted(seen), wall_s=meta["wall"], extraction_s=seconds,
                frames_s=sum(v[0] for v in sources.values()) / seconds, sources_min=60 * len(sources) / seconds,
                profile=meta["profile"], slots=meta["writers"], adaptive=meta["adaptive"],
                coverage_sha256=hashlib.sha256(workload.encode()).hexdigest(),
                overall=intervals(all_spans, frequency), batch_host_ms=dict(stage_times),
                providers={name: dict(**intervals(items, frequency),
                                      inputs_s=sum(n for (_, feature), n in features.items() if feature == name) / seconds,
                                      cuda_event_ms=sum(cuda[name]) if cuda[name] else None)
                           for name, items in spans.items()})


def _events(first, stream):
    yield first
    for line in stream:
        yield json.loads(line)


def compare(runs):
    if len({r["group"] for r in runs}) != len(runs):
        raise ValueError("Repeated group")
    if len({(r["coverage_sha256"], r["profile"], r["slots"]) for r in runs}) != 1 or any(r["adaptive"] for r in runs):
        raise ValueError("Compare identical manifests, profiles and fixed writer totals")
    times = defaultdict(list)
    for run in runs:
        times[tuple(run["devices"])].append(run["wall_s"])
    single = [key for key in times if len(key) == 1]
    if len(single) != 1 or len(times) != 2 or min(map(len, times.values())) < 3:
        raise ValueError("Supply three or more repeats of one reference card and one dual-GPU configuration")
    dual = next(key for key in times if key != single[0])
    if len(dual) != 2 or single[0][0] not in dual:
        raise ValueError("The reference GPU must be one of the two measured GPUs")
    return median(times[single[0]]) / median(times[dual])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    try:
        runs = [report(path) for path in args.summaries]
        print(json.dumps(dict(runs=runs, wall_speedup=compare(runs) if args.compare else None),
                         indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError, ZeroDivisionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

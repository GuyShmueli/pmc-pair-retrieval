"""Recompute the reported retrieval statistics from saved outcomes on CPU."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .metrics import PAIRED_BOOTSTRAP_SEED, paired_group_ci

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURE = RESULTS / "figures/source_data"
TASKS = ("image_to_image", "image_text_to_image")
MODELS = ("pretrained", "fine_tuned")
FAMILIES = ("modality", "anatomy", "diagnosis")


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def checked(path, sha256):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Wrong edition or modified file: {path.name}")
    return data


def median_intervals(ranks, groups):
    """Table 9. Draw whole groups and retain every query, including repeats."""
    names, index = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(PAIRED_BOOTSTRAP_SEED)
    medians = np.empty((5000, 2))
    for i in range(len(medians)):
        draw = rng.integers(len(names), size=len(names), dtype=np.int32)
        weights = np.bincount(draw, minlength=len(names))[index]
        medians[i] = np.median(np.repeat(ranks, weights, axis=0), axis=0)
    paired = np.column_stack((medians, medians[:, 1] - medians[:, 0]))
    return np.percentile(paired, [2.5, 97.5], axis=0).T.tolist()


def original():
    """Table 9 and the three Table 10 controls available from saved v1 outcomes."""
    split = json.loads((ROOT / "data/article_disjoint_split.json").read_bytes())
    test = sorted(q for q, part in split.items() if part == "test")
    data = sorted(rows(FIGURE / "per_query.csv"), key=lambda r: r["query_id"])
    controls = rows(RESULTS / "controls_v1.csv")
    groups = np.array([r["article_group"] for r in data])
    if (len(test), len(set(groups))) != (8096, 1335) or any(
            [r["query_id"] for r in table] != test for table in (data, controls)):
        raise ValueError("Expected the complete, aligned v1 test queries")

    def compare(values):
        delta = values[:, 1] - values[:, 0]
        return dict(zip(MODELS, values.mean(axis=0).tolist()), change=float(delta.mean()),
                    ci=paired_group_ci(delta, groups))

    table = {}
    extra = {"multimodal_as_image_R10_percent": 100 * np.mean([float(r["it_as_image"]) for r in controls])}
    for task in TASKS:
        def matrix(source, field):
            return np.array([[float(r[f"{task}_{m}_{field}"]) for m in MODELS] for r in source])

        ranks = matrix(data, "first_rel_rank")
        a, b = np.median(ranks, axis=0)
        base_ci, tuned_ci, change_ci = median_intervals(ranks, groups)
        table[task] = {
            "R@10": compare(100 * matrix(data, "R@10_fraction")),
            "Hit@10": compare(100 * matrix(data, "Hit@10_fraction")),
            "MRR": compare(1 / ranks),
            "median": dict(pretrained=a, fine_tuned=b, change=b - a,
                           pretrained_ci=base_ci, fine_tuned_ci=tuned_ci, ci=change_ci),
        }
        extra[task + "_indirect_kept"] = compare(100 * matrix(controls, "indirect_kept"))
    extra["multimodal_as_image_change_pp"] = (
        extra["multimodal_as_image_R10_percent"] - table["image_to_image"]["R@10"]["pretrained"])
    return table, extra


def midranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def tail_probability(diff, groups):
    """Two-sided sign-tail check on paired bootstrap changes, with a plus-one correction."""
    names, index = np.unique(groups, return_inverse=True)
    counts = np.bincount(index)
    sums = np.bincount(index, weights=diff)
    rng = np.random.default_rng(PAIRED_BOOTSTRAP_SEED)
    draw = rng.integers(len(names), size=(5000, len(names)), dtype=np.int32)
    sample = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    tail = min(np.count_nonzero(sample <= 0), np.count_nonzero(sample >= 0))
    return min(1.0, 2 * (tail + 1) / (len(sample) + 1))


def categories(folder):
    """Figure 5, category frequency and top-ten label overlap on the original v1 data."""
    split = json.loads((ROOT / "data/article_disjoint_split.json").read_bytes())
    pairs = json.loads(checked(folder / "image_pairs.json",
                               "cda80d74d8ff98f0e6d31dbbf66c9823a109ab37ef51db8c800d16e5da0271d7"))
    labels_raw = checked(folder / "image_labels.jsonl",
                         "ea99b619dd91aebff33a105c09af0b38972f638af0c2ce95f68b4d21c0adde04")
    direct = defaultdict(set)
    for pair in pairs:
        a, b = pair["pair_id"]
        direct[a].add(b)
        direct[b].add(a)
    labels, frequency = {}, Counter()
    for line in labels_raw.splitlines():
        record = json.loads(line)
        q = record["image_id"]
        fields = {f: set(record["labels"][f]) for f in FAMILIES}
        if split[q] == "train":
            frequency.update((f, label) for f in FAMILIES for label in fields[f])
        elif split[q] == "test":
            labels[q] = fields

    queries = {r["query_id"]: r for r in rows(FIGURE / "per_query.csv")}
    if len(queries) != 8096 or queries.keys() != labels.keys():
        raise ValueError("Expected v1 labels for every test query")
    result, tests = {}, []
    for task in TASKS:
        gains, counts = [], []
        for row in rows(FIGURE / "subgroups.csv"):
            family, label = row["family"], row["category"]
            if row["configuration"] != task or family not in FAMILIES or int(row["n_queries"]) < 30:
                continue
            ids = sorted(q for q in labels if label in labels[q][family])
            groups = [queries[q]["article_group"] for q in ids]
            change = np.array([float(queries[q][task + "_fine_tuned_Hit@10_fraction"]) -
                               float(queries[q][task + "_pretrained_Hit@10_fraction"]) for q in ids])
            gains.append(100 * change.mean())
            counts.append(frequency[family, label])
            if not np.isclose(gains[-1], float(row["difference_Hit@10_pp"]), rtol=0, atol=1e-9):
                raise ValueError("Subgroup differs from saved v1 results")
            if len(ids) >= 140 and len(set(groups)) >= 20:
                tests.append((tail_probability(change, groups), task))
        result[task] = {
            "categories_ge30": len(gains),
            "spearman_train_frequency_hit_gain": np.corrcoef(midranks(counts), midranks(gains))[0, 1],
            "macro_hit_gain_pp": np.mean(gains),
        }
        for name in MODELS:
            path = RESULTS / "rankings" / task / (name + "_test.jsonl")
            rankings = [json.loads(s) for s in path.read_bytes().splitlines()]
            if [r["query_id"] for r in rankings] != sorted(queries):
                raise ValueError("Expected sorted v1 rankings")
            matches = unrecorded = missed = 0
            for row in rankings:
                q = row["query_id"]
                if len(row["top10"]) != 10 or len(set(row["top10"])) != 10 or q in row["top10"]:
                    raise ValueError("Invalid saved top ten")
                for image in row["top10"]:
                    same = all((labels[q][f] & labels[image][f]) - {"other"} for f in FAMILIES)
                    matches += same
                    if image not in direct[q]:
                        unrecorded += 1
                        missed += same
            n = len(queries) * 10
            result[task][name] = dict(label_precision_percent=100 * matches / n,
                                      unrecorded_matches_per_ten_percent=100 * missed / n,
                                      share_of_unrecorded_percent=100 * missed / unrecorded)

    # One Benjamini-Hochberg family over both tasks, at a false discovery rate of 0.05.
    if Counter(task for _, task in tests) != {task: 44 for task in TASKS}:
        raise ValueError("Expected 44 displayed categories per task")
    tests.sort()
    k = max((i for i, (p, _) in enumerate(tests, 1) if p <= .05 * i / len(tests)), default=0)
    for task in TASKS:
        result[task]["bh_at_0.05"] = sum(t == task for _, t in tests[:k])
    return result


def revised(folder):
    """Usage Notes. Each column holds a count of direct positives among ten eligible results."""
    data = rows(RESULTS / "recall_v2.0.0.csv")
    ids = [r["query_id"] for r in data]
    n = np.array([int(r["n_pos"]) for r in data])
    if len(ids) != 8078 or ids != sorted(set(ids)) or min(n) < 1:
        raise ValueError("Invalid revised query roster")
    if folder:
        # Both published editions have these exact pair and split files.
        split = json.loads(checked(folder / "article_disjoint_split.json",
                                   "921c3ec57fc5f1ab550d896c6f700fb96447b91f585eb8b7b44965114992e629"))
        pairs = json.loads(checked(folder / "image_pairs.json",
                                   "5d51fef781c7ee9d01ac203343fb6cf5425e9414e8b05f9a29f8544c9b172a26"))
        degree = Counter(i for r in pairs for i in r["pair_id"])
        if ids != sorted(i for i in split if split[i] == "test") or not np.array_equal(n, [degree[i] for i in ids]):
            raise ValueError("Revised test IDs or direct-positive counts differ")
    scores = {}
    for task in ("i2i", "it"):
        for model in ("pretrained", "seed42"):
            key = f"{task}_{model}"
            hits = np.array([int(r[key]) for r in data])
            if np.any((hits < 0) | (hits > np.minimum(n, 10))):
                raise ValueError("Invalid retrieved-positive count")
            # The evaluation stored per-query fractions in float32 before averaging in float64.
            scores[key] = 100 * (hits / n).astype(np.float32).mean(dtype=np.float64)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-data", type=Path, help="Original dataset for category and label analyses")
    parser.add_argument("--revised-data", type=Path, help="Check the revised queries against 2.0.0 or 2.0.1")
    args = parser.parse_args()
    recall = revised(args.revised_data)
    table, extra = original()
    output = {"v1_table9": table, "v1_selected_controls": extra, "v2.0.0_recall_percent": recall}
    if args.v1_data:
        output["v1_categories"] = categories(args.v1_data)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

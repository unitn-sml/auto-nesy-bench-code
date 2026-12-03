"""Export auto-nesy-bench to a folder ready to upload to the Hugging Face Hub.

Writes one JSON Lines file per description style (``detailed`` and
``non_detailed``), one row per task, plus the dataset card (``README.md``)
filled in with the Hub repo id and the per-task table.

Usage:
    python scripts/hf/export.py --repo-id ORG/auto-nesy-bench --out hf-export

Only the Python standard library is needed. The oracles are imported, so
run it from the repository root on a trusted checkout.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # some oracles import fonesy.utils
BENCH = ROOT / "fonesy" / "data" / "auto-nesy-bench"
CARD_TEMPLATE = Path(__file__).with_name("dataset_card.md")
STYLES = {"detailed": "inputs_detailed", "non_detailed": "inputs_non_detailed"}

# Licence of each task's ground truth. road-r's CNF is the requirement set
# released with ROAD-R, which is CC BY-NC-SA 4.0; the others are ours.
LICENSES = {"road-r": "cc-by-nc-sa-4.0"}
DEFAULT_LICENSE = "cc-by-nc-sa-4.0"


def load_oracle(path):
    spec = importlib.util.spec_from_file_location(f"oracle_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dimacs_header(text):
    for line in text.splitlines():
        if line.startswith("p cnf"):
            _, _, n_vars, n_clauses = line.split()
            return int(n_vars), int(n_clauses)
    raise ValueError("DIMACS file without a 'p cnf' header")


def build_rows(style_dir):
    rows = []
    for problem_file in sorted((BENCH / style_dir).glob("*.txt")):
        task = problem_file.stem
        oracle_path = BENCH / "targets" / f"{task}.py"
        dimacs = (BENCH / "targets" / f"{task}.dimacs").read_text()
        oracle = load_oracle(oracle_path)
        names = list(oracle.VARIABLE_NAMES)
        descriptions = getattr(oracle, "VARIABLE_DESCRIPTIONS", None)
        n_vars, n_clauses = dimacs_header(dimacs)
        if len(names) != n_vars:
            raise ValueError(f"{task}: {len(names)} names but {n_vars} DIMACS variables")
        rows.append(
            {
                "task": task,
                "description": problem_file.read_text().strip(),
                "variable_names": names,
                "variable_descriptions": list(descriptions) if descriptions else None,
                "n_vars": n_vars,
                "n_clauses": n_clauses,
                "n_concept_vars": getattr(oracle, "N_CONCEPT_VARS", None),
                "ground_truth_dimacs": dimacs,
                "oracle_source": oracle_path.read_text(),
                "license": LICENSES.get(task, DEFAULT_LICENSE),
            }
        )
    return rows


def task_table(rows):
    lines = ["| Task | Variables | Clauses |", "|------|----------:|--------:|"]
    lines += [f"| `{r['task']}` | {r['n_vars']} | {r['n_clauses']:,} |" for r in rows]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-id", required=True, help="Hub repo id, e.g. ORG/auto-nesy-bench")
    parser.add_argument("--out", type=Path, default=ROOT / "hf-export")
    args = parser.parse_args()

    tables = {}
    for config, style_dir in STYLES.items():
        rows = build_rows(style_dir)
        target = args.out / config / "test.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        tables[config] = rows
        print(f"{config}: {len(rows)} tasks -> {target}")

    if [r["task"] for r in tables["detailed"]] != [r["task"] for r in tables["non_detailed"]]:
        raise ValueError("detailed and non_detailed descriptions cover different tasks")

    card = CARD_TEMPLATE.read_text()
    card = card.replace("{repo_id}", args.repo_id)
    card = card.replace("{n_tasks}", str(len(tables["detailed"])))
    card = card.replace("{task_table}", task_table(tables["detailed"]))
    (args.out / "README.md").write_text(card)
    print(f"card -> {args.out / 'README.md'}")


if __name__ == "__main__":
    main()

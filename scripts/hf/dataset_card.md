---
license: cc-by-nc-sa-4.0
language:
- en
pretty_name: auto-nesy-bench
size_categories:
- n<1K
task_categories:
- text-generation
tags:
- neuro-symbolic
- autoformalization
- sat
- cnf
- dimacs
- logic
- benchmark
configs:
- config_name: detailed
  default: true
  data_files:
  - split: test
    path: detailed/test.jsonl
- config_name: non_detailed
  data_files:
  - split: test
    path: non_detailed/test.jsonl
---

# auto-nesy-bench

**auto-nesy-bench** is a benchmark for auto-formalization in Neuro-Symbolic (NeSy) AI. Given a natural-language description of the domain knowledge of a NeSy task and the list of its Boolean variables, a model has to write the constraint in conjunctive normal form (CNF). The output is compared with an expert-written ground truth by model counting.

- 📄 Paper: [Auto-Formalizing Neuro-Symbolic Predictors](https://arxiv.org/abs/2610.01519)
- 💻 Code: [unitn-sml/auto-nesy-bench-code](https://github.com/unitn-sml/auto-nesy-bench-code)
- 🌐 Website: [unitn-sml.github.io/auto-nesy-bench](https://unitn-sml.github.io/auto-nesy-bench/)

## Usage

```python
from datasets import load_dataset

detailed = load_dataset("{repo_id}", "detailed", split="test")
non_detailed = load_dataset("{repo_id}", "non_detailed", split="test")

task = detailed[0]
print(task["description"])
print(task["variable_names"])
print(task["ground_truth_dimacs"])
```

## Configurations

There are {n_tasks} tasks, each available in two configurations that differ only in how the constraint is described:

- `detailed` (default): the constraint is spelled out step by step.
- `non_detailed`: a shorter description that leaves more to the model.

Each configuration has a single `test` split with one row per task.

## Fields

| Field | Type | Description |
|-------|------|-------------|
| `task` | string | Task identifier |
| `description` | string | Natural-language description of the constraint |
| `variable_names` | list[string] | Name of each variable; variable *i* in the DIMACS is `variable_names[i-1]` |
| `variable_descriptions` | list[string] or null | Short description of each variable |
| `n_vars` | int | Number of variables in the ground-truth CNF |
| `n_clauses` | int | Number of clauses in the ground-truth CNF |
| `n_concept_vars` | int or null | Number of input (concept) variables; the remaining ones are outputs |
| `ground_truth_dimacs` | string | Expert-written ground truth in DIMACS CNF |
| `oracle_source` | string | Python oracle that declares the variables and maps concepts to labels |
| `license` | string | Licence of the task's ground truth |

## Tasks

{task_table}

The perception data of each task (images, videos, text, features) is **not** included here, because most of it cannot be redistributed. The [code repository](https://github.com/unitn-sml/auto-nesy-bench-code) has a `make` target that downloads or generates each one.

## Evaluation

A generated CNF is converted to DIMACS over the same variables and compared with `ground_truth_dimacs` by model counting, which gives precision, recall, F1 and accuracy over the space of assignments. The code repository provides the evaluation pipeline, the prompts for five output formats (DIMACS, natural-language CNF, PySAT, CPMpy, SymPy), and the NeSy experiments (Semantic Probabilistic Layer and Semantic Loss).

## How the ground truth was built

The ground-truth CNFs are compiled with PySAT from the task definitions, except `road-r`, which uses the requirements released with [ROAD-R](https://github.com/EGiunchiglia/ROAD-R). Each CNF is checked against its Python oracle, exhaustively for tasks with at most 20 variables.

## Licence

The dataset is released under CC BY-NC-SA 4.0. The `road-r` ground truth comes from ROAD-R, which uses this licence. The code is BSD-3-Clause. When using a task, please also cite the dataset it is built on (see the code repository for the list).

## Citation

```bibtex
@misc{bortolotti2026autoformalizing,
  title={Auto-Formalizing Neuro-Symbolic Predictors},
  author={Samuele Bortolotti and Weixin Chen and Han Zhao and Andrea Passerini and Stefano Teso and Antonio Vergari},
  year={2026},
  eprint={2610.01519},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2610.01519},
}
```

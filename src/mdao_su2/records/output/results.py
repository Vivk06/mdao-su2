"""The run's results file and the atomic JSON writer."""

import json
import os


def write_json(path, data):
    """Write JSON atomically: a reader never sees a half-written file."""
    temporary = f"{path}.tmp"
    with open(temporary, "w") as stream:
        json.dump(data, stream, indent=2)
    os.replace(temporary, path)


def build_result(cfg, cls, cds, alphas, baseline_cds=None, responses=None):
    points = []
    for i, p in enumerate(cfg.points):
        entry = {"id": p.id, "alpha": float(alphas[i]), "C_L": float(cls[i]), "C_D": float(cds[i])}
        if baseline_cds is not None:
            entry["baseline_C_D"] = float(baseline_cds[i])
            entry["delta_CD_pct"] = (1.0 - entry["C_D"] / entry["baseline_C_D"]) * 100.0
        if responses is not None and responses[i]:
            entry["responses"] = {k: float(v) for k, v in responses[i].items()}
        points.append(entry)
    # run.toml and resolved_config.json hold the name, task, optimizer, Mach
    # and weights; the objective's value and expression are its `responses`
    # entry.
    return {"points": points}


def write_results(cfg, rd, result):
    """The run's one results file, ``results_<task>.json``, at the run root."""
    path = os.path.join(rd.root, f"results_{cfg.execution.task}.json")
    write_json(path, result)

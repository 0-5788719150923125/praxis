"""Where the model's parameters live: a treemap of counts by component.

The sibling of the compute treemap (``praxis/metrics/compute.py``): outer tiles
are the Praxis classes that hold parameters, inner tiles the modules that
register them, area is share of the model. A parameter is credited to the
nearest enclosing module whose class Praxis defines, so a PEER bank's
``nn.Embedding`` counts toward ``ParameterEfficientExpertRetrieval`` rather
than joining every other embedding in one ``Embedding`` tile.

Sparse parameters are the ones only a few rows of which shape any one token.
They are found by rule: a parameter is sparse when every module registering it
is an ``nn.Embedding`` or ``nn.EmbeddingBag``. Every sparse bank in Praxis is
one of these (PEER's experts, product-key attention, token and hash tables),
and a lookup table tied to a dense classifier is registered by that classifier
too, so it counts as dense. The dashboard draws the sparse share of each tile
lighter.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch.nn as nn
from torch.nn.parameter import UninitializedParameter

PARAMETER_DEFAULTS: Dict[str, int] = {
    # Modules listed per class; the tail folds into one residual tile.
    "top_k": 18,
    # Classes shown as their own tiles; the tail folds into "other".
    "max_classes": 14,
}

LOOKUPS = (nn.Embedding, nn.EmbeddingBag)
COMPILED_PREFIX = "_orig_mod."


def _praxis_class(module: nn.Module) -> bool:
    return type(module).__module__.startswith("praxis")


def _owners(model: nn.Module) -> Tuple[Dict[str, str], Dict[str, nn.Module]]:
    """Each module's path mapped to the class name it is credited to, and the
    modules by path."""
    credit: Dict[str, str] = {}
    modules: Dict[str, nn.Module] = {}
    for path, module in model.named_modules(remove_duplicate=False):
        modules[path] = module
        if _praxis_class(module) or not path:
            credit[path] = type(module).__name__
        else:
            parent = path.rpartition(".")[0]
            credit[path] = credit.get(parent, type(module).__name__)
    return credit, modules


def parameter_rows(model: nn.Module) -> List[Dict[str, Any]]:
    """One row per module that registers parameters directly: its path, the
    class it is credited to, its count, and how many of those are sparse.

    A parameter shared between modules is counted once, at its first
    registration. Lazy parameters not yet materialized are left out.
    """
    credit, modules = _owners(model)
    readers: Dict[int, List[nn.Module]] = {}
    for module in modules.values():
        for param in module.parameters(recurse=False):
            readers.setdefault(id(param), []).append(module)

    seen = set()
    rows = []
    for path, module in modules.items():
        count = sparse = 0
        for param in module.parameters(recurse=False):
            if id(param) in seen or isinstance(param, UninitializedParameter):
                continue
            seen.add(id(param))
            count += param.numel()
            if all(isinstance(m, LOOKUPS) for m in readers[id(param)]):
                sparse += param.numel()
        if count:
            name = (
                path[len(COMPILED_PREFIX) :]
                if path.startswith(COMPILED_PREFIX)
                else path
            )
            rows.append(
                {
                    "path": name or "(model)",
                    "group": credit[path],
                    "count": count,
                    "sparse": sparse,
                }
            )
    return rows


def _fold(items: List[Dict[str, Any]], keep: int, name: str) -> List[Dict[str, Any]]:
    """The largest ``keep`` items, plus one residual holding the rest."""
    items = sorted(items, key=lambda r: -r["count"])
    if len(items) <= keep:
        return items
    rest = items[keep:]
    residual = {
        "name": name,
        "count": sum(r["count"] for r in rest),
        "sparse": sum(r["sparse"] for r in rest),
        "residual": True,
        "children": [],
    }
    return items[:keep] + [residual]


def parameter_snapshot(model: nn.Module) -> Dict[str, Any]:
    """Treemap payload for the dashboard, keyed ``parameter_profile``."""
    rows = parameter_rows(model)
    total = sum(r["count"] for r in rows)
    if not total:
        return {}
    groups: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        group = groups.setdefault(
            row["group"],
            {"name": row["group"], "count": 0, "sparse": 0, "children": []},
        )
        group["count"] += row["count"]
        group["sparse"] += row["sparse"]
        group["children"].append(
            {"name": row["path"], "count": row["count"], "sparse": row["sparse"]}
        )
    for group in groups.values():
        group["children"] = _fold(
            group["children"], PARAMETER_DEFAULTS["top_k"], "(other modules)"
        )
    shown = _fold(list(groups.values()), PARAMETER_DEFAULTS["max_classes"], "other")
    for item in shown:
        item["share"] = item["count"] / total
        item.setdefault("residual", False)
        for child in item["children"]:
            child["share"] = child["count"] / total
            child.setdefault("residual", False)
    return {
        "parameter_profile": {
            "total": total,
            "sparse": sum(r["sparse"] for r in rows),
            "groups": shown,
        }
    }


PARAMETER_METRIC_DESCRIPTIONS: Dict[str, dict] = {
    "parameter_profile": {
        "description": (
            "Where the model's parameters live, by the component that holds them. "
            "Tile area is share of the model; the lighter part is sparse, a few rows "
            "per token."
        ),
        "snapshot": {
            "title": "Parameters by Component",
            "renderer": "parameter_treemap",
            "group": "Compute",
            "order": 129,
        },
    },
}

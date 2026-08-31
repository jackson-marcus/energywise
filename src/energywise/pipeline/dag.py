"""Stage graph for the measurement & verification (M&V) run.

The graph is not decorative: `descendants` is what lets the executor abandon
the rest of a run when a gate refuses. Note that `validate` sits *after*
`features` -- the sufficiency check that matters most (is the reporting
period's weather inside the range the baseline model was fitted over?) is
expressed in degree-day terms, so the features have to exist before it can be
asked.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StepSpec:
    name: str
    requires: tuple[str, ...]
    #: Steps that can refuse, halting everything downstream of them.
    is_gate: bool = False


DAG_STEPS: tuple[StepSpec, ...] = (
    StepSpec("ingest", ()),
    StepSpec("features", ("ingest",)),
    StepSpec("validate", ("features",), is_gate=True),
    StepSpec("train", ("validate",)),
    StepSpec("evaluate", ("train",), is_gate=True),
    StepSpec("register", ("evaluate",)),
)


def predecessors(steps: tuple[StepSpec, ...] = DAG_STEPS) -> dict[str, tuple[str, ...]]:
    return {step.name: step.requires for step in steps}


def topological_order(steps: tuple[StepSpec, ...] = DAG_STEPS) -> list[str]:
    """Deterministic topological order; raises on a cycle or a dangling edge."""
    known = {step.name for step in steps}
    for step in steps:
        missing = set(step.requires) - known
        if missing:
            raise ValueError(f"step {step.name!r} requires unknown step(s) {sorted(missing)}")
    remaining = {step.name: set(step.requires) for step in steps}
    ordered: list[str] = []
    while remaining:
        ready = sorted(name for name, deps in remaining.items() if not deps)
        if not ready:
            raise RuntimeError(f"cycle in M&V graph among {sorted(remaining)}")
        name = ready[0]
        ordered.append(name)
        remaining.pop(name)
        for deps in remaining.values():
            deps.discard(name)
    return ordered


def descendants(name: str, steps: tuple[StepSpec, ...] = DAG_STEPS) -> set[str]:
    """Every step that transitively depends on `name`.

    When a gate refuses, these are exactly the stages that must not run: their
    outputs would be arithmetic over data the gate just declared unusable.
    """
    preds = predecessors(steps)
    if name not in preds:
        raise KeyError(f"unknown step {name!r}")
    out: set[str] = set()
    changed = True
    while changed:
        changed = False
        for step, requires in preds.items():
            if step in out or step == name:
                continue
            if name in requires or out.intersection(requires):
                out.add(step)
                changed = True
    return out


def gate_steps(steps: tuple[StepSpec, ...] = DAG_STEPS) -> tuple[str, ...]:
    return tuple(step.name for step in steps if step.is_gate)

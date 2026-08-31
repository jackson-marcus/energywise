"""Command line entry point for measurement & verification runs."""

from __future__ import annotations

import json

import pandas as pd
import typer

from energywise.pipeline.dag import DAG_STEPS, topological_order
from energywise.pipeline.executor import SavingsVerifier, changepoint_for
from energywise.settings import get_config, resolve_path

app = typer.Typer(help="Verify retrofit savings against a weather-normalized baseline.")


@app.command("plan")
def plan() -> None:
    """Print the M&V stage order and which stages can refuse."""
    gates = {step.name for step in DAG_STEPS if step.is_gate}
    typer.echo(
        " -> ".join(f"{name}*" if name in gates else name for name in topological_order())
    )
    typer.echo("(* stages marked with an asterisk can refuse and halt everything downstream)")


@app.command("verify")
def verify(
    building_id: int = typer.Option(..., "--building", help="Building to verify."),
    reporting_days: int = typer.Option(60, help="Length of the post-changepoint window."),
    changepoint_hour: int = typer.Option(
        None, help="Explicit retrofit hour; overrides --reporting-days."
    ),
) -> None:
    """Run the M&V pipeline for one building and print the report as JSON."""
    cfg = get_config()
    meters = pd.read_parquet(resolve_path(cfg["data"]["processed_dir"]) / "meters.parquet")
    frame = meters[meters["building_id"] == building_id]
    if frame.empty:
        raise typer.BadParameter(f"no meter data for building {building_id}")
    cp = changepoint_hour if changepoint_hour is not None else changepoint_for(frame, reporting_days)
    report = SavingsVerifier(cfg).run(frame, building_id, cp)
    typer.echo(json.dumps(report, indent=1, default=str))


def main() -> None:
    app()


if __name__ == "__main__":
    main()

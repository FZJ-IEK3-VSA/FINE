"""Tests for the fn.runMGA driver in fine/expansionModules/modellingToGenerateAlternatives.py.

Objective/cost-constraint construction is covered separately in test_mga_objectives.py;
shared fixtures and helpers live in conftest.py.
"""

from pathlib import Path

import pandas as pd
import pytest
from netCDF4 import Dataset as NCDataset

from fine.IOManagement.xarrayIO import readNetCDFtoEnergySystemModel
from fine.utils import ImplementedSolvers

from .conftest import (
    MAX_IMPORT,
    MAX_WIND,
    MIN_WIND,
    SLACK,
    build_esM,
    build_optimized_esM,
    count_solves,
    objective_terms,
    run_mga,
    summary_value,
    variables,
)

################################################################################
#                                    runMGA                                    #
################################################################################


def test_runMGA_results(mga_run):
    """Sanity-checks the results dict of one MGA run: structure, cost-within-slack, and
    that each alternative's mgaObjective matches its own summary.
    """
    esM, optimum, results = mga_run

    # Structure: one entry per objective plus costOptimal, with the expected keys
    assert list(results) == ["costOptimal", "min wind", "max wind", "max import"]
    assert results["costOptimal"]["cost"] == pytest.approx(optimum)
    # The cost-optimal solution of the optimized model is reused, not solved again
    assert results["costOptimal"]["status"] == "reused"
    for name in ["min wind", "max wind", "max import"]:
        assert {"cost", "status", "mgaObjective", "summary"} <= set(results[name]), name
        assert results[name]["status"] == "optimal", name

    # Every result stays within the cost slack, costOptimal included
    for name, result in results.items():
        assert result["cost"] <= optimum * (1 + SLACK) * (1 + 1e-6), name

    # Each summary belongs to its own alternative: the MGA objective is its wind capacity
    windCapacity = {
        name: summary_value(result["summary"], "SourceSinkModel", "Wind", "capacity")
        for name, result in results.items()
    }
    for name in ["max wind", "min wind"]:
        assert results[name]["mgaObjective"] == pytest.approx(windCapacity[name])
    assert windCapacity["max wind"] >= windCapacity["costOptimal"] - 1e-6
    assert windCapacity["min wind"] < windCapacity["costOptimal"] - 1e-3

    # Operation variables are weighted with their annual sum
    importResult = results["max import"]
    assert importResult["mgaObjective"] == pytest.approx(
        summary_value(
            importResult["summary"],
            "SourceSinkModel",
            "Electricity import",
            "operation_annual",
        )
    )


def test_runMGA_zero_slack_keeps_optimal_cost():
    esM = build_optimized_esM()
    optimum = esM.pyM.Obj()
    results = run_mga(esM, [MIN_WIND], slack=0)
    assert results["min wind"]["cost"] == pytest.approx(optimum, rel=1e-6)


def test_runMGA_time_series_aggregation():
    # Three periods in two typical periods, so the typical periods occur differently often
    esM = build_esM()
    esM.aggregateTemporally(n_clusters=2, period_duration=2, segments=None)
    esM.optimize(
        timeSeriesAggregation=True,
        solver=ImplementedSolvers.STANDARD_SOLVER.value,
    )
    optimum = esM.pyM.Obj()
    assert sorted(esM.periodOccurrences[0]) == [1, 2]

    results = run_mga(esM, [MAX_IMPORT], timeSeriesAggregation=True)

    # The operation of the typical periods is weighted with their occurrences, so the
    # objective is the annual operation (rebuilt here to inspect it: runMGA restores the
    # cost objective before returning)
    coefs = objective_terms(esM, MAX_IMPORT)
    operations = variables(esM, "op_srcSnk")
    assert coefs == pytest.approx(
        {
            name: esM.periodOccurrences[var.index()[2]][var.index()[3]]
            / esM.numberOfYears
            for name, var in operations.items()
            if var.index()[1] == "Electricity import"
        }
    )
    result = results["max import"]
    assert result["cost"] <= optimum * (1 + SLACK) * (1 + 1e-6)
    assert result["mgaObjective"] == pytest.approx(
        summary_value(
            result["summary"],
            "SourceSinkModel",
            "Electricity import",
            "operation_annual",
        )
    )


def test_runMGA_multiple_investment_periods():
    esM = build_optimized_esM(numberOfInvestmentPeriods=2, investmentPeriodInterval=5)
    optimum = esM.pyM.Obj()

    results = run_mga(esM, [MAX_WIND])

    # The capacities of both investment periods are part of the objective (rebuilt here
    # to inspect it: runMGA restores the cost objective before returning)
    coefs = objective_terms(esM, MAX_WIND)
    capacities = variables(esM, "cap_srcSnk")
    assert {capacities[name].index()[2] for name in coefs} == {0, 1}
    assert results["max wind"]["cost"] <= optimum * (1 + SLACK) * (1 + 1e-6)


def test_runMGA_start_year():
    esM = build_optimized_esM(startYear=2020)
    results = run_mga(esM, [MAX_WIND])
    assert list(results) == ["costOptimal", "max wind"]


def test_runMGA_twice():
    # The second call must restore FINE's cost objective instead of taking the MGA
    # objective of the first call as the cost
    esM = build_optimized_esM()
    optimum = esM.pyM.Obj()
    first = run_mga(esM, [MAX_WIND])
    second = run_mga(esM, [MAX_WIND])
    assert second["costOptimal"]["cost"] == pytest.approx(optimum)
    assert second["max wind"]["cost"] == pytest.approx(first["max wind"]["cost"])
    assert second["max wind"]["mgaObjective"] == pytest.approx(
        first["max wind"]["mgaObjective"]
    )


def test_runMGA_duplicate_objective_names():
    esM = build_optimized_esM()
    with pytest.raises(ValueError):
        run_mga(esM, [MAX_WIND, dict(MAX_WIND, sense="min")])


@pytest.mark.parametrize(
    "declareFirst, expectedCostOptimalStatus",
    [(False, "reused"), (True, "optimal")],
    ids=["undeclared", "declared"],
)
def test_runMGA_solves_initial_model(mga_run, declareFirst, expectedCostOptimalStatus):
    """Declares/solves the cost-optimal problem itself when the model isn't optimized
    yet, whether or not it was already declared.

    An undeclared model is solved via runMGA's own declare-and-optimize step, so its
    cost-optimal entry is "reused" from that solve by the time results are collected.
    A declared-but-unsolved model instead goes through runMGA's direct solve, so its
    status is "optimal". Either way, results must match the mga_run baseline.
    """
    _, optimum, expected = mga_run
    esM = build_esM()
    if declareFirst:
        esM.declareOptimizationProblem(timeSeriesAggregation=False)
    results = run_mga(esM, [MAX_WIND], timeSeriesAggregation=False)
    assert results["costOptimal"]["cost"] == pytest.approx(optimum)
    assert results["costOptimal"]["status"] == expectedCostOptimalStatus
    assert results["costOptimal"]["summary"] is not None
    assert results["max wind"]["cost"] == pytest.approx(expected["max wind"]["cost"])
    assert results["max wind"]["mgaObjective"] == pytest.approx(
        expected["max wind"]["mgaObjective"]
    )


def test_runMGA_negative_slack():
    esM = build_optimized_esM()
    with pytest.raises(ValueError):
        run_mga(esM, [MAX_WIND], slack=-0.1)


################################################################################
#                       Cost-optimal start and optimalCost                     #
################################################################################


def test_runMGA_optimalCost(mga_run, monkeypatch):
    _, optimum, expected = mga_run
    esM = build_optimized_esM()
    solves = count_solves(monkeypatch)

    results = run_mga(esM, [MAX_WIND], optimalCost=optimum)

    # Only the alternative is solved; the cost-optimal entry holds the given value
    assert len(solves) == 1
    assert results["costOptimal"] == {
        "cost": optimum,
        "status": "provided",
        "summary": None,
    }
    assert results["max wind"]["mgaObjective"] == pytest.approx(
        expected["max wind"]["mgaObjective"]
    )


def test_runMGA_optimalCost_sets_bound():
    # The cost constraint is built from the given value, not from the solved optimum:
    # with slack 0, the cost may rise above the solved optimum (up to 1.2 * optimum),
    # which could not happen if the bound had been built from the solved optimum instead
    esM = build_optimized_esM()
    optimum = esM.pyM.Obj()
    results = run_mga(esM, [MAX_IMPORT], optimalCost=1.2 * optimum, slack=0)
    assert optimum * (1 + 1e-6) < results["max import"]["cost"]
    assert results["max import"]["cost"] <= 1.2 * optimum * (1 + 1e-6)


def test_runMGA_optimalCost_skips_cost_optimal_solve(mga_run, monkeypatch):
    _, optimum, _ = mga_run
    solves = count_solves(monkeypatch)
    run_mga(build_esM(), [MAX_WIND], optimalCost=optimum, timeSeriesAggregation=False)
    assert len(solves) == 1


################################################################################
#                           Excel and netCDF output                            #
################################################################################


def test_runMGA_writes_excel(mga_run, tmp_path):
    # Reuse the already cost-optimized (and now properly restored) esM of mga_run: the
    # cost-optimal solve is reused, only the small alternative solves re-run.
    esM, _, _ = mga_run
    outdir = Path(tmp_path) / "mga"
    results = run_mga(
        esM,
        [MAX_WIND, MIN_WIND],
        save_mga_results_in_excel=True,
        excelOutputDir=str(outdir),
        excelFilePrefix="Test",
    )

    # One file per solution, named after the objective with file-system safe characters
    fileNames = {
        "costOptimal": "Test_costOptimal.xlsx",
        "max wind": "Test_max_wind.xlsx",
        "min wind": "Test_min_wind.xlsx",
    }
    assert sorted(path.name for path in outdir.iterdir()) == sorted(fileNames.values())

    # Every file holds its own solution, compared by the wind capacity
    for name, result in results.items():
        assert Path(result["excelFile"]) == outdir / fileNames[name]
        summary = pd.read_excel(
            result["excelFile"],
            sheet_name="SourceSinkOptSummary_1dim",
            index_col=[0, 1, 2],
        )
        assert summary.loc[("Wind", "capacity")].sum().sum() == pytest.approx(
            summary_value(result["summary"], "SourceSinkModel", "Wind", "capacity")
        ), name


def test_runMGA_writes_netcdf(mga_run, tmp_path):
    # Appending a group to an existing netCDF file is noticeably slower than the first,
    # fresh write (netCDF4/HDF5 group-append overhead); one alternative is enough to
    # prove multiple groups share one file correctly, so this keeps the appends to one.
    esM, _, _ = mga_run
    results = run_mga(
        esM,
        [MAX_WIND],
        save_mga_results_in_netcdf=True,
        netcdfOutputDir=str(tmp_path),
        netcdfFileName="mga.nc",
    )

    filePath = tmp_path / "mga.nc"
    assert filePath.is_file()

    groupNames = {"costOptimal": "costOptimal", "max wind": "max_wind"}
    for name, groupPrefix in groupNames.items():
        result = results[name]
        reloaded = readNetCDFtoEnergySystemModel(str(filePath), groupPrefix=groupPrefix)
        assert reloaded.objectiveValue == pytest.approx(
            result["mgaObjective"] if name != "costOptimal" else result["cost"]
        )

        with NCDataset(filePath, "r") as root:
            grp = root[groupPrefix]
            assert grp.mgaStatus == result["status"]
            assert grp.mgaCost == pytest.approx(result["cost"])
            if name == "costOptimal":
                assert pd.isna(grp.mgaObjective)
            else:
                assert grp.mgaObjective == pytest.approx(result["mgaObjective"])

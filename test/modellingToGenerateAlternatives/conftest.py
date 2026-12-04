"""Shared fixtures and helpers for the MGA tests (test_mga_objectives.py, test_mga_run.py).

fn.runMGA lives in fine/expansionModules/modellingToGenerateAlternatives.py. The unit
tests in test_mga_objectives.py call its helpers setMGAObjective and
addCostSlackConstraint via the `mga` import; these are the places to adapt if the MGA
functions move.
"""

from types import SimpleNamespace

import pandas as pd
import pyomo.environ as pyomo
import pytest
from pyomo.repn import generate_standard_repn

import fine as fn
from fine.expansionModules import modellingToGenerateAlternatives as mga
from fine.utils import ImplementedSolvers

SLACK = 0.1

MAX_WIND = {
    "name": "max wind",
    "sense": "max",
    "terms": [{"component": "Wind", "variable": "capacity"}],
}
MIN_WIND = dict(MAX_WIND, name="min wind", sense="min")
MAX_IMPORT = {
    "name": "max import",
    "sense": "max",
    "terms": [{"component": "Electricity import", "variable": "operation"}],
}


def run_mga(esM, objectives, slack=SLACK, **kwargs):
    """Run the MGA of an already optimized energy system model for the given objectives."""
    kwargs.setdefault("solver", ImplementedSolvers.STANDARD_SOLVER.value)
    return fn.runMGA(esM, {"slack": slack, "objectives": objectives}, **kwargs)


def build_esM(**esMKwargs):
    """Two regions, six time steps; electricity import keeps the model feasible despite the limited wind capacity.

    esMKwargs are passed on to the EnergySystemModel, e.g. for investment periods.
    """
    locations = ["Region1", "Region2"]
    esM = fn.EnergySystemModel(
        locations=set(locations),
        commodities={"electricity", "heat"},
        numberOfTimeSteps=6,
        commodityUnitsDict={"electricity": r"GW$_{el}$", "heat": r"GW$_{heat}$"},
        hoursPerTimeStep=1,
        costUnit="1e9 Euro",
        lengthUnit="km",
        verboseLogLevel=2,
        **esMKwargs,
    )

    profile = [0.6, 0.7, 0.9, 1.0, 0.9, 0.8]
    esM.add(
        fn.Sink(
            esM=esM,
            name="Electricity demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=pd.DataFrame(
                [[u * 10, u * 20] for u in profile], columns=locations
            ),
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Heat demand",
            commodity="heat",
            hasCapacityVariable=False,
            operationRateFix=pd.DataFrame(
                [[u * 5, u * 5] for u in profile], columns=locations
            ),
        )
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="Electricity import",
            commodity="electricity",
            hasCapacityVariable=False,
            commodityCost=0.2,
        )
    )
    windProfile = [0.05, 0.15, 0.2, 0.0, 0.8, 0.7]
    esM.add(
        fn.Source(
            esM=esM,
            name="Wind",
            commodity="electricity",
            hasCapacityVariable=True,
            operationRateMax=pd.DataFrame(
                [[u, u] for u in windProfile], columns=locations
            ),
            capacityMax=pd.Series([40, 40], index=locations),
            investPerCapacity=1.1,
            opexPerCapacity=0.02,
            interestRate=0.08,
            economicLifetime=20,
        )
    )
    esM.add(
        fn.Conversion(
            esM=esM,
            name="Heat pump",
            physicalUnit=r"GW$_{el}$",
            commodityConversionFactors={"electricity": -1 / 2.5, "heat": 1},
            hasCapacityVariable=True,
            investPerCapacity=0.76,
            opexPerCapacity=0.00646,
            interestRate=0.06,
            economicLifetime=20,
        )
    )
    esM.add(
        fn.Storage(
            esM=esM,
            name="Batteries",
            commodity="electricity",
            hasCapacityVariable=True,
            chargeEfficiency=0.95,
            dischargeEfficiency=0.95,
            doPreciseTsaModeling=False,
            investPerCapacity=0.151,
            opexPerCapacity=0.002,
            interestRate=0.08,
            economicLifetime=22,
        )
    )
    esM.add(
        fn.Transmission(
            esM=esM,
            name="AC cables",
            commodity="electricity",
            hasCapacityVariable=True,
            capacityMax=pd.DataFrame(
                [[0, 10], [10, 0]], index=locations, columns=locations
            ),
            investPerCapacity=0.05,
            interestRate=0.08,
            economicLifetime=40,
        )
    )
    return esM


def build_optimized_esM(**esMKwargs):
    esM = build_esM(**esMKwargs)
    esM.optimize(
        timeSeriesAggregation=False,
        solver=ImplementedSolvers.STANDARD_SOLVER.value,
    )
    return esM


def linear_terms(expr):
    """Return the constant and the coefficients per variable name of a linear expression."""
    repn = generate_standard_repn(expr)
    assert repn.is_linear()
    coefs = {}
    for var, coef in zip(repn.linear_vars, repn.linear_coefs):
        coefs[var.name] = coefs.get(var.name, 0) + coef
    return repn.constant, coefs


def variables(esM, *varNames):
    """Map the names of all variables of the given Pyomo variable components to the variables."""
    return {
        var.name: var
        for varName in varNames
        for var in getattr(esM.pyM, varName).values()
    }


def objective_terms(esM, objSpec):
    """Declare the MGA objective and return its coefficients per variable name."""
    mga.setMGAObjective(esM, objSpec)
    constant, coefs = linear_terms(esM.pyM.Obj.expr)
    assert constant == 0
    return coefs


def expected_coefficients(esM, varName, component, weight, locations=None):
    """Coefficients of a weighted term without time series aggregation.

    Operation variables are weighted with their annual sum, i.e. divided by the number of
    modeled years, capacity variables with the weight itself.
    """
    isOperation = varName.startswith(("op_", "chargeOp_", "dischargeOp_"))
    factor = 1 / esM.numberOfYears if isOperation else 1
    return {
        name: weight * factor
        for name, var in variables(esM, varName).items()
        if var.index()[1] == component
        and (locations is None or var.index()[0] in locations)
    }


def summary_value(summary, model, component, property):
    """Sum of a property of a component over all locations in an optimization summary."""
    return summary[model].loc[(component, property)].sum().sum()


def count_solves(monkeypatch):
    """Count the solves that go through esM.optimize."""
    solves = []
    original = fn.EnergySystemModel._runOptimization

    def _runOptimization(self, *args, **kwargs):
        solves.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(fn.EnergySystemModel, "_runOptimization", _runOptimization)
    return solves


@pytest.fixture(scope="module")
def optimized():
    """Optimized model with its cost expression and cost, for declaring MGA objectives and constraints."""
    esM = build_optimized_esM()
    costExpr = esM.pyM.Obj.expr
    return SimpleNamespace(
        esM=esM,
        costExpr=costExpr,
        optimalCost=pyomo.value(costExpr),
        costTerms=linear_terms(costExpr),
    )


@pytest.fixture(scope="module")
def mga_run():
    """Optimized model after an MGA run with several alternatives, its optimum and the results."""
    esM = build_optimized_esM()
    optimum = esM.pyM.Obj()
    # The first alternative differs from the optimum (at maximum wind capacity), so a
    # result taken before solving it would be noticed
    results = run_mga(esM, [MIN_WIND, MAX_WIND, MAX_IMPORT])
    return esM, optimum, results

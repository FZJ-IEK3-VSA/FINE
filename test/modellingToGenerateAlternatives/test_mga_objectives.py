"""Tests for the MGA objective/cost-constraint building blocks: mga.setMGAObjective and
mga.addCostSlackConstraint in fine/expansionModules/modellingToGenerateAlternatives.py.

Full fn.runMGA runs are covered separately in test_mga_run.py; shared fixtures and
helpers live in conftest.py.
"""

from types import SimpleNamespace

import pyomo.environ as pyomo
import pytest

from fine.expansionModules import modellingToGenerateAlternatives as mga

from .conftest import (
    MAX_WIND,
    SLACK,
    build_optimized_esM,
    expected_coefficients,
    linear_terms,
    objective_terms,
    variables,
)

################################################################################
#                               Cost constraint                                #
################################################################################


def test_costConstraint(optimized):
    esM = optimized.esM
    mga.addCostSlackConstraint(esM, optimized.costExpr, optimized.optimalCost, SLACK)

    constraint = esM.pyM.mgaCostConstraint
    assert pyomo.value(constraint.upper) == pytest.approx(
        optimized.optimalCost * (1 + SLACK)
    )
    assert constraint.lower is None

    # The constrained cost is the objective function of the original optimization
    costConstant, costCoefs = optimized.costTerms
    constant, coefs = linear_terms(constraint.body)
    assert constant == pytest.approx(costConstant)
    assert coefs == pytest.approx(costCoefs)


def test_costConstraint_negative_optimum():
    # Revenues can make the optimal cost negative, the slack still loosens the bound
    pyM = pyomo.ConcreteModel()
    pyM.cost = pyomo.Var()
    esM = SimpleNamespace(pyM=pyM, verboseLogLevel=2)

    mga.addCostSlackConstraint(esM, pyM.cost, -10.0, SLACK)

    assert pyomo.value(pyM.mgaCostConstraint.upper) == pytest.approx(-9.0)


################################################################################
#                                MGA objective                                 #
################################################################################


@pytest.mark.parametrize(
    "sense, pyomoSense",
    [
        ("max", pyomo.maximize),
        ("maximize", pyomo.maximize),
        ("min", pyomo.minimize),
        ("minimize", pyomo.minimize),
    ],
)
def test_objective_sense(optimized, sense, pyomoSense):
    mga.setMGAObjective(optimized.esM, dict(MAX_WIND, sense=sense))
    assert optimized.esM.pyM.Obj.sense == pyomoSense


def test_objective_invalid_sense(optimized):
    with pytest.raises(ValueError):
        mga.setMGAObjective(optimized.esM, dict(MAX_WIND, sense="foo"))


def test_objective_custom_terms(optimized):
    esM = optimized.esM
    coefs = objective_terms(
        esM,
        {
            "name": "custom",
            "terms": [
                {"component": "Wind", "variable": "capacity", "weight": 0.3},
                {"component": "Heat pump", "variable": "operation", "weight": 0.5},
                {
                    "component": "Batteries",
                    "variable": "discharge",
                    "weight": 2.0,
                    "locations": ["Region1"],
                },
            ],
        },
    )

    assert coefs == pytest.approx(
        {
            **expected_coefficients(esM, "cap_srcSnk", "Wind", 0.3),
            **expected_coefficients(esM, "op_conv", "Heat pump", 0.5),
            **expected_coefficients(
                esM, "dischargeOp_stor", "Batteries", 2.0, locations=["Region1"]
            ),
        }
    )


def test_objective_allCapacity(optimized):
    esM = optimized.esM
    coefs = objective_terms(
        esM,
        {
            "name": "all capacity",
            "variableSelection": "allCapacity",
            "defaultWeight": 0.5,
            "weights": {"Wind": 2.0, "Batteries": {"capacity": 3.0}},
            "excludeComponents": ["AC cables"],
        },
    )

    # Every capacity variable is weighted once, the storage capacity included
    assert coefs == pytest.approx(
        {
            **expected_coefficients(esM, "cap_srcSnk", "Wind", 2.0),
            **expected_coefficients(esM, "cap_conv", "Heat pump", 0.5),
            **expected_coefficients(esM, "cap_stor", "Batteries", 3.0),
        }
    )


def test_objective_allCapacityAndOperation(optimized):
    esM = optimized.esM
    coefs = objective_terms(
        esM,
        {
            "name": "all capacity and operation",
            "variableSelection": "allCapacityAndOperation",
            "weights": {"Batteries": {"charge": 0.2}},
        },
    )

    expected = {}
    for varName, component, weight in [
        ("cap_srcSnk", "Wind", 1.0),
        ("op_srcSnk", "Electricity demand", 1.0),
        ("op_srcSnk", "Heat demand", 1.0),
        ("op_srcSnk", "Electricity import", 1.0),
        ("op_srcSnk", "Wind", 1.0),
        ("cap_conv", "Heat pump", 1.0),
        ("op_conv", "Heat pump", 1.0),
        ("cap_stor", "Batteries", 1.0),
        ("chargeOp_stor", "Batteries", 0.2),
        ("dischargeOp_stor", "Batteries", 1.0),
        ("cap_trans", "AC cables", 1.0),
        ("op_trans", "AC cables", 1.0),
    ]:
        expected.update(expected_coefficients(esM, varName, component, weight))
    assert coefs == pytest.approx(expected)


@pytest.mark.parametrize(
    "objSpec, error, match",
    [
        (
            {"terms": [{"component": "Nuclear", "variable": "capacity"}]},
            KeyError,
            "Unknown component",
        ),
        (
            {"terms": [{"component": "Wind", "variable": "charging"}]},
            KeyError,
            "Unknown variable",
        ),
        (
            {"terms": [{"component": "Wind", "variable": "charge"}]},
            ValueError,
            "not available",
        ),
        (
            {"terms": [{"component": "Electricity import", "variable": "capacity"}]},
            ValueError,
            "No variables matched",
        ),
        (
            {
                "terms": [
                    {"component": "Wind", "variable": "capacity", "locations": ["X"]}
                ]
            },
            ValueError,
            "No variables matched",
        ),
        ({"terms": []}, ValueError, "has no terms"),
        ({"variableSelection": "everything"}, ValueError, "variableSelection"),
        (
            {"variableSelection": "allCapacity", "weights": {"Nuclear": 1.0}},
            KeyError,
            "Unknown components",
        ),
        (
            {"variableSelection": "allCapacity", "excludeComponents": ["Nuclear"]},
            KeyError,
            "Unknown components",
        ),
    ],
)
def test_objective_invalid_spec(optimized, objSpec, error, match):
    with pytest.raises(error, match=match):
        mga.setMGAObjective(optimized.esM, {"name": "invalid", **objSpec})


def test_objective_investment_periods_as_years():
    esM = build_optimized_esM(
        numberOfInvestmentPeriods=2, investmentPeriodInterval=5, startYear=2020
    )
    term = {"component": "Wind", "variable": "capacity", "investmentPeriods": [2025]}
    coefs = objective_terms(esM, {"name": "wind 2025", "terms": [term]})

    capacities = variables(esM, "cap_srcSnk")
    assert {capacities[name].index()[2] for name in coefs} == {1}

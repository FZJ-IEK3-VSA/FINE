import fine as fn
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pytest

from fine.utils import ImplementedSolvers


@pytest.mark.parametrize(
    "name, expected_time_dependent, expected_has_values",
    [
        ("capacityVariablesOptimum", False, False),
        ("isBuiltVariablesOptimum", False, False),
        ("operationVariablesOptimum", True, True),
        ("commissioningVariablesOptimum", False, False),
        ("decommissioningVariablesOptimum", False, False),
    ],
)
def test_getOptimalValues_returns_requested_variable_from_esm(
    minimal_test_esM,
    name,
    expected_time_dependent,
    expected_has_values,
):
    """Test getOptimalValues for a requested optimum variable on a real optimized
    EnergySystemModel.

    The test uses the minimal_test_esM fixture from conftest.py, optimizes it,
    and calls getOptimalValues on the real component modeling class stored in
    esM.componentModelingDict.

    It verifies that getOptimalValues returns the expected dictionary structure,
    the correct time-dependency flag, the component model dimension, and real
    values for result categories that are active for the selected component.
    """
    esM = minimal_test_esM

    esM.optimize(
        solver=ImplementedSolvers.STANDARD_SOLVER.value,
    )

    comp_name = "Electricity market"
    component_model = esM.componentModelingDict[esM.componentNames[comp_name]]

    result = component_model.getOptimalValues(name=name, ip=0)

    assert set(result.keys()) == {"values", "timeDependent", "dimension"}
    assert result["timeDependent"] is expected_time_dependent
    assert result["dimension"] == component_model.dimension

    if expected_has_values:
        assert result["values"] is not None
        assert not result["values"].empty
    else:
        assert result["values"] is None


def test_getOptimalValues_returns_all_variables_from_esm(minimal_test_esM):
    """Test getOptimalValues when all optimum variables are requested on a real
    optimized EnergySystemModel.

    If name is 'all', getOptimalValues should return all supported result categories.
    """
    name = "all"
    esM = minimal_test_esM

    esM.optimize(
        solver=ImplementedSolvers.STANDARD_SOLVER.value,
    )

    comp_name = "Electricity market"
    component_model = esM.componentModelingDict[esM.componentNames[comp_name]]

    result = component_model.getOptimalValues(name=name, ip=0)

    expected_variable_names = {
        "capacityVariablesOptimum",
        "isBuiltVariablesOptimum",
        "operationVariablesOptimum",
        "commissioningVariablesOptimum",
        "decommissioningVariablesOptimum",
    }

    assert set(result.keys()) == expected_variable_names

    expected_time_dependent = {
        "capacityVariablesOptimum": False,
        "isBuiltVariablesOptimum": False,
        "operationVariablesOptimum": True,
        "commissioningVariablesOptimum": False,
        "decommissioningVariablesOptimum": False,
    }

    expected_has_values = {
        "capacityVariablesOptimum": False,
        "isBuiltVariablesOptimum": False,
        "operationVariablesOptimum": True,
        "commissioningVariablesOptimum": False,
        "decommissioningVariablesOptimum": False,
    }

    for variable_name in expected_variable_names:
        entry = result[variable_name]

        assert set(entry.keys()) == {"values", "timeDependent", "dimension"}
        assert entry["timeDependent"] is expected_time_dependent[variable_name]
        assert entry["dimension"] == component_model.dimension

        if expected_has_values[variable_name]:
            assert entry["values"] is not None
            assert not entry["values"].empty
        else:
            assert entry["values"] is None


def test_getOptimalValues_rejects_an_unknown_variable_name(minimal_test_esM):
    """An unknown variable name raises an error instead of returning all variables."""
    esM = minimal_test_esM
    esM.optimize(solver=ImplementedSolvers.STANDARD_SOLVER.value)
    component_model = esM.componentModelingDict[
        esM.componentNames["Electricity market"]
    ]

    with pytest.raises(ValueError, match="Unknown variable name 'unknownVariableName'"):
        component_model.getOptimalValues(name="unknownVariableName")


def test_getOptimalValues_rejects_a_variable_without_results(minimal_test_esM):
    """A known variable without results raises an error instead of returning all variables.

    Example: the operation of a model whose results hold only the capacity.
    """
    component_model = minimal_test_esM.componentModelingDict["SourceSinkModel"]
    component_model._rawResults = {0: {"capacity": None}}

    with pytest.raises(ValueError, match="no results for 'operationVariablesOptimum'"):
        component_model.getOptimalValues(name="operationVariablesOptimum")


def test_default_investment_period_is_the_first_one(perfectForesight_test_esM):
    """Without ip, the result accessors use the first investment period.

    The investment periods of perfectForesight_test_esM are named 2020, 2025, ..., 2040,
    so a default of ip=0 would not name any of them.
    """
    esM = perfectForesight_test_esM
    esM.optimize(solver=ImplementedSolvers.STANDARD_SOLVER.value)
    assert esM.investmentPeriodNames[:2] == [2020, 2025]
    component_model = esM.componentModelingDict["SourceSinkModel"]

    # getOptimalValues returns the stored frames themselves, so identity shows which
    # investment period was read.
    default = component_model.getOptimalValues("capacityVariablesOptimum")["values"]
    assert (
        default
        is component_model.getOptimalValues("capacityVariablesOptimum", ip=2020)[
            "values"
        ]
    )
    assert (
        default
        is not component_model.getOptimalValues("capacityVariablesOptimum", ip=2025)[
            "values"
        ]
    )
    assert set(component_model.getOptimalValues()) == set(
        component_model.getOptimalValues(ip=2020)
    )

    summary = esM.getOptimizationSummary("SourceSinkModel")
    assert summary is esM.getOptimizationSummary("SourceSinkModel", ip=2020)
    assert summary is not esM.getOptimizationSummary("SourceSinkModel", ip=2025)

    # the plotting functions pass their ip on to getOptimalValues
    fig, ax = fn.plotOperation(esM, "PV", "PerfectLand", save=False)
    assert len(ax.lines) == 1
    plt.close(fig)

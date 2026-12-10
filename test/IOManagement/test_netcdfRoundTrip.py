"""A model read back from netCDF must equal the model that was written (#915).

The models here cover what the other netCDF tests do not: component classes that pass
inherited arguments through ``**kwargs`` (``ConversionDynamic``, ``ConversionPartLoad``,
``Sink``), a non-integer ``hoursPerTimeStep``, and a model with a single time step.
"""

import inspect

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
import xarray as xr

import fine as fn
from fine.IOManagement import utilsIO
import fine.IOManagement.xarrayIO as xrIO
from fine.IOManagement.dictIO import exportToDict
from fine.utils import ImplementedSolvers
from test.IOManagement.test_xarrayio import assert_nested_xarray_dict_matches


def _subclass_test_esM():
    """Model with the component classes that inherit arguments through ``**kwargs``.

    Methane heater (ConversionDynamic, with maintenance) and electrolyzer
    (ConversionPartLoad) supply a heat and a hydrogen demand. A heat export sink has a
    limit on its yearly full-load hours. The time steps are 1.5 h long.
    """
    numberOfTimeSteps = 8
    hoursPerTimeStep = 1.5
    esM = fn.EnergySystemModel(
        locations={"region1"},
        numberOfTimeSteps=numberOfTimeSteps,
        hoursPerTimeStep=hoursPerTimeStep,
        commodities={"electricity", "methane", "heat", "hydrogen"},
        commodityUnitsDict={
            "electricity": "kW",
            "methane": "kW",
            "heat": "kW",
            "hydrogen": "kW",
        },
        verboseLogLevel=2,
    )
    esM.add(
        fn.ConversionDynamic(
            esM=esM,
            name="Methane heater",
            physicalUnit="kW",
            commodityConversionFactors={"methane": -1, "heat": 1},
            hasCapacityVariable=True,
            capacityMax=77.0,
            investPerCapacity=123.0,
            opexPerOperation=0.5,
            bigM=1000,
            maintenanceTime=3,
            maintenanceOccurrences=1,
        )
    )
    partLoadData = pd.DataFrame({"x": [0.1, 0.4, 0.7, 1.0], "y": [0.5, 0.6, 0.65, 0.6]})
    esM.add(
        fn.ConversionPartLoad(
            esM=esM,
            name="Electrolyzer",
            physicalUnit="kW",
            commodityConversionFactors={"electricity": -1, "hydrogen": 1},
            commodityConversionFactorsPartLoad={
                "electricity": -1,
                "hydrogen": partLoadData,
            },
            nSegments=2,
            hasCapacityVariable=True,
            hasIsBuiltBinaryVariable=True,
            bigM=999,
            investPerCapacity=900.0,
        )
    )
    for name, commodity, cost in (
        ("Heating grid", "heat", 1.0),
        ("Methane purchase", "methane", 0.05),
        ("Electricity purchase", "electricity", 0.1),
    ):
        esM.add(
            fn.Source(
                esM=esM,
                name=name,
                commodity=commodity,
                hasCapacityVariable=False,
                commodityCost=cost,
            )
        )
    for name, commodity in (("Heat demand", "heat"), ("Hydrogen demand", "hydrogen")):
        esM.add(
            fn.Sink(
                esM=esM,
                name=name,
                commodity=commodity,
                hasCapacityVariable=False,
                operationRateFix=pd.Series(
                    [10.0 * hoursPerTimeStep] * numberOfTimeSteps
                ),
            )
        )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Heat export",
            commodity="heat",
            hasCapacityVariable=True,
            investPerCapacity=0.1,
            commodityRevenue=0.06,
            yearlyFullLoadHoursMax=3.0,
        )
    )
    return esM


def _single_time_step_lopf_esM():
    """Two-node model with one time step and an LOPF connection."""
    locations = ["cluster_1", "cluster_2"]
    esM = fn.EnergySystemModel(
        locations=set(locations),
        commodities={"electricity"},
        numberOfTimeSteps=1,
        commodityUnitsDict={"electricity": "GW"},
        hoursPerTimeStep=1,
        verboseLogLevel=2,
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="Source",
            commodity="electricity",
            hasCapacityVariable=False,
            commodityCost=0.1,
            operationRateMax=pd.DataFrame({"cluster_1": [1000.0], "cluster_2": [0.0]}),
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=pd.DataFrame({"cluster_1": [0.0], "cluster_2": [100.0]}),
        )
    )
    esM.add(
        fn.LinearOptimalPowerFlow(
            esM=esM,
            name="DC cables",
            commodity="electricity",
            distances=pd.DataFrame(
                [[0.0, 100.0], [100.0, 0.0]], index=locations, columns=locations
            ),
            reactances=pd.DataFrame(
                [[0.0, 0.1], [0.1, 0.0]], index=locations, columns=locations
            ),
            hasCapacityVariable=False,
        )
    )
    return esM


def _round_trip(esM, tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = str(tmp_path / "round_trip.nc")
    xrIO.writeEnergySystemModelToNetCDF(
        esM, outputFilePath=path, overwriteExisting=True
    )
    return xrIO.readNetCDFtoEnergySystemModel(filePath=path)


def _unnamedAxes(frame):
    frame = frame.rename_axis(index=[None] * frame.index.nlevels)
    if isinstance(frame, pd.DataFrame):
        frame = frame.rename_axis(columns=[None] * frame.columns.nlevels)
    return frame.sort_index()


def _assert_same(actual, expected, path):
    """Compare exported model arguments; a key missing on either side fails."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected a dict, got {actual!r}"
        assert set(actual) == set(expected), (
            f"{path}: missing {set(expected) - set(actual)}, "
            f"unexpected {set(actual) - set(expected)}"
        )
        for key in expected:
            _assert_same(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, pd.DataFrame):
        assert isinstance(actual, pd.DataFrame), f"{path}: got {type(actual)}"
        assert_frame_equal(
            _unnamedAxes(actual), _unnamedAxes(expected), check_dtype=False, obj=path
        )
    elif isinstance(expected, pd.Series):
        assert isinstance(actual, pd.Series), f"{path}: got {type(actual)}"
        # The reader names a series after its netCDF variable (e.g. ts_operationRateMax).
        assert_series_equal(
            _unnamedAxes(actual),
            _unnamedAxes(expected),
            check_dtype=False,
            check_names=False,
            obj=path,
        )
    elif isinstance(expected, float) and np.isnan(expected):
        assert isinstance(actual, float) and np.isnan(actual), f"{path}: {actual!r}"
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _assert_same_inputs(actual, expected):
    for part, actualDict, expectedDict in zip(
        ("model", "components"), exportToDict(actual), exportToDict(expected)
    ):
        _assert_same(actualDict, expectedDict, part)


def _arguments(componentClass):
    return set(inspect.getfullargspec(componentClass.__init__).args) - {"self", "esM"}


@pytest.mark.parametrize(
    "componentClass, parentClass",
    [
        (fn.ConversionDynamic, fn.Conversion),
        (fn.ConversionPartLoad, fn.Conversion),
        (fn.Sink, fn.Source),
    ],
)
def test_export_writes_the_inherited_component_arguments(componentClass, parentClass):
    """These classes take their parent's arguments through **kwargs; all must be exported."""
    esM = _subclass_test_esM()
    _, compDict = exportToDict(esM)
    components = compDict[componentClass.__name__]
    assert components, f"the test model has no {componentClass.__name__}"
    expected = _arguments(componentClass) | _arguments(parentClass)
    for name, exported in components.items():
        missing = expected - set(exported)
        assert not missing, f"{name}: not exported: {sorted(missing)}"


@pytest.mark.parametrize(
    "fixture",
    [
        "minimal_test_esM",
        "single_node_test_esM",
        "multi_node_test_esM_init",
        "dsm_test_esM",
        "balanceLimitConstraint_test_esM",
        "perfectForesight_test_esM",
    ],
)
def test_inputs_survive_the_round_trip(fixture, request, tmp_path):
    esM = request.getfixturevalue(fixture)
    if isinstance(esM, tuple):  # some fixtures return the model with test data
        esM = esM[0]
    _assert_same_inputs(_round_trip(esM, tmp_path), esM)


@pytest.mark.parametrize(
    "build",
    [_subclass_test_esM, _single_time_step_lopf_esM],
    ids=["subclass components", "single time step"],
)
def test_inputs_and_results_survive_the_round_trip(build, tmp_path):
    esM = build()
    esM.optimize(
        timeSeriesAggregation=False,
        solver=ImplementedSolvers.STANDARD_SOLVER.value,
    )
    loaded = _round_trip(esM, tmp_path)

    _assert_same_inputs(loaded, esM)
    assert_nested_xarray_dict_matches(
        xrIO.convertOptimizationOutputToDatasets(loaded)["Results"],
        xrIO.convertOptimizationOutputToDatasets(esM)["Results"],
    )


def _balance_limit_esM():
    """Model with a balance limit per investment period and a pathway balance limit."""
    esM = fn.EnergySystemModel(
        locations={"PerfectLand", "ForesightLand"},
        commodities={"electricity", "CO2"},
        commodityUnitsDict={"electricity": "kW", "CO2": "t/h"},
        numberOfTimeSteps=2,
        hoursPerTimeStep=4380,
        numberOfInvestmentPeriods=2,
        investmentPeriodInterval=5,
        startYear=2020,
        verboseLogLevel=2,
        balanceLimit={
            2020: pd.DataFrame(
                index=["CO2 limit"],
                columns=["PerfectLand", "Total", "lowerBound"],
                data=[[-500.0, -800.0, 0]],
            ),
            2025: pd.DataFrame(
                index=["CO2 limit"],
                columns=["ForesightLand", "lowerBound"],
                data=[[-300.0, 0]],
            ),
        },
        pathwayBalanceLimit=pd.DataFrame(
            index=["CO2 budget"],
            columns=["PerfectLand", "lowerBound"],
            data=[[-1000.0, True]],
        ),
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="Gas plant emissions",
            commodity="CO2",
            hasCapacityVariable=False,
            balanceLimitID="CO2 limit",
            pathwayBalanceLimitID="CO2 budget",
        )
    )
    return esM


def test_balance_limits_survive_the_round_trip(tmp_path):
    esM = _balance_limit_esM()
    loaded = _round_trip(esM, tmp_path)

    _assert_same_inputs(loaded, esM)
    assert isinstance(loaded.balanceLimit, dict)
    assert set(loaded.balanceLimit) == {2020, 2025}
    assert loaded.pathwayBalanceLimit.loc["CO2 budget", "lowerBound"] == True  # noqa: E712


def _optimized_minimal_esM(minimal_test_esM):
    esM = minimal_test_esM
    esM.optimize(
        timeSeriesAggregation=False,
        solver=ImplementedSolvers.STANDARD_SOLVER.value,
    )
    return esM


def test_objective_value_survives_the_round_trip(minimal_test_esM, tmp_path):
    esM = _optimized_minimal_esM(minimal_test_esM)

    loaded = _round_trip(esM, tmp_path)

    assert loaded.objectiveValue == esM.objectiveValue


def test_a_model_read_from_netcdf_is_written_back_with_its_results(
    minimal_test_esM, tmp_path
):
    """Writing a model read from netCDF writes its results and objective value again."""
    esM = _optimized_minimal_esM(minimal_test_esM)
    first = _round_trip(esM, tmp_path / "first")

    second = _round_trip(first, tmp_path / "second")

    assert second.objectiveValue == esM.objectiveValue
    assert_nested_xarray_dict_matches(
        xrIO.convertOptimizationOutputToDatasets(second)["Results"],
        xrIO.convertOptimizationOutputToDatasets(esM)["Results"],
    )


def test_results_without_objective_value_are_written(minimal_test_esM):
    """A file written before the objective value was stored restores results without it.

    Such a model is still written with its results, but without the objective value.
    """
    esM = _optimized_minimal_esM(minimal_test_esM)
    datasets = xrIO.writeEnergySystemModelToDatasets(esM)
    del datasets["Optimization"]

    loaded = xrIO.convertDatasetsToEnergySystemModel(datasets)
    assert loaded.objectiveValue is None

    written = xrIO.writeEnergySystemModelToDatasets(loaded)
    assert "Results" in written
    assert "Optimization" not in written


def test_a_model_without_results_is_written_without_results(minimal_test_esM):
    written = xrIO.writeEnergySystemModelToDatasets(minimal_test_esM)

    assert set(written) == {"Input", "Parameters"}


def test_balance_limit_of_a_file_written_before_the_json_encoding_is_read():
    """Files written before encodeBalanceLimit store a balanceLimit DataFrame row by row.

    The attributes below are those the writer of FINE before #919 produced: one string
    array per row, with the columns sorted, plus the column names and dtypes. A
    pathwayBalanceLimit was written as a Series row by row and cannot be read back.
    """
    balanceLimit = pd.DataFrame(
        index=["CO2 limit"],
        columns=["PerfectLand", "Total", "lowerBound"],
        data=[[-500.0, -800.0, False]],
    ).astype({"PerfectLand": float, "Total": float, "lowerBound": bool})
    written = balanceLimit.reindex(sorted(balanceLimit.columns), axis=1)
    attrs = {
        f"balanceLimit.{idx}": row.to_numpy().astype(str)
        for idx, row in written.iterrows()
    }
    attrs["balanceLimit_columns"] = written.columns.tolist()
    attrs["balanceLimit_dtypes"] = written.dtypes.astype(str).tolist()
    attrs["pathwayBalanceLimit.CO2 budget"] = np.array(["-1000.0", "False"])

    read = utilsIO.processXarrayAttributes(xr.Dataset(attrs=attrs)).attrs

    assert_frame_equal(read["balanceLimit"], written)
    assert read["pathwayBalanceLimit"] is None
    # the row, column and dtype attributes are consumed
    assert {
        key for key in read if key.startswith(("balanceLimit", "pathwayBalanceLimit"))
    } == {"balanceLimit", "pathwayBalanceLimit"}

"""Test the offsets between the states of charge of consecutive periods."""

import numpy as np
import pandas as pd
import pytest

import fine as fn
from fine.utils import ImplementedSolvers

TIME_STEPS_PER_PERIOD = 4
NUMBER_OF_PERIODS = 3
PENALTY = 0.5


def _optimizedModel(timeSeriesAggregation, demand, **storageAttrs):
    """Optimize a storage with a fixed supply of 1 GWh and a fixed demand per time step."""
    numberOfTimeSteps = TIME_STEPS_PER_PERIOD * NUMBER_OF_PERIODS
    esM = fn.EnergySystemModel(
        locations={"loc"},
        commodities={"electricity"},
        commodityUnitsDict={"electricity": "GW"},
        numberOfTimeSteps=numberOfTimeSteps,
        hoursPerTimeStep=1,
        verboseLogLevel=2,
    )
    for component, name, operation in (
        (fn.Source, "Supply", 1),
        (fn.Sink, "Demand", demand),
    ):
        esM.add(
            component(
                esM=esM,
                name=name,
                commodity="electricity",
                hasCapacityVariable=False,
                operationRateFix=pd.DataFrame(
                    {"loc": np.full(numberOfTimeSteps, operation, dtype=float)}
                ),
            )
        )
    # A source and a sink that are more expensive than an offset
    for component, name in ((fn.Source, "Purchase"), (fn.Sink, "Curtailment")):
        esM.add(
            component(
                esM=esM,
                name=name,
                commodity="electricity",
                hasCapacityVariable=False,
                opexPerOperation=1000,
            )
        )
    esM.add(
        fn.Storage(
            esM=esM,
            name="Storage",
            commodity="electricity",
            hasCapacityVariable=True,
            **storageAttrs,
        )
    )
    if timeSeriesAggregation:
        esM.aggregateTemporally(
            numberOfTypicalPeriods=1,
            numberOfTimeStepsPerPeriod=TIME_STEPS_PER_PERIOD,
            segmentation=False,
        )
    esM.optimize(
        timeSeriesAggregation=timeSeriesAggregation,
        solver=ImplementedSolvers.STANDARD_SOLVER.value,
    )
    return esM


# The demand is 1 GWh higher or lower than the supply in every time step. Only an offset
# in the matching direction can close the gap without the expensive source or sink.
@pytest.mark.parametrize("timeSeriesAggregation", [False, True])
@pytest.mark.parametrize(
    "demand, usedOffset, otherOffset, expensiveComponent",
    [
        (2, "socOffsetUp", "socOffsetDown", "Purchase"),
        (0, "socOffsetDown", "socOffsetUp", "Curtailment"),
    ],
)
def test_socOffset(
    timeSeriesAggregation, demand, usedOffset, otherOffset, expensiveComponent
):
    gap = TIME_STEPS_PER_PERIOD * NUMBER_OF_PERIODS

    def expensiveOperation(esM):
        sourceSinkModel = esM.componentModelingDict["SourceSinkModel"]
        operation = sourceSinkModel.operationVariablesOptimum
        return operation.loc[(expensiveComponent, "loc")].sum()

    # The gap is balanced by the storage and only the penalty for the offsets is paid
    esM = _optimizedModel(timeSeriesAggregation, demand, **{usedOffset: PENALTY})
    assert expensiveOperation(esM) == pytest.approx(0)
    assert esM.pyM.Obj() == pytest.approx(PENALTY * gap)

    # An offset in the other direction does not help
    esM = _optimizedModel(timeSeriesAggregation, demand, **{otherOffset: PENALTY})
    assert expensiveOperation(esM) == pytest.approx(gap)

    # Offsets are not allowed by default
    esM = _optimizedModel(timeSeriesAggregation, demand)
    assert expensiveOperation(esM) == pytest.approx(gap)

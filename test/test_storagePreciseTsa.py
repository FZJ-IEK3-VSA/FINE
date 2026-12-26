"""Test the precise limits of the state of charge with time series aggregation."""

import numpy as np
import pandas as pd
import pytest

import fine as fn
from fine.utils import ImplementedSolvers

HOURS_PER_TIME_STEP = 2
TIME_STEPS_PER_PERIOD = 4
# Two types of days. The storage is charged on the days "A" and discharged on the days "B".
DAY_TYPES = "AABBAB"


def _timeSeries(dayA, dayB):
    """Return a time series that repeats the profiles of both day types."""
    profiles = {"A": dayA, "B": dayB}
    return pd.DataFrame({"loc": np.concatenate([profiles[day] for day in DAY_TYPES])})


SOC_MIN = _timeSeries([0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.3])
SOC_MAX = _timeSeries([0.9, 0.9, 0.6, 0.9], [1.0, 1.0, 1.0, 1.0])


def _optimizedModel(numberOfSegments, **storageAttrs):
    """Cluster the six days to two typical periods and optimize the model."""
    esM = fn.EnergySystemModel(
        locations={"loc"},
        commodities={"electricity"},
        commodityUnitsDict={"electricity": "GW"},
        numberOfTimeSteps=TIME_STEPS_PER_PERIOD * len(DAY_TYPES),
        hoursPerTimeStep=HOURS_PER_TIME_STEP,
        verboseLogLevel=2,
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="PV",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateMax=_timeSeries([4, 6, 6, 4], [0, 0, 0, 0]),
        )
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="Backup",
            commodity="electricity",
            hasCapacityVariable=False,
            commodityCost=100,
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=_timeSeries([0, 0, 0, 0], [2, 3, 3, 2]),
        )
    )
    esM.add(
        fn.Storage(
            esM=esM,
            name="Storage",
            commodity="electricity",
            hasCapacityVariable=True,
            chargeRate=1,
            dischargeRate=1,
            investPerCapacity=1,
            **storageAttrs,
        )
    )
    esM.aggregateTemporally(
        numberOfTypicalPeriods=2,
        numberOfTimeStepsPerPeriod=TIME_STEPS_PER_PERIOD,
        segmentation=numberOfSegments is not None,
        numberOfSegmentsPerPeriod=numberOfSegments,
    )
    esM.optimize(
        timeSeriesAggregation=True, solver=ImplementedSolvers.STANDARD_SOLVER.value
    )
    return esM


def _capacity(esM):
    storageModel = esM.componentModelingDict["StorageModel"]
    return storageModel.capacityVariablesOptimum.loc["Storage", "loc"]


@pytest.mark.parametrize("numberOfSegments", [None, 2])
def test_preciseTsaEqualsSimpleTsaWithoutSelfDischarge(numberOfSegments):
    """Without self-discharge and with constant limits, both methods are exact."""
    limits = {"stateOfChargeMin": 0.1, "stateOfChargeMax": 0.9}
    simple = _optimizedModel(numberOfSegments, doPreciseTsaModeling=False, **limits)
    precise = _optimizedModel(numberOfSegments, doPreciseTsaModeling=True, **limits)

    assert _capacity(simple) > 0
    assert _capacity(precise) == pytest.approx(_capacity(simple))
    assert precise.pyM.Obj() == pytest.approx(simple.pyM.Obj())


# With four segments, each segment is one time step, so the result has to be the same.
@pytest.mark.parametrize("numberOfSegments", [None, 4])
def test_preciseTsaLimitsStateOfChargeInEveryPeriod(numberOfSegments):
    """Recalculate the state of charge from the operation and compare it to the limits."""
    selfDischarge = 0.01
    esM = _optimizedModel(
        numberOfSegments,
        doPreciseTsaModeling=True,
        selfDischarge=selfDischarge,
        stateOfChargeMin=SOC_MIN,
        stateOfChargeMax=SOC_MAX,
    )
    storageModel = esM.componentModelingDict["StorageModel"]
    charge = storageModel.chargeOperationVariablesOptimum.loc[("Storage", "loc")]
    discharge = storageModel.dischargeOperationVariablesOptimum.loc[("Storage", "loc")]
    soc = [
        storageModel.stateOfChargeOperationVariablesOptimum.loc["Storage"].iloc[0, 0]
    ]
    for change in charge.to_numpy() - discharge.to_numpy():
        soc.append(soc[-1] * (1 - selfDischarge) ** HOURS_PER_TIME_STEP + change)

    # The state of charge is the same at the beginning and at the end
    assert soc[-1] == pytest.approx(soc[0])

    slackMin = np.array(soc[:-1]) - _capacity(esM) * SOC_MIN["loc"].to_numpy()
    slackMax = _capacity(esM) * SOC_MAX["loc"].to_numpy() - np.array(soc[:-1])
    # Both limits are respected in every time step and used completely in at least one
    assert slackMin.min() == pytest.approx(0, abs=1e-5)
    assert slackMax.min() == pytest.approx(0, abs=1e-5)

"""Tests for `fine.infeasibilityPrechecks.runInfeasibilityPrechecks`.

The energy system model built in `_build_infeasible_esM` is taken from the
example notebook that was used to manually validate the infeasibility
pre-checks. It combines a capacity-limited Wind source, an Electrolyzer,
a battery storage, electricity/hydrogen transmission between three regions
and a fixed hydrogen demand that spikes in the last time step.

With the capacities as given in the notebook, the model is infeasible:
the Electrolyzer's electricity demand (needed to cover the hydrogen
demand) exceeds what the Wind source can supply, both over the whole
time horizon and in the last time step. `runInfeasibilityPrechecks`
is expected to catch this before the optimization problem is even
declared, via `checkJointInputDemandAggregated` and
`checkJointInputDemandPerTimeStep`.

`_build_feasible_esM` is the same model with the Wind, AC cable and
hydrogen pipeline capacities raised, which removes the shortage. It is
used as a control case to guard against false positives.
"""

import numpy as np
import pandas as pd
import pytest

from tsam import ClusterConfig

import fine as fn
import fine.infeasibilityPrechecks
from fine.infeasibilityPrechecks import runInfeasibilityPrechecks


def _problems(esM, check):
    """Return the problems which one pre-check reports, without its name."""
    try:
        runInfeasibilityPrechecks(esM)
    except ValueError as error:
        prefix = f"  - {check}: "
        return [
            line[len(prefix) :]
            for line in str(error).splitlines()
            if line.startswith(prefix)
        ]
    return []


def _build_esm(windCapacityMax, transmissionCapacityMax):
    """Build the example ESM from the notebook with configurable capacities."""
    locations = {"Region1", "Region2", "Region3"}
    commodityUnitDict = {
        "electricity": "GW_el",
        "hydrogen": "GW_H2",
        "heat": "GW_th",
    }
    commodities = {"electricity", "hydrogen", "heat"}

    esM = fn.EnergySystemModel(
        locations=locations,
        commodities=commodities,
        numberOfTimeSteps=4,
        commodityUnitsDict=commodityUnitDict,
        hoursPerTimeStep=1,
        costUnit="1e9 Euro",
        lengthUnit="km",
        verboseLogLevel=0,
    )

    windOperationRateMax = pd.DataFrame(
        {
            "Region1": [1, 1, 1, 1],
            "Region2": [1, 1, 1, 1],
            "Region3": [1, 1, 0, 0],
        }
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="Wind",
            commodity="electricity",
            hasCapacityVariable=True,
            capacityMax=windCapacityMax,
            operationRateMax=windOperationRateMax,
            investPerCapacity=2 * 2190,
            opexPerCapacity=0,
            interestRate=0,
            opexPerOperation=0,
            economicLifetime=1,
        )
    )

    esM.add(
        fn.Conversion(
            esM=esM,
            name="Electrolyzer",
            physicalUnit="GW_el",
            commodityConversionFactors={"electricity": -1, "hydrogen": 0.7},
            hasCapacityVariable=True,
            investPerCapacity=0.5,
            opexPerCapacity=0.5 * 0.025,
            interestRate=0.08,
            economicLifetime=10,
        )
    )

    esM.add(
        fn.Storage(
            esM=esM,
            name="Li-ion batteries",
            commodity="electricity",
            hasCapacityVariable=True,
            capacityMax=1,
            chargeEfficiency=0.95,
            cyclicLifetime=10000,
            dischargeEfficiency=0.95,
            selfDischarge=1 - (1 - 0.03) ** (1 / (30 * 24)),
            chargeRate=1,
            dischargeRate=1,
            doPreciseTsaModeling=False,
            investPerCapacity=0.151,
            opexPerCapacity=0.002,
            interestRate=0.08,
            economicLifetime=22,
        )
    )

    locs = sorted(locations)
    distances = pd.DataFrame(
        np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), index=locs, columns=locs
    )
    eligibility = pd.DataFrame(
        np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), index=locs, columns=locs
    )

    esM.add(
        fn.Transmission(
            esM=esM,
            name="AC cable",
            commodity="electricity",
            losses=0,
            distances=distances,
            hasCapacityVariable=True,
            capacityMax=transmissionCapacityMax,
            locationalEligibility=eligibility,
            investPerCapacity=0.1,
            interestRate=0.08,
            economicLifetime=50,
        )
    )

    esM.add(
        fn.Transmission(
            esM=esM,
            name="hydrogen pipeline",
            commodity="hydrogen",
            losses=0,
            distances=distances,
            capacityMax=transmissionCapacityMax,
            hasCapacityVariable=True,
            locationalEligibility=eligibility,
            investPerCapacity=0.1,
            interestRate=0.08,
            economicLifetime=50,
        )
    )

    demand = pd.DataFrame(
        {
            "Region1": [1, 1, 1, 1],
            "Region2": [0, 0, 0, 0],
            "Region3": [0, 0, 0, 4],
        }
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Hydrogen demand",
            commodity="hydrogen",
            hasCapacityVariable=False,
            operationRateFix=demand,
        )
    )

    return esM


@pytest.fixture
def infeasible_esM():
    """ESM from the notebook: Wind cannot cover the Electrolyzer's demand."""
    return _build_esm(windCapacityMax=1, transmissionCapacityMax=1)


@pytest.fixture
def feasible_esM():
    """Build ESM with enough Wind/transmission capacity to remove the shortage."""
    return _build_esm(windCapacityMax=5, transmissionCapacityMax=5)


def test_runInfeasibilityPrechecks_raises_for_infeasible_esM(infeasible_esM):
    """The notebook's example ESM must be caught before the solver runs."""
    with pytest.raises(ValueError) as excinfo:
        runInfeasibilityPrechecks(infeasible_esM)

    message = str(excinfo.value)
    assert "checkJointInputDemandAggregated" in message
    assert "checkJointInputDemandPerTimeStep" in message
    assert "electricity" in message


def test_runInfeasibilityPrechecks_passes_for_feasible_esM(feasible_esM):
    """Control case: raising the capacities removes the infeasibility.

    Guards against false positives / an overly strict check.
    """
    runInfeasibilityPrechecks(feasible_esM)


def test_runInfeasibilityPrechecks_single_check_reports_the_shortage(
    infeasible_esM,
):
    """The aggregated joint-input-demand check alone must already flag the model."""
    problems = _problems(infeasible_esM, "checkJointInputDemandAggregated")

    assert len(problems) == 1
    assert "electricity" in problems[0]
    assert (
        "Region1" in problems[0]
        and "Region2" in problems[0]
        and "Region3" in problems[0]
    )


# ---------------------------------------------------------------------------
# checkCommodityReachability: catches a structural gap the quantity checks
# cannot see, namely a flexible conversion component whose alternative
# inputs are none of them actually available anywhere in the system.
# ---------------------------------------------------------------------------


@pytest.fixture
def unreachable_flexible_input_esM():
    """Create a boiler that can burn gas OR oil to produce heat, but neither exists.

    The quantity-based checks (`checkJointInputDemand*`, `checkTimeStepBalance`)
    deliberately do not restrict a flexible conversion component by its
    inputs, because the input demand of a flexible conversion cannot be
    assigned to a single commodity (see the comment next to `isFlexible`
    in `fine/infeasibilityPrechecks.py`). They therefore assume the boiler's heat output is
    available up to its capacity, regardless of whether gas or oil can
    actually be supplied. Only `checkCommodityReachability`, which is a
    purely structural/qualitative check, requires at least one of the two
    fuels to be reachable and catches the gap.
    """
    esM = fn.EnergySystemModel(
        locations={"Region1"},
        commodities={"heat", "gas", "oil"},
        numberOfTimeSteps=2,
        commodityUnitsDict={
            "heat": "GW_th",
            "gas": "GW_ch4",
            "oil": "GW_oil",
        },
        hoursPerTimeStep=1,
        costUnit="1e9 Euro",
        lengthUnit="km",
        verboseLogLevel=0,
    )

    # Flexible conversion: {'gas': -1, 'oil': -1.2} is a commodity GROUP,
    # meaning the boiler needs *either* gas *or* oil, not both.
    esM.add(
        fn.Conversion(
            esM=esM,
            name="Flexible boiler",
            physicalUnit="GW_th",
            commodityConversionFactors={"heat": 1, "fuel": {"gas": -1, "oil": -1.2}},
            hasCapacityVariable=True,
            capacityFix=5,
            investPerCapacity=0,
            opexPerCapacity=0,
            interestRate=0,
            economicLifetime=1,
        )
    )
    # Note: no Source produces gas or oil anywhere in the system.

    demand = pd.DataFrame({"Region1": [1, 1]})
    esM.add(
        fn.Sink(
            esM=esM,
            name="Heat demand",
            commodity="heat",
            hasCapacityVariable=False,
            operationRateFix=demand,
        )
    )
    return esM


def test_checkCommodityReachability_flags_unavailable_flexible_input(
    unreachable_flexible_input_esM,
):
    """CheckCommodityReachability alone must catch the missing fuel."""
    problems = _problems(unreachable_flexible_input_esM, "checkCommodityReachability")

    assert len(problems) == 1
    assert "Heat demand" in problems[0]
    assert "heat" in problems[0]
    assert "Region1" in problems[0]


def test_quantity_checks_miss_the_unavailable_flexible_input(
    unreachable_flexible_input_esM,
):
    """Documents the known blind spot: the quantity checks do not see it.

    This is not a bug to fix, it is *why* `checkCommodityReachability`
    exists as a separate, structural check (see its docstring and the
    comment on `isFlexible` in `checkJointInputDemand`/
    `checkTimeStepBalance`). If this test ever starts failing because the
    quantity checks *do* start flagging the problem, the reachability
    check may have become partially redundant - worth a second look, not
    a silent fix.
    """
    esM = unreachable_flexible_input_esM
    assert _problems(esM, "checkJointInputDemandAggregated") == []
    assert _problems(esM, "checkJointInputDemandPerTimeStep") == []
    assert _problems(esM, "checkTimeStepBalance") == []


def test_runInfeasibilityPrechecks_raises_via_reachability_for_flexible_input(
    unreachable_flexible_input_esM,
):
    """End-to-end: the wrapper still raises, driven solely by reachability."""
    with pytest.raises(ValueError) as excinfo:
        runInfeasibilityPrechecks(unreachable_flexible_input_esM)

    assert "checkCommodityReachability" in str(excinfo.value)


# ---------------------------------------------------------------------------
# checkTimeStepBalance: catches a transport bottleneck on a path across an
# intermediate location, which neither a per-location nor a per-island
# balance (nor the joint-input-demand checks) can see.
# ---------------------------------------------------------------------------


@pytest.fixture
def chain_bottleneck_esM():
    """A-B-C chain where A supplies both B and C, bottlenecked on A-B.

    Source capacity (10) and the total demand (3 + 3 = 6) are both fine in
    isolation: every location has enough *direct* import capacity, and the
    connected island has enough pooled supply. But *all* electricity for
    both B and C must physically pass through the A-B link, whose capacity
    (3) is too small for the combined flow of 6. Only the network-wide
    maximum transportable flow in `checkTimeStepBalance` detects this;
    there is no Conversion component, so the
    joint-input-demand checks - which only look at conversion inputs - have
    nothing to check and stay silent.
    """
    locs = ["A", "B", "C"]
    esM = fn.EnergySystemModel(
        locations=set(locs),
        commodities={"electricity"},
        numberOfTimeSteps=1,
        commodityUnitsDict={"electricity": "GW_el"},
        hoursPerTimeStep=1,
        costUnit="1e9 Euro",
        lengthUnit="km",
        verboseLogLevel=0,
    )

    esM.add(
        fn.Source(
            esM=esM,
            name="Plant",
            commodity="electricity",
            hasCapacityVariable=True,
            capacityFix=10,
            investPerCapacity=0,
            opexPerCapacity=0,
            interestRate=0,
            economicLifetime=1,
            locationalEligibility=pd.Series({"A": 1, "B": 0, "C": 0}),
        )
    )

    # Chain topology: A-B and B-C only, no direct A-C link.
    eligibility = pd.DataFrame(
        np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]), index=locs, columns=locs
    )
    capacityMax = pd.DataFrame(
        np.array([[0, 3, 0], [3, 0, 10], [0, 10, 0]]), index=locs, columns=locs
    )
    distances = pd.DataFrame(
        np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]), index=locs, columns=locs
    )
    esM.add(
        fn.Transmission(
            esM=esM,
            name="Line",
            commodity="electricity",
            losses=0,
            distances=distances,
            hasCapacityVariable=True,
            capacityMax=capacityMax,
            locationalEligibility=eligibility,
            investPerCapacity=0.1,
            interestRate=0.08,
            economicLifetime=50,
        )
    )

    demand = pd.DataFrame({"A": [0], "B": [3], "C": [3]})
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=demand,
        )
    )
    return esM


def test_checkTimeStepBalance_flags_bottleneck_on_intermediate_link(
    chain_bottleneck_esM,
):
    """CheckTimeStepBalance alone must catch the A-B bottleneck."""
    problems = _problems(chain_bottleneck_esM, "checkTimeStepBalance")

    assert len(problems) == 1
    assert "maximum transportable flow of 3" in problems[0]
    assert "total demand of 6" in problems[0]


def test_other_checks_miss_the_chain_bottleneck(chain_bottleneck_esM):
    """Per-location and per-island balance alone would have missed this.

    Every location has enough *direct* import capacity and the pooled
    island supply covers the pooled demand - the shortage only shows up
    once the shared A-B link is treated as a real network constraint.
    """
    esM = chain_bottleneck_esM
    assert _problems(esM, "checkCommodityReachability") == []
    assert _problems(esM, "checkJointInputDemandAggregated") == []
    assert _problems(esM, "checkJointInputDemandPerTimeStep") == []


def test_runInfeasibilityPrechecks_raises_via_timestep_balance_for_bottleneck(
    chain_bottleneck_esM,
):
    """End-to-end: the wrapper still raises, driven solely by checkTimeStepBalance."""
    with pytest.raises(ValueError) as excinfo:
        runInfeasibilityPrechecks(chain_bottleneck_esM)

    assert "checkTimeStepBalance" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Sinks with a capacity variable: operationRateFix is a relative profile,
# not an absolute demand. The demand is only enforced up to the guaranteed
# capacity (capacityFix or capacityMin), scaled by the hours per time step.
# ---------------------------------------------------------------------------


def _build_capacity_sink_esM(capacityFix=None, capacityMin=None):
    """Single-region model with a capacity-variable hydrogen sink and no supply.

    No component produces hydrogen. Whether the model is infeasible
    therefore depends only on whether the sink is forced to take a
    positive amount of hydrogen. hoursPerTimeStep is set to 2, so that the
    scaling of the relative profile with the hours per time step is
    covered by the tests as well.
    """
    esM = fn.EnergySystemModel(
        locations={"Region1"},
        commodities={"hydrogen"},
        numberOfTimeSteps=2,
        commodityUnitsDict={"hydrogen": "GW_H2"},
        hoursPerTimeStep=2,
        costUnit="1e9 Euro",
        lengthUnit="km",
        verboseLogLevel=0,
    )

    esM.add(
        fn.Sink(
            esM=esM,
            name="Flexible hydrogen demand",
            commodity="hydrogen",
            hasCapacityVariable=True,
            capacityFix=capacityFix,
            capacityMin=capacityMin,
            # relative profile in [0, 1], not an absolute demand
            operationRateFix=pd.DataFrame({"Region1": [0.5, 1.0]}),
            investPerCapacity=0,
            opexPerCapacity=0,
            interestRate=0,
            economicLifetime=1,
        )
    )
    return esM


def test_capacity_sink_without_lower_bound_is_no_false_positive():
    """A capacity-variable sink without a lower capacity bound enforces nothing.

    The optimizer can set the sink capacity to 0, so the model is feasible
    even though no hydrogen is supplied. Before the fix, the profile was
    read as an unconditional demand and all checks reported a shortage.
    """
    esM = _build_capacity_sink_esM()

    assert _problems(esM, "checkCommodityReachability") == []
    assert _problems(esM, "checkJointInputDemandAggregated") == []
    assert _problems(esM, "checkJointInputDemandPerTimeStep") == []
    assert _problems(esM, "checkTimeStepBalance") == []
    runInfeasibilityPrechecks(esM)


@pytest.mark.parametrize(
    "boundKwargs",
    [{"capacityFix": 2}, {"capacityMin": 2}],
    ids=["capacityFix", "capacityMin"],
)
def test_capacity_sink_with_lower_bound_is_scaled_and_detected(boundKwargs):
    """A guaranteed sink capacity enforces a demand that must be detected.

    The enforced demand is capacity * profile * hoursPerTimeStep,
    i.e. 2 * (0.5 + 1.0) * 2 = 6 over the time horizon, and
    2 * 0.5 * 2 = 2 and 2 * 1.0 * 2 = 4 in the single time steps.
    Before the fix, the profile itself was used, which resulted in a
    demand of 1.5 over the time horizon and 0.5 and 1 per time step.
    """
    esM = _build_capacity_sink_esM(**boundKwargs)

    reachabilityProblems = _problems(esM, "checkCommodityReachability")
    assert len(reachabilityProblems) == 1
    assert "Flexible hydrogen demand" in reachabilityProblems[0]

    aggregatedProblems = _problems(esM, "checkJointInputDemandAggregated")
    assert len(aggregatedProblems) == 1
    assert "joint demand of 6 for the commodity 'hydrogen'" in aggregatedProblems[0]

    # checkTimeStepBalance has to report the scaled demand per time step
    timeStepProblems = _problems(esM, "checkTimeStepBalance")
    assert len(timeStepProblems) == 2
    assert timeStepProblems[0].startswith("Time step 0: the maximum transportable")
    assert "total demand of 2." in timeStepProblems[0]
    assert timeStepProblems[1].startswith("Time step 1: the maximum transportable")
    assert "total demand of 4." in timeStepProblems[1]

    with pytest.raises(ValueError) as excinfo:
        runInfeasibilityPrechecks(esM)
    assert "checkJointInputDemandAggregated" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Transformation pathways: every investment period has to be checked, not
# only the first one.
# ---------------------------------------------------------------------------


def _build_pathway_esM(laterDemand):
    """Two investment periods, the demand only exceeds the supply in 2025.

    The source can deliver at most 2 per time step in both periods. The
    demand is 1 per time step in 2020 and laterDemand in 2025.
    """
    esM = fn.EnergySystemModel(
        locations={"Region1"},
        commodities={"electricity"},
        numberOfTimeSteps=2,
        commodityUnitsDict={"electricity": "GW_el"},
        hoursPerTimeStep=1,
        numberOfInvestmentPeriods=2,
        investmentPeriodInterval=5,
        startYear=2020,
        costUnit="1e9 Euro",
        lengthUnit="km",
        verboseLogLevel=0,
    )

    esM.add(
        fn.Source(
            esM=esM,
            name="Plant",
            commodity="electricity",
            hasCapacityVariable=True,
            capacityMax=2,
            investPerCapacity=0,
            opexPerCapacity=0,
            interestRate=0,
            economicLifetime=5,
        )
    )

    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix={
                2020: pd.DataFrame({"Region1": [1, 1]}),
                2025: pd.DataFrame({"Region1": [laterDemand, laterDemand]}),
            },
        )
    )
    return esM


def test_infeasibility_in_later_investment_period_is_detected():
    """A shortage which only occurs in 2025 must be reported for 2025 only."""
    esM = _build_pathway_esM(laterDemand=3)

    aggregatedProblems = _problems(esM, "checkJointInputDemandAggregated")
    assert len(aggregatedProblems) == 1
    assert aggregatedProblems[0].startswith("Investment period 2025:")
    assert "joint demand of 6" in aggregatedProblems[0]

    with pytest.raises(ValueError) as excinfo:
        runInfeasibilityPrechecks(esM)
    problems = [
        line[len("  - ") :]
        for line in str(excinfo.value).splitlines()
        if line.startswith("  - ")
    ]
    assert problems
    assert all("Investment period 2025" in p for p in problems)
    assert not any("Investment period 2020" in p for p in problems)
    assert any(p.startswith("checkTimeStepBalance") for p in problems)
    assert any(p.startswith("checkJointInputDemandPerTimeStep") for p in problems)


def test_feasible_pathway_is_no_false_positive():
    """Control case: the supply covers the demand in both periods."""
    esM = _build_pathway_esM(laterDemand=2)
    runInfeasibilityPrechecks(esM)


# ---------------------------------------------------------------------------
# checkBalanceLimits: a balance limit which cannot be met by the components
# carrying its balanceLimitID.
# ---------------------------------------------------------------------------


def _build_co2_limit_esM(industryCapacityMin):
    """Two emitting sinks share the balanceLimitID 'CO2 limit'.

    One full year with hourly resolution is used, so that the operation
    summed over the time horizon equals the yearly value.

    - Power plant: no capacity variable, fixed emissions of 80 per year
      -> contribution [-80, -80]
    - Industry: capacity variable with capacityMin=industryCapacityMin and
      capacityMax=0.01, profile summing up to 4000
      -> contribution [-0.01 * 4000, -industryCapacityMin * 4000]

    The limit allows at most 100 emissions, i.e. Total=-100 with
    lowerBound=1, since sinks contribute negatively.
    """
    numberOfTimeSteps = 8760
    esM = fn.EnergySystemModel(
        locations={"Region1"},
        commodities={"CO2"},
        numberOfTimeSteps=numberOfTimeSteps,
        commodityUnitsDict={"CO2": "Mio. t CO2/h"},
        hoursPerTimeStep=1,
        costUnit="1e9 Euro",
        lengthUnit="km",
        verboseLogLevel=0,
        balanceLimit=pd.DataFrame(
            {"Total": [-100.0], "lowerBound": [1]}, index=["CO2 limit"]
        ),
    )

    esM.add(
        fn.Sink(
            esM=esM,
            name="Power plant emissions",
            commodity="CO2",
            hasCapacityVariable=False,
            operationRateFix=pd.DataFrame(
                {"Region1": [80 / numberOfTimeSteps] * numberOfTimeSteps}
            ),
            balanceLimitID="CO2 limit",
        )
    )

    esM.add(
        fn.Sink(
            esM=esM,
            name="Industry emissions",
            commodity="CO2",
            hasCapacityVariable=True,
            capacityMin=industryCapacityMin,
            capacityMax=0.01,
            operationRateFix=pd.DataFrame(
                {"Region1": [4000 / numberOfTimeSteps] * numberOfTimeSteps}
            ),
            balanceLimitID="CO2 limit",
            investPerCapacity=0,
            opexPerCapacity=0,
            interestRate=0,
            economicLifetime=1,
        )
    )
    return esM


@pytest.mark.parametrize(
    "industryCapacityMin, isInfeasible",
    [(0.005, False), (0.006, True)],
    ids=["minimum-emissions-100", "minimum-emissions-104"],
)
def test_checkBalanceLimits_example_from_explanation(industryCapacityMin, isInfeasible):
    """Minimum emissions are 80 + capacityMin * 4000.

    With capacityMin=0.005 they are exactly 100, which is still allowed.
    With capacityMin=0.006 they are 104, which exceeds the limit of 100.
    """
    esM = _build_co2_limit_esM(industryCapacityMin)
    problems = _problems(esM, "checkBalanceLimits")

    if isInfeasible:
        assert len(problems) == 1
        assert "'CO2 limit'" in problems[0]
        assert "at least -100 in the total system" in problems[0]
        assert "can reach at most -104" in problems[0]
    else:
        assert problems == []


def _build_zero_limit_esM(
    balanceLimit, sinkHasCapacityVariable=False, numberOfTimeSteps=2
):
    """CO2 is supplied freely and emitted (1 per time step) by a sink carrying
    the limit ID.
    """
    esM = fn.EnergySystemModel(
        locations={"Region1"},
        commodities={"CO2"},
        numberOfTimeSteps=numberOfTimeSteps,
        commodityUnitsDict={"CO2": "Mio. t CO2/h"},
        hoursPerTimeStep=1,
        costUnit="1e9 Euro",
        lengthUnit="km",
        verboseLogLevel=0,
        balanceLimit=balanceLimit,
    )

    esM.add(
        fn.Source(
            esM=esM,
            name="CO2 source",
            commodity="CO2",
            hasCapacityVariable=False,
            operationRateMax=pd.DataFrame({"Region1": [5] * numberOfTimeSteps}),
        )
    )

    sinkKwargs = {}
    if sinkHasCapacityVariable:
        sinkKwargs = dict(
            investPerCapacity=0,
            opexPerCapacity=0,
            interestRate=0,
            economicLifetime=1,
        )
    esM.add(
        fn.Sink(
            esM=esM,
            name="CO2 to environment",
            commodity="CO2",
            hasCapacityVariable=sinkHasCapacityVariable,
            operationRateFix=pd.DataFrame({"Region1": [1.0] * numberOfTimeSteps}),
            balanceLimitID="CO2 limit",
            **sinkKwargs,
        )
    )
    return esM


def _net_zero_limit():
    return pd.DataFrame({"Total": [0.0], "lowerBound": [1]}, index=["CO2 limit"])


def test_runInfeasibilityPrechecks_raises_for_violated_balance_limit():
    """Fixed emissions can never meet a net-zero limit.

    The commodity balance itself is fine, so only checkBalanceLimits
    must report a problem.
    """
    esM = _build_zero_limit_esM(_net_zero_limit())

    with pytest.raises(ValueError) as excinfo:
        runInfeasibilityPrechecks(esM)

    message = str(excinfo.value)
    assert "checkBalanceLimits" in message
    assert "checkTimeStepBalance" not in message
    assert "checkJointInputDemand" not in message


def test_checkBalanceLimits_no_false_positive_for_flexible_sink():
    """A capacity-variable sink without capacityMin can be switched off."""
    esM = _build_zero_limit_esM(_net_zero_limit(), sinkHasCapacityVariable=True)

    assert _problems(esM, "checkBalanceLimits") == []
    runInfeasibilityPrechecks(esM)


@pytest.mark.parametrize(
    "limit, isInfeasible", [(-48.0, False), (-47.0, True)], ids=["-48", "-47"]
)
def test_checkBalanceLimits_uses_the_plain_sum_for_less_than_a_year(
    limit, isInfeasible
):
    """FINE compares the operation summed over the time horizon with the limit
    as it is, also for less than a year: with 48 hourly time steps, the sink
    emits 48 in total, so a limit of -48 is feasible and -47 is not.
    """
    balanceLimit = pd.DataFrame(
        {"Total": [limit], "lowerBound": [1]}, index=["CO2 limit"]
    )
    esM = _build_zero_limit_esM(balanceLimit, numberOfTimeSteps=48)

    problems = _problems(esM, "checkBalanceLimits")

    if isInfeasible:
        assert len(problems) == 1
        assert "can reach at most -48" in problems[0]
    else:
        assert problems == []


# ---------------------------------------------------------------------------
# Time series aggregation: the pre-checks evaluate the full time series and
# are therefore skipped for an aggregated model.
# ---------------------------------------------------------------------------


def test_prechecks_are_skipped_with_time_series_aggregation(
    minimal_test_esM, monkeypatch
):
    calls = []
    monkeypatch.setattr(
        fine.infeasibilityPrechecks, "runInfeasibilityPrechecks", calls.append
    )
    esM = minimal_test_esM
    esM.aggregateTemporally(
        n_clusters=1,
        period_duration=4 * esM.hoursPerTimeStep,
        cluster=ClusterConfig(method="hierarchical", representation="mean"),
        preserve_column_means=False,
    )

    esM.declareOptimizationProblem(timeSeriesAggregation=True)
    assert calls == []

    esM.declareOptimizationProblem(timeSeriesAggregation=False)
    assert calls == [esM]


# ---------------------------------------------------------------------------
# Pooled commodities: the balance is enforced over each pool as a whole, so
# the commodity can be moved freely between the locations of a pool.
# ---------------------------------------------------------------------------


def _build_pool_esM(purchaseMax, pool):
    """Hydrogen is only bought at A and demanded at B (2) and C (3) per time
    step. There is no transmission, hydrogen is pooled over the given locations.
    """
    esM = fn.EnergySystemModel(
        locations={"A", "B", "C"},
        commodities={"hydrogen"},
        numberOfTimeSteps=2,
        commodityUnitsDict={"hydrogen": "GW"},
        hoursPerTimeStep=1,
        costUnit="EUR",
        lengthUnit="km",
        verboseLogLevel=0,
        pooledCommodities={"hydrogen": {"pool": list(pool)}},
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="Purchase",
            commodity="hydrogen",
            hasCapacityVariable=False,
            operationRateMax=pd.DataFrame(
                {"A": [purchaseMax] * 2, "B": [0.0] * 2, "C": [0.0] * 2}
            ),
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="hydrogen",
            hasCapacityVariable=False,
            operationRateFix=pd.DataFrame(
                {"A": [0.0] * 2, "B": [2.0] * 2, "C": [3.0] * 2}
            ),
        )
    )
    return esM


def test_pool_covers_locations_without_own_supply():
    """B and C have no supply of their own, but the pool as a whole is balanced."""
    runInfeasibilityPrechecks(_build_pool_esM(purchaseMax=5, pool="ABC"))


def test_pool_with_insufficient_supply_is_detected():
    """The purchase of 4 per time step cannot cover the pooled demand of 5."""
    esM = _build_pool_esM(purchaseMax=4, pool="ABC")

    timeStepProblems = _problems(esM, "checkTimeStepBalance")
    assert len(timeStepProblems) == 2
    assert "maximum transportable flow of 4" in timeStepProblems[0]
    assert "total demand of 5." in timeStepProblems[0]

    aggregatedProblems = _problems(esM, "checkJointInputDemandAggregated")
    assert len(aggregatedProblems) == 1
    assert "joint demand of 10" in aggregatedProblems[0]
    assert "['A', 'B', 'C']" in aggregatedProblems[0]


def test_pooled_commodity_is_not_balanced_outside_of_its_pools():
    """FINE balances a pooled commodity only within its pools, so the demand at
    C, which belongs to no pool, does not have to be met. The optimization is
    feasible, therefore the pre-checks must not raise either.
    """
    runInfeasibilityPrechecks(_build_pool_esM(purchaseMax=5, pool="AB"))


def test_storage_discharge_efficiency_is_no_false_positive():
    """The discharge efficiency only reduces the state of charge, not the
    delivered discharge of 20 * 0.5 = 10, so the demand of 9.5 can be met.
    """
    esM = fn.EnergySystemModel(
        locations={"A"},
        commodities={"electricity"},
        numberOfTimeSteps=2,
        commodityUnitsDict={"electricity": "GW_el"},
        hoursPerTimeStep=1,
        costUnit="1e9 Euro",
        lengthUnit="km",
        verboseLogLevel=0,
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="PV",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateMax=pd.DataFrame({"A": [100.0, 0.0]}),
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=pd.DataFrame({"A": [0.0, 9.5]}),
        )
    )
    esM.add(
        fn.Storage(
            esM=esM,
            name="Battery",
            commodity="electricity",
            capacityFix=20,
            dischargeRate=0.5,
            dischargeEfficiency=0.9,
        )
    )
    runInfeasibilityPrechecks(esM)


# ---------------------------------------------------------------------------
# Feasible models which the pre-checks reported as infeasible before the fix.
# Each one was solved to optimality without the pre-checks.
# ---------------------------------------------------------------------------


def _small_esM(commodities, locations=("A",), numberOfTimeSteps=2, **kwargs):
    return fn.EnergySystemModel(
        locations=set(locations),
        commodities=set(commodities),
        numberOfTimeSteps=numberOfTimeSteps,
        commodityUnitsDict={c: "GW" for c in commodities},
        hoursPerTimeStep=1,
        costUnit="1e9 Euro",
        lengthUnit="km",
        verboseLogLevel=0,
        **kwargs,
    )


def _profile(values, locations=("A",)):
    return pd.DataFrame({loc: values for loc in locations})


def test_prechecks_are_skipped_with_relevance_threshold(minimal_test_esM, monkeypatch):
    """A relevanceThreshold sets small operation rates to 0, which the
    pre-checks cannot see.
    """
    calls = []
    monkeypatch.setattr(
        fine.infeasibilityPrechecks, "runInfeasibilityPrechecks", calls.append
    )
    minimal_test_esM.declareOptimizationProblem(relevanceThreshold=0.1)
    assert calls == []


@pytest.mark.parametrize(
    "stockYear, isInfeasible", [(-10, False), (-5, True)], ids=["retired", "alive"]
)
def test_stock_decommissioned_in_first_period_is_not_guaranteed(
    stockYear, isInfeasible
):
    """Stock which reaches its lifetime of 10 years at the start year is
    decommissioned in the first investment period, younger stock is not.
    """
    esM = _small_esM(["electricity"])
    esM.add(
        fn.Source(
            esM=esM,
            name="Plant",
            commodity="electricity",
            hasCapacityVariable=True,
            capacityMax=1,
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=True,
            operationRateFix=_profile([1.0, 1.0]),
            economicLifetime=10,
            technicalLifetime=10,
            stockCommissioning={stockYear: 5},
        )
    )
    assert bool(_problems(esM, "checkTimeStepBalance")) == isInfeasible


@pytest.mark.parametrize(
    "storageKwargs",
    [
        {"capacityFix": 10, "dischargeOpRateMax": _profile([0.0, 0.5, 0.0, 0.5])},
        {
            "hasCapacityVariable": False,
            "dischargeOpRateFix": _profile([0.0] * 4),
            "dischargeOpRateMax": _profile([0.0, 5.0, 0.0, 5.0]),
        },
    ],
    ids=["capacityVariable", "fixAndMaxWithoutCapacityVariable"],
)
def test_storage_discharge_time_series_replaces_discharge_rate(storageKwargs):
    """FINE bounds the discharge by 10 * 0.5 instead of 10 * dischargeRate, and
    without a capacity variable it uses dischargeOpRateMax and ignores
    dischargeOpRateFix.
    """
    esM = _small_esM(["electricity"], numberOfTimeSteps=4)
    esM.add(
        fn.Source(
            esM=esM,
            name="PV",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateMax=_profile([10.0, 0.0, 10.0, 0.0]),
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=_profile([0.0, 5.0, 0.0, 5.0]),
        )
    )
    esM.add(
        fn.Storage(
            esM=esM,
            name="Battery",
            commodity="electricity",
            dischargeRate=0.1,
            **storageKwargs,
        )
    )
    runInfeasibilityPrechecks(esM)


def test_transmission_operation_rate_above_one():
    """FINE bounds the transmission by 10 * 3, so the demand of 25 at B and the
    balance limit of at least 50 at B can be met.
    """
    esM = _small_esM(
        ["electricity"],
        locations=("A", "B"),
        balanceLimit=pd.DataFrame(
            {"A": [None], "B": [50.0], "lowerBound": [1]}, index=["import"]
        ),
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="Plant",
            commodity="electricity",
            hasCapacityVariable=False,
            locationalEligibility=pd.Series({"A": 1, "B": 0}),
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=pd.DataFrame({"A": [0.0, 0.0], "B": [25.0, 25.0]}),
        )
    )
    esM.add(
        fn.Transmission(
            esM=esM,
            name="Line",
            commodity="electricity",
            hasCapacityVariable=True,
            capacityMax=10.0,
            operationRateMax=pd.DataFrame({"A_B": [3.0, 3.0], "B_A": [3.0, 3.0]}),
            balanceLimitID="import",
        )
    )
    runInfeasibilityPrechecks(esM)


def test_conversion_factor_with_location_dependent_sign():
    """The conversion consumes X at A and produces it at B."""
    esM = _small_esM(["F", "X"], locations=("A", "B"))
    esM.add(fn.Source(esM=esM, name="F", commodity="F", hasCapacityVariable=False))
    esM.add(
        fn.Conversion(
            esM=esM,
            name="Converter",
            physicalUnit="GW",
            commodityConversionFactors={
                "F": -1,
                "X": pd.Series({"A": -1.0, "B": 1.0}),
            },
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="X",
            hasCapacityVariable=False,
            operationRateFix=pd.DataFrame({"A": [0.0, 0.0], "B": [1.0, 1.0]}),
        )
    )
    runInfeasibilityPrechecks(esM)


def test_emissions_of_flexible_conversion_are_an_output():
    """The CO2 which the gas plant emits feeds the methanation."""
    esM = _small_esM(["gas", "h2", "electricity", "co2", "ch4"])
    for commodity in ("gas", "h2"):
        esM.add(
            fn.Source(
                esM=esM, name=commodity, commodity=commodity, hasCapacityVariable=False
            )
        )
    esM.add(
        fn.Conversion(
            esM=esM,
            name="Plant",
            physicalUnit="GW",
            commodityConversionFactors={
                "fuel": {"gas": -1, "h2": -1},
                "electricity": 0.5,
            },
            emissionFactors={"co2": {"gas": 0.2}},
        )
    )
    esM.add(
        fn.Sink(
            esM=esM, name="Export", commodity="electricity", hasCapacityVariable=False
        )
    )
    esM.add(
        fn.Conversion(
            esM=esM,
            name="Methanation",
            physicalUnit="GW",
            commodityConversionFactors={"co2": -1, "h2": -4, "ch4": 1},
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="ch4",
            hasCapacityVariable=False,
            operationRateFix=_profile([0.1, 0.1]),
        )
    )
    runInfeasibilityPrechecks(esM)


@pytest.mark.parametrize("hasGrid", [True, False])
def test_part_load_conversion_uses_part_load_curve(hasGrid):
    """The heat pump delivers 3 per capacity according to its part-load curve,
    commodityConversionFactors only hold a placeholder. Without the grid, the
    electricity input is missing.
    """
    esM = _small_esM(["electricity", "heat"])
    if hasGrid:
        esM.add(
            fn.Source(
                esM=esM, name="Grid", commodity="electricity", hasCapacityVariable=False
            )
        )
    esM.add(
        fn.ConversionPartLoad(
            esM=esM,
            name="Heat pump",
            physicalUnit="GW",
            commodityConversionFactors={"electricity": -1, "heat": 1},
            commodityConversionFactorsPartLoad={
                "electricity": -1,
                "heat": lambda _: 3.0,
            },
            nSegments=2,
            capacityFix=1,
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="heat",
            hasCapacityVariable=False,
            operationRateFix=_profile([2.0, 2.0]),
        )
    )
    assert bool(_problems(esM, "checkCommodityReachability")) != hasGrid


def test_conversion_cycle_which_gains_energy_is_no_false_positive():
    """A heat pump (3 heat per electricity) and a turbine (0.5 electricity per
    heat) form a cycle which gains energy, so without capacity limits the model
    can supply any heat demand. The conversion output keeps increasing and does
    not converge within the iteration limit, so it has to count as unlimited.
    """
    esM = _small_esM(["electricity", "heat"])
    esM.add(
        fn.Source(
            esM=esM,
            name="Grid",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateMax=_profile([1.0, 1.0]),
        )
    )
    esM.add(
        fn.Conversion(
            esM=esM,
            name="Heat pump",
            physicalUnit="GW",
            commodityConversionFactors={"electricity": -1, "heat": 3},
        )
    )
    esM.add(
        fn.Conversion(
            esM=esM,
            name="Turbine",
            physicalUnit="GW",
            commodityConversionFactors={"heat": -1, "electricity": 0.5},
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="heat",
            hasCapacityVariable=False,
            operationRateFix=_profile([1e7, 1e7]),
        )
    )
    assert _problems(esM, "checkTimeStepBalance") == []


def test_flexible_conversion_adds_up_the_entries_of_a_commodity():
    """Electricity is a regular output (1) and a member of an output group
    (0.5), so the plant delivers up to 1.5 per capacity.
    """
    esM = _small_esM(["gas", "electricity", "heat"])
    esM.add(fn.Source(esM=esM, name="Gas", commodity="gas", hasCapacityVariable=False))
    esM.add(
        fn.Conversion(
            esM=esM,
            name="CHP",
            physicalUnit="GW",
            commodityConversionFactors={
                "gas": -1,
                "electricity": 1,
                "output": {"electricity": 0.5, "heat": 0.5},
            },
            capacityFix=1,
        )
    )
    esM.add(
        fn.Sink(esM=esM, name="Heat dump", commodity="heat", hasCapacityVariable=False)
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=_profile([1.4, 1.4]),
        )
    )
    runInfeasibilityPrechecks(esM)


def test_commissioning_dependent_vintages_are_alternatives():
    """The 2025 vintage runs on hydrogen only, so gas is not required in 2025."""
    esM = _small_esM(
        ["electricity", "gas", "h2"],
        startYear=2020,
        numberOfInvestmentPeriods=2,
        investmentPeriodInterval=5,
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="Gas",
            commodity="gas",
            hasCapacityVariable=False,
            operationRateMax={2020: _profile([5.0, 5.0]), 2025: _profile([0.0, 0.0])},
        )
    )
    esM.add(fn.Source(esM=esM, name="H2", commodity="h2", hasCapacityVariable=False))
    oldVintage = {"gas": -0.5, "h2": -0.5, "electricity": 1}
    newVintage = {"h2": -1.0, "electricity": 1}
    esM.add(
        fn.Conversion(
            esM=esM,
            name="Plant",
            physicalUnit="GW",
            commodityConversionFactors={
                (2020, 2020): oldVintage,
                (2020, 2025): oldVintage,
                (2025, 2025): newVintage,
            },
            economicLifetime=10,
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=_profile([1.0, 1.0]),
        )
    )
    runInfeasibilityPrechecks(esM)


def test_co_producer_input_is_not_counted_twice():
    """One operation of P at A covers the demand for both of its outputs, so
    the F supply of 1 suffices. P can also operate at B, where its output Y
    belongs to a separate group of locations.
    """
    esM = _small_esM(["F", "X", "Y"], locations=("A", "B"))
    onlyA = pd.Series({"A": 1, "B": 0})
    esM.add(
        fn.Source(
            esM=esM,
            name="F",
            commodity="F",
            hasCapacityVariable=False,
            locationalEligibility=onlyA,
            operationRateMax=pd.DataFrame({"A": [1.0, 1.0], "B": [0.0, 0.0]}),
        )
    )
    esM.add(
        fn.Conversion(
            esM=esM,
            name="P",
            physicalUnit="GW",
            commodityConversionFactors={"F": -1, "X": 1, "Y": 1},
        )
    )
    for commodity in ("F", "X"):
        esM.add(
            fn.Transmission(
                esM=esM,
                name=f"{commodity} line",
                commodity=commodity,
                hasCapacityVariable=False,
            )
        )
    for commodity in ("X", "Y"):
        esM.add(
            fn.Sink(
                esM=esM,
                name=f"{commodity} demand",
                commodity=commodity,
                hasCapacityVariable=False,
                locationalEligibility=onlyA,
                operationRateFix=pd.DataFrame({"A": [1.0, 1.0], "B": [0.0, 0.0]}),
            )
        )
    runInfeasibilityPrechecks(esM)


def test_co_producer_at_several_locations_passes_on_its_input():
    """The CHP at A and B produces local heat. After the gas sinks, 1 gas per
    time step is left, which yields 0.4 electricity instead of the 0.8
    demanded.
    """
    locations = ("A", "B")
    esM = _small_esM(["gas", "electricity", "heat"], locations=locations)
    esM.add(
        fn.Source(
            esM=esM,
            name="Gas",
            commodity="gas",
            hasCapacityVariable=False,
            operationRateMax=_profile([1.0, 1.0], locations),
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Gas demand",
            commodity="gas",
            hasCapacityVariable=False,
            operationRateFix=_profile([0.5, 0.5], locations),
        )
    )
    esM.add(
        fn.Conversion(
            esM=esM,
            name="CHP",
            physicalUnit="GW",
            commodityConversionFactors={"gas": -1, "electricity": 0.4, "heat": 0.5},
        )
    )
    esM.add(
        fn.Sink(esM=esM, name="Heat dump", commodity="heat", hasCapacityVariable=False)
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=_profile([0.4, 0.4], locations),
        )
    )
    for commodity in ("gas", "electricity"):
        esM.add(
            fn.Transmission(
                esM=esM,
                name=f"{commodity} line",
                commodity=commodity,
                hasCapacityVariable=False,
            )
        )
    assert _problems(esM, "checkJointInputDemandAggregated")


def test_conversion_loop_does_not_hide_a_shortage():
    """The electrolyser and the fuel cell form a loop which does not converge
    within the iteration limit, which must not hide that the electricity
    supply of 1 cannot cover the demand of 10.
    """
    esM = _small_esM(["electricity", "h2"])
    esM.add(
        fn.Source(
            esM=esM,
            name="PV",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateMax=_profile([1.0, 1.0]),
        )
    )
    for name, factors in (
        ("Electrolyser", {"electricity": -1, "h2": 0.9}),
        ("Fuel cell", {"h2": -1, "electricity": 0.9}),
    ):
        esM.add(
            fn.Conversion(
                esM=esM,
                name=name,
                physicalUnit="GW",
                commodityConversionFactors=factors,
            )
        )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=_profile([10.0, 10.0]),
        )
    )
    assert _problems(esM, "checkTimeStepBalance")


def test_closed_cycle_without_source_only_warns():
    """The CO2 which the oxyfuel plant captures feeds the methanation, so the
    cycle runs without a CO2 source and the model is feasible. The pre-checks
    cannot assess this and only warn.
    """
    esM = _small_esM(["h2", "co2", "ch4", "electricity"])
    esM.add(fn.Source(esM=esM, name="H2", commodity="h2", hasCapacityVariable=False))
    for name, factors in (
        ("Methanation", {"h2": -1.25, "co2": -0.2, "ch4": 1}),
        ("Oxyfuel plant", {"ch4": -1, "electricity": 0.5, "co2": 0.2}),
    ):
        esM.add(
            fn.Conversion(
                esM=esM,
                name=name,
                physicalUnit="GW",
                commodityConversionFactors=factors,
            )
        )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=_profile([1.0, 1.0]),
        )
    )
    with pytest.warns(UserWarning, match=r"conversion cycle\(s\) of \[ch4, co2\]"):
        runInfeasibilityPrechecks(esM)


def _chain_esM(numberOfConversions, supply, factor, demand):
    """Build a chain of conversions A0 -> A1 -> ... -> An fed by a source of
    A0, only the last one multiplies by factor.
    """
    commodities = [f"A{i}" for i in range(numberOfConversions + 1)]
    esM = _small_esM(commodities)
    esM.add(
        fn.Source(
            esM=esM,
            name="Source",
            commodity="A0",
            hasCapacityVariable=False,
            operationRateMax=_profile([supply, supply]),
        )
    )
    for i in range(numberOfConversions):
        esM.add(
            fn.Conversion(
                esM=esM,
                name=f"C{i}",
                physicalUnit="GW",
                commodityConversionFactors={
                    f"A{i}": -1,
                    f"A{i + 1}": factor if i == numberOfConversions - 1 else 1,
                },
            )
        )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity=commodities[-1],
            hasCapacityVariable=False,
            operationRateFix=_profile([demand, demand]),
        )
    )
    return esM


def test_small_intermediate_flow_is_no_convergence():
    """The intermediate flow of 9e-7 times 3 covers the demand of 2.5e-6."""
    runInfeasibilityPrechecks(_chain_esM(2, 9e-7, 3, 2.5e-6))


def test_conversion_chain_longer_than_iteration_limit():
    """The output of a chain of 51 conversions is not known after 50 iterations."""
    runInfeasibilityPrechecks(_chain_esM(51, 1.0, 1, 1.0))

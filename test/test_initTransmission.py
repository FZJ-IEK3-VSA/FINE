import pytest
import fine as fn
import pandas as pd
import numpy as np


def test_initializeTransmission():
    """Tests if Transmission components are initialized without error if
    just required parameters are given.
    """
    # Define general parameters for esM-instance
    locations = ["cluster_1", "cluster_2", "cluster_3", "cluster_4"]
    commodityUnitDict = {"commodity1": "commodity_unit"}
    commodities = {"commodity1"}

    # Initialize esM-instance
    esM = fn.EnergySystemModel(
        locations=set(locations),
        commodities=commodities,
        numberOfTimeSteps=4,
        commodityUnitsDict=commodityUnitDict,
        hoursPerTimeStep=1,
        costUnit="cost_unit",
        lengthUnit="length_unit",
    )

    # Initialize Transmission
    esM.add(
        fn.Transmission(
            esM=esM,
            name="Transmission_1",
            commodity="commodity1",
            hasCapacityVariable=True,
        )
    )


def test_initializeTransmission_withDataFrame():
    """Tests if Transmission components are initialized without error if
    additional parameters are given as DataFrame.
    """
    # Define general parameters for esM-instance
    locations = ["cluster_1", "cluster_2", "cluster_3", "cluster_4"]
    commodityUnitDict = {"commodity1": "commodity_unit"}
    commodities = {"commodity1"}

    # Initialize esM-instance
    esM = fn.EnergySystemModel(
        locations=set(locations),
        commodities=commodities,
        numberOfTimeSteps=4,
        commodityUnitsDict=commodityUnitDict,
        hoursPerTimeStep=1,
        costUnit="cost_unit",
        lengthUnit="length_unit",
    )

    # Set locationalEligibility, capacityMin, capacityMax, opexPerOperation and opexPerCapacity as DataFrame
    elig_data = np.array([[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])

    elig_df = pd.DataFrame(elig_data, index=locations, columns=locations)

    capMin_df = elig_df * 2
    capMax_df = elig_df * 3

    opexPerOp_df = elig_df * 0.02
    opexPerOp_df.loc["cluster_1", "cluster_2"] = 0.03

    opexPerCap_df = elig_df * 0.1

    # Initialize Transmission
    esM.add(
        fn.Transmission(
            esM=esM,
            name="Transmission_1",
            commodity="commodity1",
            hasCapacityVariable=True,
            locationalEligibility=elig_df,
            capacityMax=capMax_df,
            capacityMin=capMin_df,
            opexPerOperation=opexPerOp_df,
            opexPerCapacity=opexPerCap_df,
        )
    )


def test_initializeTransmission_withFloat():
    """Tests if Transmission components are initialized without error if
    additional parameters are given as float.
    """
    # Define general parameters for esM-instance
    locations = ["cluster_1", "cluster_2", "cluster_3", "cluster_4"]
    commodityUnitDict = {"commodity1": "commodity_unit"}
    commodities = {"commodity1"}

    # Initialize esM-instance
    esM = fn.EnergySystemModel(
        locations=set(locations),
        commodities=commodities,
        numberOfTimeSteps=4,
        commodityUnitsDict=commodityUnitDict,
        hoursPerTimeStep=1,
        costUnit="cost_unit",
        lengthUnit="length_unit",
    )

    # Set capacityMin, capacityMax, opexPerOperation and opexPerCapacity as float
    capMin = 2
    capMax = 3

    opexPerOp = 0.02
    opexPerCap = 0.1

    # Initialize Transmission
    esM.add(
        fn.Transmission(
            esM=esM,
            name="Transmission_1",
            commodity="commodity1",
            hasCapacityVariable=True,
            capacityMax=capMax,
            capacityMin=capMin,
            opexPerOperation=opexPerOp,
            opexPerCapacity=opexPerCap,
        )
    )


def test_initializeTransmission_withSeries():
    """Tests if Transmission components are initialized without error if
    additional parameters are given as data series.
    """
    # Define general parameters for esM-instance
    locations = ["cluster_1", "cluster_2", "cluster_3", "cluster_4"]
    commodityUnitDict = {"commodity1": "commodity_unit"}
    commodities = {"commodity1"}

    # Initialize esM-instance
    esM = fn.EnergySystemModel(
        locations=set(locations),
        commodities=commodities,
        numberOfTimeSteps=4,
        commodityUnitsDict=commodityUnitDict,
        hoursPerTimeStep=1,
        costUnit="cost_unit",
        lengthUnit="length_unit",
    )

    # Set capacityMin, capacityMax, opexPerOperation and opexPerCapacity as float
    idx = [
        "cluster_1_cluster_2",
        "cluster_1_cluster_3",
        "cluster_1_cluster_4",
        "cluster_2_cluster_1",
        "cluster_2_cluster_3",
        "cluster_2_cluster_4",
        "cluster_3_cluster_1",
        "cluster_3_cluster_2",
        "cluster_3_cluster_4",
        "cluster_4_cluster_1",
        "cluster_4_cluster_2",
        "cluster_4_cluster_3",
    ]
    capMax = pd.Series([2, 3, 3, 4, 5, 6, 2, 3, 3, 1, 6, 4], index=idx)
    opexPerOp = capMax * 0.02

    # Initialize Transmission
    esM.add(
        fn.Transmission(
            esM=esM,
            name="Transmission_1",
            commodity="commodity1",
            hasCapacityVariable=True,
            capacityMin=capMax,
            opexPerOperation=opexPerOp,
        )
    )


_LOCATIONS = ["R1", "R2", "R3"]


def _matrix(value, emptyR1R3=False):
    """Return a location x location matrix with ``value`` off the diagonal.

    With ``emptyR1R3`` the connection between R1 and R3 has no value (NaN).
    """
    values = np.full((len(_LOCATIONS), len(_LOCATIONS)), value, dtype=float)
    np.fill_diagonal(values, 0)
    frame = pd.DataFrame(values, index=_LOCATIONS, columns=_LOCATIONS)
    if emptyR1R3:
        frame.loc["R1", "R3"] = np.nan
        frame.loc["R3", "R1"] = np.nan
    return frame


def _add_line(**kwargs):
    esM = fn.EnergySystemModel(
        locations=set(_LOCATIONS),
        commodities={"electricity"},
        numberOfTimeSteps=2,
        commodityUnitsDict={"electricity": "GW"},
        hoursPerTimeStep=4380,
        costUnit="1e9 Euro",
        lengthUnit="km",
        verboseLogLevel=2,
    )
    esM.add(
        fn.Transmission(
            esM=esM,
            name="Line",
            commodity="electricity",
            hasCapacityVariable=True,
            **kwargs,
        )
    )
    return esM


@pytest.mark.parametrize(
    "parameter, value",
    [
        ("distances", 100.0),
        ("losses", 0.0001),
        ("capacityMin", 0.1),
        ("commissioningMax", 10.0),
        ("investPerCapacity", 1.0),
        ("opexPerOperation", 0.01),
        ("interestRate", 0.08),
        ("economicLifetime", 40.0),
    ],
)
def test_transmission_rejects_empty_value_on_eligible_connection(parameter, value):
    """An empty matrix value on an eligible connection is an error (#925).

    It used to become 0 (e.g. a free line of length 0) or reach the solver as NaN.
    """
    with pytest.raises(ValueError, match=f"The {parameter} matrix .*R1_R3"):
        _add_line(
            locationalEligibility=_matrix(1),
            **{parameter: _matrix(value, emptyR1R3=True)},
        )


def test_transmission_accepts_empty_value_on_connection_that_is_not_eligible():
    """The entries of regions that are not connected may stay empty."""
    eligibility = _matrix(1)
    eligibility.loc["R1", "R3"] = 0
    eligibility.loc["R3", "R1"] = 0

    esM = _add_line(
        locationalEligibility=eligibility,
        distances=_matrix(100.0, emptyR1R3=True),
    )

    assert "R1_R3" not in esM.getComponent("Line").locationalEligibility.index


def test_transmission_rejects_empty_value_in_matrix_per_year():
    """A cost parameter given per year is checked for each year."""
    with pytest.raises(ValueError, match="The investPerCapacity matrix for 0 .*R1_R3"):
        _add_line(
            locationalEligibility=_matrix(1),
            investPerCapacity={0: _matrix(1.0, emptyR1R3=True)},
        )

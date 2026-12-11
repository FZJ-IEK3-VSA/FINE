import contextlib
import logging
import math
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from fine.enums import Dimension, VarType


class InputValidationError(ValueError):
    """Error that reports all invalid input fields of a component at once."""

    def __init__(self, component, errors):
        """Initialize the error and build its message with one line per problem.

        :param component: Label of the component, e.g. "Source 'Wind'".
        :type component: string

        :param errors: The collected problems as (field, exception) tuples.
        :type errors: list
        """
        self.component = component
        self.errors = errors
        count = f"{len(errors)} problem" + ("s" if len(errors) > 1 else "")
        lines = [f"{component} - {count}"]
        lines += [f"  {field}: {error}" for field, error in errors]
        super().__init__("\n".join(lines))


class InputErrorCollector:
    """Collect independent input errors of a component and raise them together."""

    def __init__(self, componentType, componentName):
        """Initialize an empty collector.

        :param componentType: Type of the component, e.g. "Source".
        :type componentType: string

        :param componentName: Name of the component, e.g. "Wind".
        :type componentName: string
        """
        self.component = f"{componentType} '{componentName}'"
        self.errors = []

    @contextlib.contextmanager
    def field(self, name):
        """Record a ValueError or TypeError raised in this block for the given field.

        :param name: Name of the input field that is checked in the block.
        :type name: string
        """
        try:
            yield
        except (ValueError, TypeError) as error:
            self.errors.append((name, error))

    def raiseIfAny(self):
        """Raise an InputValidationError if any error was collected."""
        if self.errors:
            error = InputValidationError(self.component, self.errors)
            raise error from self.errors[0][1]


def checkAndSetBalanceLimitID(balanceLimitID):
    """Missing."""
    if balanceLimitID is None or isinstance(balanceLimitID, str):
        return balanceLimitID
    raise ValueError("The input argument needs to be a string or None.")


# componentLimit bounds whose right-hand side is a fraction of the eligible
# total, and therefore itself a decision variable, rather than a fixed number
SHARE_BOUNDS = ("shareMax", "shareMin")


def checkAndSetComponentLimitID(componentLimitID):
    """Check the componentLimitID of a component and normalise it to a list.

    Unlike balanceLimitID, a component may belong to several componentLimits at
    once, so a list of IDs is allowed. A single string is accepted as a
    convenience and wrapped in a list.

    :param componentLimitID: componentLimitID(s) the component contributes to
    :type componentLimitID: None, string or list of strings

    :returns: None, or the IDs as a list of strings
    :rtype: None or list of strings
    """
    if componentLimitID is None:
        return None
    if isinstance(componentLimitID, str):
        return [componentLimitID]
    if isinstance(componentLimitID, (list, tuple, set)):
        # a component counts once per limit, however often it names the ID
        componentLimitID = list(dict.fromkeys(componentLimitID))
        if all(isinstance(ID, str) for ID in componentLimitID):
            return componentLimitID
    raise ValueError(
        "The componentLimitID input argument needs to be a string, a list of "
        "strings or None."
    )


def checkCapacityOrCommissioningTransmission(df):
    """MISSING."""
    if isinstance(df, (pd.DataFrame, pd.Series, dict, float, int)):
        return df
    if df is None:
        return df
    raise ValueError(
        "The input argument needs to be a dataframe, series, dict, float or int."
    )


def isInRange(value, lowerBound, upperBound):
    """Check if the input value is in the given range."""
    if not (isinstance(value, float) or isinstance(value, int)):
        raise TypeError("The input argument has to be a number")
    if value <= upperBound and value >= lowerBound:
        return value
    raise ValueError(
        f"The input argument has to be in the range [{lowerBound},{upperBound}]"
    )


def isString(string):
    """Check if the input argument is a string."""
    if not isinstance(string, str):
        raise TypeError("The input argument has to be a string")


def isStrictlyPositiveInt(value):
    """Check if the input argument is a strictly positive integer."""
    if not isinstance(value, int):
        raise TypeError("The input argument has to be an integer")
    if not value > 0:
        raise ValueError("The input argument has to be strictly positive")


def isStrictlyPositiveNumber(value):
    """Check if the input argument is a strictly positive number."""
    if not (isinstance(value, float) or isinstance(value, int)):
        raise TypeError("The input argument has to be an number")
    if not value > 0:
        raise ValueError("The input argument has to be strictly positive")


def isPositiveNumber(value):
    """Check if the input argument is a positive number."""
    if not (isinstance(value, float) or isinstance(value, int)):
        raise TypeError("The input argument has to be an number")
    if not value >= 0:
        raise ValueError("The input argument has to be positive")


def isSetOfStrings(setOfStrings):
    """Check if the input argument is a set of strings."""
    if not isinstance(setOfStrings, set):
        raise TypeError("The input argument has to be a set")
    if not any([isinstance(currentString, str) for currentString in setOfStrings]):
        raise TypeError("The list entries in the input argument must be strings")


def checkEnergySystemModelInput(
    locations,
    commodities,
    commodityUnitsDict,
    numberOfTimeSteps,
    hoursPerTimeStep,
    numberOfInvestmentPeriods,
    investmentPeriodInterval,
    startyear,
    stochasticModel,
    costUnit,
    lengthUnit,
):
    """Check input arguments of an EnergySystemModel instance for value/type correctness."""
    # Locations and commodities have to be sets
    isSetOfStrings(locations), isSetOfStrings(commodities)

    # The commodityUnitDict has to be a dictionary which keys equal the specified commodities and which values are
    # strings
    if not isinstance(commodityUnitsDict, dict):
        raise TypeError("The commodityUnitsDict input argument has to be a dictionary.")
    if commodities != set(commodityUnitsDict.keys()):
        raise ValueError(
            "The keys of the commodityUnitDict must equal the specified commodities."
        )
    isSetOfStrings(set(commodityUnitsDict.values()))

    isStrictlyPositiveInt(numberOfTimeSteps), isStrictlyPositiveNumber(hoursPerTimeStep)

    # check transformation path variables and mode
    if not isinstance(startyear, int):
        raise TypeError("Startyear must be an integer")

    isStrictlyPositiveInt(numberOfInvestmentPeriods)
    isStrictlyPositiveNumber(investmentPeriodInterval)

    if numberOfInvestmentPeriods == 1 and investmentPeriodInterval > 1:
        warnings.warn(
            "Energy system model has only one investment period. However the investment period "
            + f"interval is set to {investmentPeriodInterval}. This may results in a higher objective value. "
        )

    if stochasticModel and numberOfInvestmentPeriods == 1:
        raise ValueError(
            "A stochastic optimization needs more than one numberOfInvestmentPeriod"
        )

    # The costUnit and lengthUnit input parameter have to be strings
    isString(costUnit), isString(lengthUnit)


def checkTimeSeriesIndex(esM, data):
    """Necessary if the data rows represent the time-dependent data:
    Check if the row-indices of the data match the time indices of the energy system model.
    """
    if list(data.index) != esM.totalTimeSteps:
        raise ValueError(
            "Time indices do not match the one of the specified energy system model."
        )


def checkRegionalColumnTitles(esM, data, locationalEligibility):
    """Necessary if the data columns represent the location-dependent data:
    Check if the columns indices match the location indices of the energy system model.
    """
    # If its a single node esM set up via netCDF file, time series data is
    # pd.series with multiindex columns. First column index is the variables's
    # name. This needs to be dropped before checking Column Titles.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel()

    if set(data.columns) != esM.locations:
        # if the data locations do not match the esm locations:
        # force user to pass locationalEligibility if it is None.
        # if locationalEligibility is already passed, simply add 0s to data in missing locations
        # in a later stage this data is crosschecked with locationalEligibility to see if they match
        if locationalEligibility is None:
            raise ValueError(
                "Location indices do not match the one of the specified energy system model.\n"
                + "Data columns: "
                + str(set(data.columns))
                + "\n"
                + "Energy system model regions: "
                + str(esM.locations)
                + "If this was intentional, please provide locationalEligibility to cross-check."
            )
        data = addEmptyRegions(esM, data)

    # Sort data according to _locationsOrdered, if not already sorted
    if not np.array_equal(data.columns, esM._locationsOrdered):
        data = data.sort_index(axis=1)

    return data


def sortTimeSeriesColumns(data):
    """Return time-series input with DataFrame columns sorted.

    Time-series parameters can be provided either as a single DataFrame or as a
    dictionary containing one DataFrame per investment period. Sorting copies
    the DataFrames, so storing normalized component input does not mutate the
    object supplied by the user.
    """
    if isinstance(data, pd.DataFrame):
        return data.sort_index(axis=1)
    if isinstance(data, dict):
        return {
            investmentPeriod: value.sort_index(axis=1)
            if isinstance(value, pd.DataFrame)
            else value
            for investmentPeriod, value in data.items()
        }
    return data


def checkRegionalIndex(esM, data, locationalEligibility):
    """Necessary if the data rows represent the location-dependent data:
    Check if the row-indices match the location indices of the energy system model.
    """
    if set(data.index) != esM.locations:
        # if the data locations do not match the esm locations:
        # force user to pass locationalEligibility if it is None.
        # if locationalEligibility is already passed, simply add 0s to data in missing locations
        # in a later stage this data is crosschecked with locationalEligibility to see if they match
        if locationalEligibility is None:
            raise ValueError(
                "Location indices do not match the one of the specified energy system model.\n"
                + "Data indices: "
                + str(set(data.index))
                + "\n"
                + "Energy system model regions: "
                + str(esM.locations)
                + "If this was intentional, please provide locationalEligibility to cross-check."
            )
        data = addEmptyRegions(esM, data)

    # Sort data according to _locationsOrdered, if not already sorted
    if not np.array_equal(data.index, esM._locationsOrdered):
        data = data.sort_index()

    return data


def checkConnectionIndex(data, locationalEligibility):
    """Necessary for transmission components:
    Check if the indices of the connection data match the eligible connections.
    """
    if not set(data.index).issubset(locationalEligibility.index):
        raise ValueError(
            "Indices do not match the eligible connections of the component.\n"
            + "Data indices: "
            + str(set(data.index))
            + "\n"
            + "Eligible connections: "
            + str(set(locationalEligibility.index))
        )
    # Sort data according to _locationsOrdered, if not already sorted
    if not np.array_equal(data.index, locationalEligibility.index):
        data = data.reindex(locationalEligibility.index).fillna(0)

    return data


def checkCommodities(esM, commodities):
    """Check if the commodity is considered in the energy system model."""
    if not commodities.issubset(esM.commodities):
        raise ValueError(
            "Commodity does not match the ones of the specified energy system model.\n"
            + "Commodity: "
            + str(set(commodities))
            + "\n"
            + "Energy system model commodities: "
            + str(esM.commodities)
        )


def checkCommodityUnits(esM, commodityUnit):
    """Check if the commodity unit matches the in the energy system model defined commodity units."""
    if commodityUnit not in esM.commodityUnitsDict.values():
        raise ValueError(
            "Commodity unit does not match the ones of the specified energy system model.\n"
            + "Commodity unit: "
            + str(commodityUnit)
            + "\n"
            + "Energy system model commodityUnits: "
            + str(esM.commodityUnitsDict.values())
        )


def checkCallableConversionFactor(conversionFactor):
    """Check if the callable conversion factor includes only conversion factors greater than 0 in the relevant part load range."""
    nPointsForTesting = 1001
    xTest = np.linspace(0, 1, nPointsForTesting)
    yTest = [conversionFactor(xTest_i) for xTest_i in xTest]

    if any(yTest_i <= 0 for yTest_i in yTest):
        raise ValueError(
            "The callable part load conversion factor is smaller or equal to 0 at least once within [0,1]."
        )


def checkDataFrameConversionFactor(conversionFactor):
    """Check if the callable conversion factor covers part loads from 0 to 1 and
    if it includes only conversion factors greater than 0 in the relevant part load range.
    """
    if conversionFactor.shape[1] > 2:
        raise ValueError("The pandas dataframe has more than two columns.")

    xTest = np.array(conversionFactor.iloc[:, 0])
    yTest = np.array(conversionFactor.iloc[:, 1])

    if np.isnan(xTest).any() or np.isnan(yTest).any():
        raise ValueError(
            "At least one value in the raw conversion factor data is non-numeric."
        )

    if any(yTest_i <= 0 for yTest_i in yTest):
        raise ValueError(
            "The callable part load conversion factor is smaller or equal to 0 at least once within [0,1]."
        )


def checkAndSetDistances(distances, locationalEligibility, esM):
    """Check if the given values for the distances are valid (i.e. positive). If the distances parameter is None,
    the distances for the eligible connections are set to 1.
    """
    if distances is None:
        output(
            "The distances of a component are set to a normalized value of 1.",
            esM.verboseLogLevel,
            0,
        )
        distances = pd.Series(
            [1 for loc in locationalEligibility.index],
            index=locationalEligibility.index,
        )
    else:
        if not isinstance(distances, pd.Series):
            raise TypeError("Input data has to be a pandas DataFrame or Series")
        if (distances < 0).any():
            raise ValueError("Distance values smaller than 0 were detected.")
        distances = checkConnectionIndex(distances, locationalEligibility)
    return distances


def checkAndSetTransmissionLosses(losses, distances, locationalEligibility):
    """Check if the type of the losses are valid (i.e. a number, pandas DataFrame or a pandas Series),
    and if the given values for the losses of the transmission component are valid (i.e. between 0 and 1).
    """
    if not (
        isinstance(losses, int)
        or isinstance(losses, float)
        or isinstance(losses, pd.DataFrame)
        or isinstance(losses, pd.Series)
    ):
        raise TypeError(
            "The input data has to be a number, a pandas DataFrame or a pandas Series."
        )

    if isinstance(losses, int) or isinstance(losses, float):
        if losses < 0 or losses > 1:
            raise ValueError("Losses have to be values between 0 <= losses <= 1.")
        return pd.Series(
            [float(losses) for loc in locationalEligibility.index],
            index=locationalEligibility.index,
        )
    losses = checkConnectionIndex(losses, locationalEligibility)

    losses = losses.astype(float)
    if losses.isnull().any():
        raise ValueError("The losses parameter contains values which are not a number.")
    if (losses < 0).any() or (losses > 1).any():
        raise ValueError("Losses have to be values between 0 <= losses <= 1.")
    if (1 - losses * distances < 0).any():
        raise ValueError(
            "The losses per distance multiplied with the distances result in negative values."
        )

    return losses


def getCapitalChargeFactor(interestRate, economicLifetime, investmentPeriods):
    """Compute and return capital charge factor (inverse of annuity factor)."""
    CCF = {}
    for ip in investmentPeriods:
        CCF[ip] = 1 / interestRate - 1 / (
            pow(1 + interestRate, economicLifetime) * interestRate
        )
        CCF[ip] = CCF[ip].fillna(economicLifetime)
    return CCF


def castToSeries(data, esM):
    """MISSING."""
    if data is None:
        return None
    if isinstance(data, pd.Series):
        return data
    isPositiveNumber(data)
    return pd.Series(data, index=list(esM.locations))


def getQPbound(investmentPeriods, QPcostScale, capacityMax, capacityMin):
    """Compute and return lower and upper capacity bounds."""
    QPbound = {}
    for ip in investmentPeriods:
        index = QPcostScale[ip].index
        QPbound[ip] = pd.Series([np.inf] * len(index), index)
        if ip >= 0:  # QP only relevant for future years
            if capacityMin[ip] is not None and capacityMax[ip] is not None:
                minS = pd.Series(capacityMin[ip].isna(), index)
                maxS = pd.Series(capacityMax[ip].isna(), index)
                for x in index:
                    if not minS.loc[x] and not maxS.loc[x]:
                        QPbound[ip].loc[x] = capacityMax[ip].loc[x]
    return QPbound


def checkLocationSpecficDesignInputParams(comp, esM):
    """MISSING."""
    if len(esM.locations) == 1:
        comp.locationalEligibility = castToSeries(comp.locationalEligibility, esM)
        comp.isBuiltFix = castToSeries(comp.isBuiltFix, esM)

    capacityMin = comp.processedCapacityMin
    capacityFix = comp.processedCapacityFix
    capacityMax = comp.processedCapacityMax
    QPcostScale = comp.processedQPcostScale
    locationalEligibility = comp.locationalEligibility
    isBuiltFix = comp.isBuiltFix
    hasCapacityVariable = comp.hasCapacityVariable
    hasIsBuiltBinaryVariable = comp.hasIsBuiltBinaryVariable
    sharedPotentialID = comp.sharedPotentialID
    hasCapacityVariable = comp.hasCapacityVariable

    def checkAndSet(data, comp, esM):
        if data is not None:
            if comp.dimension == Dimension.ONE:
                if not isinstance(data, pd.Series):
                    raise TypeError("Input data has to be a pandas Series")
                data = checkRegionalIndex(esM, data, comp.locationalEligibility)
            elif comp.dimension == Dimension.TWO:
                if not isinstance(data, pd.Series):
                    raise TypeError("Input data has to be a pandas DataFrame")
                data = checkConnectionIndex(data, comp.locationalEligibility)
            else:
                raise ValueError(
                    "The dimension parameter has to be either '1dim' or '2dim' "
                )
            return data
        return None

    locationalEligibility = checkAndSet(locationalEligibility, comp, esM)
    isBuiltFix = checkAndSet(isBuiltFix, comp, esM)

    for ip in comp.processedStockYears + esM.investmentPeriods:
        checkAndSet(QPcostScale[ip], comp, esM)

    if isBuiltFix is not None and not hasIsBuiltBinaryVariable:
        raise ValueError(
            "Fixed design decisions are given but hasIsBuiltBinaryVariable was set to False."
        )

    if sharedPotentialID is not None:
        isString(sharedPotentialID)

        if capacityMax is None:
            raise ValueError(
                "A capacityMax parameter is required if a sharedPotentialID is considered."
            )

    for ip in esM.investmentPeriods:
        capacityMin[ip] = checkAndSet(capacityMin[ip], comp, esM)
        capacityMax[ip] = checkAndSet(capacityMax[ip], comp, esM)
        capacityFix[ip] = checkAndSet(capacityFix[ip], comp, esM)

        if (
            capacityMin[ip] is not None
            or capacityMax[ip] is not None
            or capacityFix[ip] is not None
        ) and not hasCapacityVariable:
            raise ValueError(
                "Capacity bounds are given but hasCapacityVariable was set to False."
            )

        if locationalEligibility is not None:
            # Check if given capacities indicate the same eligibility
            if capacityFix[ip] is not None:
                data = capacityFix[ip].copy()
                if not set(data.index.values).issubset(
                    set(locationalEligibility.index.values)
                ):
                    raise ValueError(
                        "CapacityFix values are provided for non-eligible locations."
                    )
            # Check if given capacities indicate the same eligibility
            if capacityFix[ip] is not None:
                data = capacityFix[ip].copy()
                if not set(data.index.values).issubset(
                    set(locationalEligibility.index.values)
                ):
                    raise ValueError(
                        "CapacityFix values are provided for non-eligible locations."
                    )
            if capacityMax[ip] is not None:
                data = capacityMax[ip].copy()
                data[data > 0] = 1
                if (data != locationalEligibility).any():
                    raise ValueError(
                        "The locationalEligibility and capacityMax parameters indicate different eligibilities."
                    )
            if capacityMin[ip] is not None:
                data = capacityMin[ip].copy()
                data[data > 0] = 1
                if (data > locationalEligibility).any():
                    raise ValueError(
                        "The locationalEligibility and capacityMin parameters indicate different eligibilities."
                    )

        if isBuiltFix is not None:
            # Check if values are either one or zero
            if ((isBuiltFix != 0) & (isBuiltFix != 1)).any():
                raise ValueError("The isBuiltFix entries have to be either 0 or 1.")
            # Check if given capacities indicate the same design decisions
            if capacityFix[ip] is not None:
                data = capacityFix[ip].copy()
                data[data > 0] = 1
                if (data > isBuiltFix).any():
                    raise ValueError(
                        "The isBuiltFix and capacityFix parameters indicate different design decisions."
                    )
            if capacityMax[ip] is not None:
                data = capacityMax[ip].copy()
                data[data > 0] = 1
                if (data > isBuiltFix).any():
                    if esM.verboseLogLevel < 2:
                        warnings.warn(
                            "The isBuiltFix and capacityMax parameters indicate different design options."
                        )
            if capacityMin[ip] is not None:
                data = capacityMin[ip].copy()
                data[data > 0] = 1
                if (data > isBuiltFix).any():
                    raise ValueError(
                        "The isBuiltFix and capacityMin parameters indicate different design decisions."
                    )

        if capacityMax[ip] is None or capacityMin[ip] is None:
            if (QPcostScale[ip] > 0).any():
                raise ValueError(
                    "QPcostScale is given but lower or upper capacity bounds are not specified."
                )

    for ip in esM.investmentPeriods:
        if capacityFix[ip] is None or capacityMax[ip] is None:
            continue

        for loc in capacityFix[ip].index:
            fixedShareSum = capacityFix[ip].loc[loc] / capacityMax[ip].loc[loc]

            for otherCompName in esM.sharedPotentialDict.get(
                (sharedPotentialID, loc, ip), []
            ):
                if otherCompName == comp.name:
                    continue

                otherComp = esM.getComponent(otherCompName)
                otherCapacityFix = otherComp.processedCapacityFix[ip]
                otherCapacityMax = otherComp.processedCapacityMax[ip]

                if otherCapacityFix is None or otherCapacityMax is None:
                    continue

                if loc not in otherCapacityFix.index:
                    continue

                fixedShareSum += otherCapacityFix.loc[loc] / otherCapacityMax.loc[loc]

            if fixedShareSum > 1:
                raise ValueError(
                    "The sum of fixed capacities of components with "
                    f"sharedPotentialID '{sharedPotentialID}' exceeds the "
                    f"available shared potential in location '{loc}'."
                )

    if locationalEligibility is not None:
        # Check if values are either one or zero
        if ((locationalEligibility != 0) & (locationalEligibility != 1)).any():
            raise ValueError(
                "The locationalEligibility entries have to be either 0 or 1."
            )
        if isBuiltFix is not None:
            if (isBuiltFix != locationalEligibility).any():
                raise ValueError(
                    "The locationalEligibility and isBuiltFix parameters indicate different"
                    + "eligibilities."
                )
    for ip in esM.investmentPeriods:
        if capacityMax is None or capacityMin is None:
            if (QPcostScale[ip] > 0).any():
                raise ValueError(
                    "QPcostScale is given but lower or upper capacity bounds are not specified."
                )

    # check the costscale
    for ip in esM.investmentPeriods + comp.processedStockYears:
        comp.processedQPcostScale[ip] = castToSeries(comp.processedQPcostScale[ip], esM)
        if (QPcostScale[ip] < 0).any() or (QPcostScale[ip] > 1).any():
            raise ValueError('QPcostScale must ba a number between "0" and "1".')


def processBoundParams(esM, param):
    """MISSING."""
    processedParam = {}
    for ip in esM.investmentPeriods:
        if param is None:
            processedParam[ip] = None
        if isinstance(param, dict):
            if param[esM.investmentPeriodNames[ip]] is None:
                processedParam[ip] = None
            else:
                processedParam[ip] = castToSeries(
                    param[esM.investmentPeriodNames[ip]], esM
                )
        elif isinstance(param, pd.DataFrame) or isinstance(param, pd.Series):
            processedParam[ip] = castToSeries(param, esM)
        elif isinstance(param, int) or isinstance(param, float):
            processedParam[ip] = castToSeries(param, esM)
    return processedParam


def checkAndSetBounds(esM, name, paramName, MinVal, MaxVal, FixVal):
    """MISSING."""
    checkInvestmentPeriodParameters(name, MinVal, esM.investmentPeriodNames)
    checkInvestmentPeriodParameters(name, MaxVal, esM.investmentPeriodNames)
    checkInvestmentPeriodParameters(name, FixVal, esM.investmentPeriodNames)

    # set up parameter as dict with investment periods as keys and
    # dataframe with locations as values
    processedMinVal = processBoundParams(esM, MinVal)
    processedMaxVal = processBoundParams(esM, MaxVal)
    processedFixVal = processBoundParams(esM, FixVal)

    for ip in esM.investmentPeriods:
        if processedMinVal[ip] is not None and (processedMinVal[ip] < 0).any():
            raise ValueError(
                f"{paramName}Min values for {name} smaller than 0 were detected."
            )

        if processedFixVal[ip] is not None and (processedFixVal[ip] < 0).any():
            raise ValueError(
                f"{paramName}Fix values for {name} smaller than 0 were detected."
            )

        if processedMaxVal[ip] is not None and (processedMaxVal[ip] < 0).any():
            raise ValueError(
                f"{paramName}Max values for {name} smaller than 0 were detected."
            )

        if processedMinVal[ip] is not None and processedMaxVal[ip] is not None:
            # Test that capacityMin and capacityMax has the same index for comparing.
            # If capacityMin is missing for some locations, it´s set to 0.
            if set(processedMinVal[ip].index).issubset(processedMaxVal[ip].index):
                processedMinVal[ip] = (
                    processedMinVal[ip].reindex(processedMaxVal[ip].index).fillna(0)
                )
            if (processedMinVal[ip] > processedMaxVal[ip]).any():
                raise ValueError(
                    f"{paramName}Min values > {paramName}Max values detected."
                )

        if processedFixVal[ip] is not None and processedMaxVal[ip] is not None:
            if (processedFixVal[ip] > processedMaxVal[ip]).any():
                raise ValueError(
                    f"{paramName}Fix values > {paramName}Max values detected."
                )

        if processedFixVal[ip] is not None and processedMinVal[ip] is not None:
            if (processedFixVal[ip] < processedMinVal[ip]).any():
                raise ValueError(
                    f"{paramName}Fix values < {paramName}Min values detected."
                )

    return processedMinVal, processedMaxVal, processedFixVal


def checkInvestmentPeriodParameters(name, param, years):
    """MISSING."""
    if isinstance(param, dict):
        if len(param.keys()) != len(years):
            raise ValueError(
                f"A parameter for '{name}' is initialized as dict for the years {sorted(list(param.keys()))}, but the expected years are {sorted(years)}"
            )
        if sorted(param.keys()) != sorted(years):
            raise ValueError(
                f"'{name}' has different ip-names ('{param.keys()}')"
                + f" than the investment periods of the esM ('{years}')",
            )


def checkAndSetInvestmentPeriodParameters(name, param, esM):
    """MISSING."""
    checkInvestmentPeriodParameters(name, param, esM.investmentPeriodNames)
    processedParam = {}
    for ip in esM.investmentPeriods:
        if param is None:
            processedParam[ip] = None
        if isinstance(param, dict):
            processedParam[ip] = param[esM.investmentPeriodNames[ip]]
        else:
            processedParam[ip] = param
    return processedParam


def checkCapacityDevelopmentWithStock(
    investmentPeriods,
    capacityMax,
    capacityFix,
    stockCommissioning,
    technicalLifetime,
    floorTechnicalLifetime,
    stochasticModel=False,
):
    """MISSING."""

    def roundTechnicalLifetime(lifetime):
        if floorTechnicalLifetime:
            return math.floor(lifetime)
        return math.ceil(lifetime)

    if stockCommissioning is not None:
        # if there is a stock, consider it for the capacity development
        # create a dataframe with columns for location, index for the years and
        # stock capacities as values
        locations = stockCommissioning[-1].index
        years = [x for x in stockCommissioning.keys()] + investmentPeriods
        stockCapacity = pd.DataFrame(0.0, index=years, columns=locations).sort_index()
        stockCommissioningDf = pd.DataFrame(
            0.0, index=years, columns=locations
        ).sort_index()
        for ip, commissionedStock in stockCommissioning.items():
            for loc in commissionedStock.index:
                _techLifetime = roundTechnicalLifetime(technicalLifetime[loc])
                yearRange = list(range(ip, ip + _techLifetime))
                yearRange = [x for x in yearRange if x <= max(investmentPeriods)]

                # for floating numbers a normal sum can lead to floating point issues,
                # e.g. 4.19+2.19=6.380000000000001
                # therefore a rounding is applied, as otherwise the following
                # errors can be wrongly raised
                if commissionedStock[loc] - round(commissionedStock[loc], 10) != 0:
                    warnings.warn(
                        f"A stock commissioning of {commissionedStock[loc]} was "
                        + f"passed for location {loc} in year {ip}. "
                        + "It will be rounded to 10 digits to "
                        + "check if the installed stock capacity does "
                        + "not exceed capacityMax and capacityFix"
                    )

                roundedCapacity = round(commissionedStock[loc], 10)
                stockCapacity.loc[yearRange, loc] += roundedCapacity
                stockCapacity.loc[yearRange, loc] = round(
                    stockCapacity.loc[yearRange, loc], 10
                )
                stockCommissioningDf.loc[ip, loc] = roundedCapacity

        # check that the capacity max is not lower as the resulting
        # stock capacity. In stochastic models the stock of the first
        # investment period applies to all scenarios
        for loc in stockCapacity.columns:
            for year in investmentPeriods:
                stockYear = 0 if stochasticModel else year
                if capacityMax[year] is not None:
                    if stockCapacity.loc[stockYear, loc] > capacityMax[year][loc]:
                        raise ValueError(
                            "Mismatch between stock capacity (by its "
                            + "commissioning and the technical lifetime) and "
                            + "capacityMax"
                        )
                if capacityFix[year] is not None:
                    if stockCapacity.loc[stockYear, loc] > capacityFix[year][loc]:
                        raise ValueError(
                            "Mismatch between stock capacity (by its "
                            + "commissioning and the technical lifetime) and "
                            + "capacityFix"
                        )

    # stochastic models have no capacity development, as the investment periods
    # are scenarios
    if stochasticModel or capacityFix is None:
        return

    if all(x is None for x in capacityFix.values()):
        return

    # get future capacity by capacityFix
    futureCapacityDevelopment = pd.DataFrame(index=investmentPeriods, dtype=float)
    for ip in investmentPeriods:
        if capacityFix[ip] is not None:
            for loc in capacityFix[ip].index:
                futureCapacityDevelopment.loc[ip, loc] = capacityFix[ip][loc]
        else:
            futureCapacityDevelopment.loc[ip] = None

    # issue warning for possible infeasibilities when a NaN is followed by a number
    for loc in futureCapacityDevelopment.columns:
        for ip in investmentPeriods[1:]:
            if pd.isna(futureCapacityDevelopment.loc[ip - 1, loc]) and not pd.isna(
                futureCapacityDevelopment.loc[ip, loc]
            ):
                warnings.warn(
                    f"A capacityFix value given for {loc} is preceded by a missing value."
                    + " This may cause infeasibilities if your optimization is myopic."
                )
    # check that a non-negative capacity commissioning per ip exists which meets
    # all given capacityFix values, while ips without capacityFix allow any
    # commissioning. This is solved as a linear feasibility problem, as an earlier
    # commissioning can be required to be decommissioned in time
    nIp = len(investmentPeriods)

    def isFeasible(locations):
        rows, cols, rhs = [], [], []
        for j, loc in enumerate(locations):
            roundedTechnicalLifetime = roundTechnicalLifetime(technicalLifetime[loc])
            for t in investmentPeriods:
                if pd.isna(futureCapacityDevelopment.loc[t, loc]):
                    continue
                # capacity commissioned in (t - lifetime, t] is still active in t
                activeIps = [
                    i
                    for i, ip in enumerate(investmentPeriods)
                    if t - roundedTechnicalLifetime < ip <= t
                ]
                rows += [len(rhs)] * len(activeIps)
                cols += [j * nIp + i for i in activeIps]
                activeStock = 0
                if stockCommissioning is not None and loc in stockCommissioningDf:
                    activeStock = stockCommissioningDf.loc[
                        [
                            y
                            for y in stockCommissioningDf.index
                            if t - roundedTechnicalLifetime < y < 0
                        ],
                        loc,
                    ].sum()
                rhs.append(futureCapacityDevelopment.loc[t, loc] - activeStock)
        if not rhs:
            return True
        A = csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(len(rhs), nIp * len(locations))
        )
        result = linprog(
            np.zeros(A.shape[1]), A_eq=A, b_eq=rhs, bounds=(0, None), method="highs"
        )
        # status 2: the problem is infeasible
        return result.status != 2

    # a technical lifetime of 1 ip or below will not cause issues
    # as all capacity will be decommissioned after 1 ip
    locations = [
        loc
        for loc in futureCapacityDevelopment.columns
        if roundTechnicalLifetime(technicalLifetime[loc]) > 1
    ]

    # solve one problem for all locations and only identify the issue locations
    # individually if it is infeasible
    if locations and not isFeasible(locations):
        issueLocations = [loc for loc in locations if not isFeasible([loc])]
        raise ValueError(
            f"Decreasing capacity fix set for regions {issueLocations} do"
            + " not match with the decommissioning with its "
            + "technical lifetime."
        )


def checkAndSetAnnuityPerpetuity(annuityPerpetuity, numberOfInvestmentPeriods):
    """MISSING."""
    if not isinstance(annuityPerpetuity, bool):
        raise ValueError("annuityPerpetuity must be a bool.")
    if annuityPerpetuity and numberOfInvestmentPeriods == 1:
        raise ValueError(
            "Annuity Perpetuity can only be set for a transformation "
            + "pathway more than one investment period."
        )
    return annuityPerpetuity


def checkAndSetInterestRate(esM, name, interestRate, dimension, elig):
    """Set up interest rate per location."""
    # set up interest rate per location (constant for all investment periods)
    processedInterestRate = checkAndSetCostParameter(
        esM, name, interestRate, dimension, elig
    )
    # if annuity perpetuity is used, the interest rate cannot be 0
    if esM.annuityPerpetuity and (processedInterestRate == 0).any():
        raise ValueError(
            "An interest rate of 0 cannot be set if also using annuityPerpetuity"
        )
    return processedInterestRate


def checkRampRates(
    esM,
    name,
    rampUpMax,
    rampDownMax,
):
    """Check if ramprates are positive floats or ints."""
    if rampUpMax is not None:
        # Check if values are postive floats or ints
        if not isinstance(rampUpMax, (float, int)) and rampUpMax <= 0:
            raise TypeError(
                "rampUpMax for " + name + " needs to be a positive float or int."
            )

    if rampDownMax is not None:
        # Check if values are postive floats or ints
        if not isinstance(rampDownMax, (float, int)) and rampDownMax <= 0:
            raise TypeError(
                "rampUpMax for " + name + " needs to be a positive float or int."
            )


def checkConversionDynamicSpecficDesignInputParams(compFancy, esM):
    """MISSING."""
    downTimeMin = compFancy.downTimeMin
    upTimeMin = compFancy.upTimeMin
    numberOfTimeSteps = esM.numberOfTimeSteps
    name = compFancy.name
    bigM = compFancy.bigM
    useTemporalCyclicConstraints = compFancy.useTemporalCyclicConstraints
    minimumDowntimeRequired = compFancy.minimumDowntimeRequired

    if not isinstance(minimumDowntimeRequired, bool):
        raise TypeError("minimumDowntimeRequired must be a boolean.")
    if minimumDowntimeRequired and downTimeMin is None:
        raise ValueError(
            "downTimeMin needs to be specified when minimumDowntimeRequired is True."
        )
    if minimumDowntimeRequired and not useTemporalCyclicConstraints:
        raise ValueError(
            "minimumDowntimeRequired currently requires "
            "useTemporalCyclicConstraints=True."
        )

    if downTimeMin is not None:
        # Check if values are integers and in the intervall ]0,numberOfTimeSteps].
        if not isinstance(downTimeMin, int):
            raise TypeError(
                "downTimeMin for "
                + name
                + " needs to be an integer in the intervall ]0,numberOfTimeSteps]."
            )
        if downTimeMin <= 0:
            raise ValueError(
                "downTimeMin for "
                + name
                + " needs to be an integer in the intervall ]0,numberOfTimeSteps]."
            )
        if downTimeMin > numberOfTimeSteps:
            raise ValueError(
                "downTimeMin for "
                + name
                + " needs to be an integer in the intervall ]0,numberOfTimeSteps]."
            )

    if upTimeMin is not None:
        # Check if values are integers and in the intervall ]0,numberOfTimeSteps].
        if not isinstance(upTimeMin, int):
            raise TypeError(
                "upTimeMin for "
                + name
                + " needs to be an integer in the intervall ]0,numberOfTimeSteps]."
            )
        if upTimeMin <= 0:
            raise ValueError(
                "upTimeMin for "
                + name
                + " needs to be an integer in the intervall ]0,numberOfTimeSteps]."
            )
        if upTimeMin > numberOfTimeSteps:
            raise ValueError(
                "upTimeMin for "
                + name
                + " needs to be an integer in the intervall ]0,numberOfTimeSteps]."
            )

    if any(x is not None for x in [downTimeMin, upTimeMin, compFancy.maintenanceTime]):
        if bigM is None:
            raise ValueError(
                "bigM for "
                + name
                + " needs to be specified when considering dynamic constraints."
            )

    # check cyclic constraints
    if not isinstance(useTemporalCyclicConstraints, bool):
        raise ValueError("useTemporalCyclicConstraints must be a boolean.")


def checkAndSetMaintenanceParameters(comp, esM):
    """Validate maintenance inputs and process them by IP and location."""
    maintenanceTime = comp.maintenanceTime
    maintenanceOccurrences = comp.maintenanceOccurrences

    if (maintenanceTime is None) != (maintenanceOccurrences is None):
        raise ValueError(
            "maintenanceTime and maintenanceOccurrences must be specified together."
        )
    if maintenanceTime is None:
        return None, None

    supportedTypes = (int, float, np.integer, np.floating, pd.Series, dict)
    if isinstance(maintenanceTime, bool) or not isinstance(
        maintenanceTime, supportedTypes
    ):
        raise TypeError(
            "maintenanceTime must be a number, Pandas Series, or dictionary."
        )
    if isinstance(maintenanceOccurrences, bool) or not isinstance(
        maintenanceOccurrences, supportedTypes
    ):
        raise TypeError(
            "maintenanceOccurrences must be an integer, Pandas Series, or dictionary."
        )

    checkInvestmentPeriodParameters(
        comp.name, maintenanceTime, esM.investmentPeriodNames
    )
    checkInvestmentPeriodParameters(
        comp.name, maintenanceOccurrences, esM.investmentPeriodNames
    )
    processedTime = processBoundParams(esM, maintenanceTime)
    processedOccurrences = processBoundParams(esM, maintenanceOccurrences)
    eligibleLocations = comp.processedLocationalEligibility[
        comp.processedLocationalEligibility == 1
    ].index

    for ip in esM.investmentPeriods:
        if processedTime[ip] is None or processedOccurrences[ip] is None:
            raise ValueError(
                "maintenanceTime and maintenanceOccurrences must contain values "
                "for every investment period."
            )
        missingTime = set(eligibleLocations) - set(processedTime[ip].index)
        missingOccurrences = set(eligibleLocations) - set(
            processedOccurrences[ip].index
        )
        if missingTime or missingOccurrences:
            raise ValueError(
                "maintenanceTime and maintenanceOccurrences must be specified "
                "for every eligible location."
            )

        for loc in eligibleLocations:
            duration = processedTime[ip][loc]
            occurrences = processedOccurrences[ip][loc]
            if isinstance(duration, bool) or not isinstance(
                duration, (int, float, np.integer, np.floating)
            ):
                raise TypeError("maintenanceTime values must be numbers.")
            if duration <= 0:
                raise ValueError("maintenanceTime values must be positive.")
            durationInTimeSteps = duration / esM.hoursPerTimeStep
            if not math.isclose(durationInTimeSteps, round(durationInTimeSteps)):
                raise ValueError(
                    "maintenanceTime values must be multiples of hoursPerTimeStep."
                )
            if isinstance(occurrences, bool) or not isinstance(
                occurrences, (int, np.integer)
            ):
                raise TypeError(
                    "maintenanceOccurrences values must be non-negative integers."
                )
            if occurrences < 0:
                raise ValueError(
                    "maintenanceOccurrences values must be non-negative integers."
                )

            durationSteps = round(durationInTimeSteps)
            maximumOccurrences = (esM.numberOfTimeSteps + 1) // (durationSteps + 1)
            if occurrences > maximumOccurrences:
                raise ValueError(
                    "maintenanceOccurrences cannot fit into the time horizon with "
                    "the requested maintenanceTime and a separating time step."
                )

    return processedTime, processedOccurrences


def setLocationalEligibility(
    esM,
    locationalEligibility,
    capacityMax,
    capacityFix,
    isBuiltFix,
    hasCapacityVariable,
    operationTimeSeries,
    dimension=Dimension.ONE,
):
    """MISSING."""
    # ruff: noqa: PLR0911 # needed to avoid ruff saying "too many return statements"
    if locationalEligibility is not None:
        if isinstance(locationalEligibility, pd.Series):
            esm_locations = set(esM.locations)
            le_index = set(locationalEligibility.index)
            if dimension == Dimension.ONE:
                if esm_locations != le_index:
                    raise ValueError(
                        "if locationalEligibility (1dim) is specified, it needs to match the esM locations"
                    )
            elif dimension == Dimension.TWO:
                le_index_2dim = set(
                    f"{a}_{b}"
                    for a in sorted(esm_locations)
                    for b in sorted(esm_locations)
                    if a != b
                )
                if (
                    le_index > le_index_2dim
                ):  # location eligibility can only be defined between existing esm locations
                    raise ValueError(
                        "if locationalEligibility is specified, it can only be defined between existing esm locations"
                    )
            else:
                raise ValueError("dimensions needs to be either '1dim' or '2dim'")
            if not locationalEligibility.isin([0, 1, True, False]).all():
                raise ValueError(
                    "all values in locationalEligibility must be either True or False or 1 or 0"
                )
        else:
            raise ValueError(
                "locationalEligibility needs to be a Series after it has been preprocessed"
            )
        return locationalEligibility

    # If the location eligibility is None set it based on other information available
    def defineLocDependencyCapacityBounds(name, capacityBound):
        if capacityBound is None:
            return False
        anyLocDependent = any(
            x is not None and not isinstance(x, (int, float))
            for x in capacityBound.values()
        )
        if anyLocDependent:
            return True
        return False

    isCapacityMaxLocDepending = defineLocDependencyCapacityBounds(
        "capacityMax", capacityMax
    )
    isCapacityFixLocDepending = defineLocDependencyCapacityBounds(
        "capacityFix", capacityFix
    )

    if isinstance(operationTimeSeries, dict) and len(operationTimeSeries) == 0:
        operationTimeSeries = None

    if (
        not hasCapacityVariable
        and operationTimeSeries is not None
        and any(ots is not None for ots in operationTimeSeries.values())
    ):
        if dimension == Dimension.ONE:
            data = 0
            # sum values over ips
            for ip in esM.investmentPeriods:
                if operationTimeSeries[ip] is not None:
                    data += operationTimeSeries[ip].copy().sum()
            data[data > 0] = 1
            return data
        # Problems here ? Adapt this?
        if dimension == Dimension.TWO:
            # New for perfect foresight
            data = 0
            # sum values over ips
            for ip in esM.investmentPeriods:
                data += operationTimeSeries[ip].copy().sum()

            data.loc[:] = 1
            return data
        raise ValueError("The dimension parameter has to be either '1dim' or '2dim' ")
    if (
        (not isCapacityMaxLocDepending)
        and (not isCapacityFixLocDepending)
        and (isBuiltFix is None or isinstance(isBuiltFix, int))
    ):
        # If no information is given, or all information is given as float or integer, all values are set to 1
        if dimension == Dimension.ONE:
            return pd.Series([1 for loc in esM.locations], index=esM.locations)
        keys = {
            loc1 + "_" + loc2
            for loc1 in esM.locations
            for loc2 in esM.locations
            if loc1 != loc2
        }
        data = pd.Series([1 for key in keys], index=keys)
        return data.sort_index()
    if isBuiltFix is not None and isinstance(isBuiltFix, pd.Series):
        # If the isBuiltFix is not empty, the eligibility is set based on the fixed capacity
        data = isBuiltFix.copy()
        data[data > 0] = 1
        return data.sort_index()
    # If the fixCapacity is not empty, the eligibility is set based on the fixed capacity
    # either use capacityFix or capacityMax
    if isinstance(capacityFix, dict):
        if all(x is None for x in capacityFix.values()):
            data = capacityMax
        else:
            data = capacityFix
    elif capacityFix is None:
        data = capacityMax
    else:
        raise NotImplementedError()

    # First setup series with only 0
    if dimension == Dimension.ONE:
        regions = esM.locations
    else:
        firstYear = sorted(data.keys())[0]
        regions = data[firstYear].index
    _data = pd.Series(index=sorted(regions), data=0)

    # set location eligibility to 1 if capacity bound exists
    for ip in esM.investmentPeriods:
        if data[ip] is not None:
            loc_idx = data[ip][data[ip] > 0].index
            _data[loc_idx] = 1

    return _data


def checkAndSetInvestmentPeriodTimeSeries(
    esM, name, data, locationalEligibility, dimension=Dimension.ONE
):
    """MISSING."""
    checkInvestmentPeriodParameters(name, data, esM.investmentPeriodNames)
    parameter = {}
    for _ip in esM.investmentPeriodNames:
        # map name of investment period (e.g. 2020) to index (e.g. 0)
        ip = esM.investmentPeriodNames.index(_ip)
        if (
            isinstance(data, pd.DataFrame)
            or data is None
            or isinstance(data, pd.Series)
        ):
            parameter[ip] = checkAndSetTimeSeries(
                esM, name, data, locationalEligibility, dimension
            )
        elif isinstance(data, dict):
            parameter[ip] = checkAndSetTimeSeries(
                esM, name, data[_ip], locationalEligibility, dimension
            )
        elif isinstance(data, int) or isinstance(data, float):
            _data = pd.DataFrame(
                {loc: [data] * esM.numberOfTimeSteps for loc in esM.locations}
            )
            parameter[ip] = checkAndSetTimeSeries(esM, name, _data, None, dimension)
        else:
            raise TypeError(f"Parameter of {name} does not match required type.")
    return parameter


def checkAndSetTimeSeries(
    esM, name, operationTimeSeries, locationalEligibility, dimension=Dimension.ONE
):
    """MISSING."""
    if operationTimeSeries is not None:
        if not isinstance(operationTimeSeries, pd.DataFrame):
            if len(esM.locations) == 1:
                if isinstance(operationTimeSeries, pd.Series):
                    operationTimeSeries = pd.DataFrame(
                        operationTimeSeries.values,
                        index=operationTimeSeries.index,
                        columns=list(esM.locations),
                    )
                else:
                    raise TypeError(
                        "Type error in "
                        + name
                        + " detected.\n"
                        + "operationTimeSeries parameters have to be a pandas DataFrame."
                    )
            else:
                raise TypeError(
                    "Type error in "
                    + name
                    + " detected.\n"
                    + "operationTimeSeries parameters have to be a pandas DataFrame."
                )
        checkTimeSeriesIndex(esM, operationTimeSeries)

        if dimension == Dimension.ONE:
            operationTimeSeries = checkRegionalColumnTitles(
                esM, operationTimeSeries, locationalEligibility
            )

            if locationalEligibility is not None:
                # Check if given capacities indicate the same eligibility
                data = operationTimeSeries.copy().sum()
                data[data > 0] = 1

                if (data > locationalEligibility).any().any():
                    raise ValueError(
                        "The locationalEligibility and "
                        + name
                        + " parameters indicate different"
                        + " eligibilities."
                    )

        elif dimension == Dimension.TWO:
            keys = {
                loc1 + "_" + loc2 for loc1 in esM.locations for loc2 in esM.locations
            }
            columns = set(operationTimeSeries.columns)
            if not columns <= keys:
                raise ValueError(
                    "False column index detected in"
                    + name
                    + " time series. "
                    + "The indicies have to be in the format 'loc1_loc2' "
                    + "with loc1 and loc2 being locations in the energy system model."
                )

            for loc1 in esM.locations:
                for loc2 in esM.locations:
                    if (
                        loc1 + "_" + loc2 in columns
                        and loc2 + "_" + loc1 not in columns
                    ):
                        raise ValueError(
                            "Missing data in "
                            + name
                            + " time series DataFrame of a location connecting \n"
                            + "component. If the flow is specified from loc1 to loc2, \n"
                            + "then it must also be specified from loc2 to loc1.\n"
                        )

            if locationalEligibility is not None:
                # Check if given capacities indicate the same eligibility
                keys = set(locationalEligibility.index)
                if not columns == keys:
                    raise ValueError(
                        "The locationalEligibility and "
                        + name
                        + " parameters indicate different"
                        + " eligibilities."
                    )

        _operationTimeSeries = operationTimeSeries.astype(float)
        if _operationTimeSeries.isnull().any().any():
            raise ValueError(
                "Value error in "
                + name
                + " detected.\n"
                + "An operationTimeSeries parameter contains values which are not numbers."
            )
        if (_operationTimeSeries < 0).any().any():
            raise ValueError(
                "Value error in "
                + name
                + " detected.\n"
                + "All entries in operationTimeSeries parameter series have to be positive."
            )

        _operationTimeSeries = _operationTimeSeries.copy()
        _operationTimeSeries["Period"], _operationTimeSeries["TimeStep"] = (
            0,
            _operationTimeSeries.index,
        )
        return _operationTimeSeries.set_index(["Period", "TimeStep"])
    return None


def checkOperationRateForCapacityVariable(
    name, hasCapacityVariable, *operationRateDicts
):
    """Warn when hasCapacityVariable=True but operationRate values exceed 1.0."""
    if not hasCapacityVariable:
        return
    for opDict in operationRateDicts:
        if opDict is None:
            continue
        for ts in opDict.values():
            if ts is not None and (ts > 1.0).any().any():
                warnings.warn(
                    f"'{name}': hasCapacityVariable is True, so operationRate values are"
                    " expected to be relative capacity factors in [0, 1]. Values > 1.0 were"
                    " detected. If this is unintentional, check that absolute values are not"
                    " being passed as capacity factors."
                )
                return


def checkDesignVariableModelingParameters(
    esM,
    capacityVariableDomain,
    hasCapacityVariable,
    capacityPerPlantUnit,
    hasIsBuiltBinaryVariable,
    bigM,
):
    """MISSING."""
    if capacityVariableDomain not in ("continuous", "discrete"):
        raise ValueError(
            "The capacity variable domain has to be either 'continuous' or 'discrete'."
        )

    if not isinstance(hasIsBuiltBinaryVariable, bool):
        raise TypeError("The hasCapacityVariable variable domain has to be a boolean.")

    for ip in esM.investmentPeriods:
        isStrictlyPositiveNumber(capacityPerPlantUnit[ip])

    if not hasCapacityVariable and hasIsBuiltBinaryVariable:
        raise ValueError(
            "To consider additional fixed cost contributions when installing\n"
            + "capacities, capacity variables are required."
        )

    if bigM is None and hasIsBuiltBinaryVariable:
        raise ValueError(
            "A bigM value needs to be specified when considering fixed cost contributions."
        )

    if bigM is not None and hasIsBuiltBinaryVariable:
        isPositiveNumber(bigM)
    elif bigM is not None and not hasIsBuiltBinaryVariable:
        if esM.verboseLogLevel < 2:
            warnings.warn(
                "The declared bigM variable is not used in the problem formulation for hasIsBuiltBinaryVariable, since hasIsBuiltBinaryVariable is set to false. \n"
                "Check if bigM is needed for other binary variables (like partLoadMin). Else it is ignored."
            )


def checkEconomicAndTechnicalLifetime(economicLifetime, technicalLifetime):
    """Ensure that economic lifetime is smaller than technical lifetime."""
    if (economicLifetime.sort_index() > technicalLifetime.sort_index()).any():
        raise ValueError("Economic Lifetime must be smaller than technical Lifetime.")


def checkFlooringParameter(floorTechnicalLifetime, technicalLifetime, interval):
    """MISSING."""
    if not isinstance(floorTechnicalLifetime, bool):
        raise ValueError("floorTechnicalLifetime must be a bool")
    if floorTechnicalLifetime and any(
        (technicalLifetime.loc[technicalLifetime != 0] / interval) < 1
    ):
        raise ValueError(
            "Flooring of a lifetime smaller than the interval not possible"
        )
    return floorTechnicalLifetime


def checkAndSetCostParameter(esM, name, data, dimension, locationalEligibility):
    """MISSING."""
    if isinstance(data, pd.Series) and data.isnull().any():
        raise ValueError(
            f"Initialization error in {name} detected.\n"
            "Economic parameters contain NaN values which are not allowed."
        )
    if isinstance(data, (int, float)) and pd.isnull(data):
        raise ValueError(
            f"Initialization error in {name} detected.\n"
            "Economic parameters contain NaN values which are not allowed."
        )
    if dimension == Dimension.ONE:
        if not (
            isinstance(data, (int, np.integer))
            or isinstance(data, float)
            or isinstance(data, pd.Series)
        ):
            raise TypeError(
                "Type error in "
                + name
                + " detected.\n"
                + "Economic parameters have to be a number or a pandas Series."
            )
    elif dimension == Dimension.TWO:
        if not (
            isinstance(data, (int, np.integer))
            or isinstance(data, float)
            or isinstance(data, pd.Series)
        ):
            raise TypeError(
                "Type error in "
                + name
                + " detected.\n"
                + "Economic parameters have to be a number or a pandas Series."
            )
    else:
        raise ValueError("The dimension parameter has to be either '1dim' or '2dim' ")

    if dimension == Dimension.ONE:
        if isinstance(data, (int, np.integer)) or isinstance(data, float):
            if data < 0:
                raise ValueError(
                    "Value error in "
                    + name
                    + " detected.\n Economic parameters have to be positive."
                )
            return pd.Series(
                [float(data) for loc in esM.locations], index=esM.locations
            )
        data = checkRegionalIndex(esM, data, locationalEligibility)
    else:
        if isinstance(data, (int, np.integer)) or isinstance(data, float):
            if data < 0:
                raise ValueError(
                    "Value error in "
                    + name
                    + " detected.\n Economic parameters have to be positive."
                )
            return pd.Series(
                [float(data) for loc in locationalEligibility.index],
                index=locationalEligibility.index,
            )
        data = checkConnectionIndex(data, locationalEligibility)

    _data = data.astype(float)
    if _data.isnull().any():
        raise ValueError(
            "Value error in "
            + name
            + " detected.\n"
            + "An economic parameter contains values which are not numbers."
        )
    if (_data < 0).any():
        raise ValueError(
            "Value error in "
            + name
            + " detected.\n"
            + "All entries in economic parameter series have to be positive."
        )
    return _data


def checkAndSetPartLoadMin(
    esM,
    name,
    partLoadMin,
    fullOperationMax,
    fullOperationFix,
    bigM,
    hasCapacityVariable,
    fullOperationMin=None,
):
    """MISSING."""

    # checking function
    def checkPartLoadMin(partLoadMin, bigM, hasCapacityVariable):
        # Check if values are floats and the intervall ]0,1].
        if not isinstance(partLoadMin, float):
            raise TypeError(
                "partLoadMin for "
                + name
                + " needs to be a float in the intervall ]0,1]."
            )
        if partLoadMin <= 0:
            raise ValueError(
                "partLoadMin for "
                + name
                + " needs to be a float in the intervall ]0,1]."
            )
        if partLoadMin > 1:
            raise ValueError(
                "partLoadMin for "
                + name
                + " needs to be a float in the intervall ]0,1]."
            )
        if bigM is None:
            raise ValueError(
                "bigM needs to be defined for component "
                + name
                + " if partLoadMin is not None."
            )
        if not hasCapacityVariable:
            raise ValueError(
                "hasCapacityVariable needs to be True for component "
                + name
                + " if partLoadMin is not None."
            )

    # set part load min per investment period (also checks the years of a dict)
    partLoadMin_ip = checkAndSetInvestmentPeriodParameters(name, partLoadMin, esM)

    # check the raw partloadmin
    if partLoadMin is not None:
        if isinstance(partLoadMin, dict):
            for ip in esM.investmentPeriodNames:
                if partLoadMin[ip] is not None:
                    checkPartLoadMin(partLoadMin[ip], bigM, hasCapacityVariable)
        elif isinstance(partLoadMin, int) or isinstance(partLoadMin, float):
            checkPartLoadMin(partLoadMin, bigM, hasCapacityVariable)

        else:
            raise TypeError(
                "Wrong datatype for partLoadMin. "
                + "Either a dict, int or float is accepted."
            )

    if not any(value for value in partLoadMin_ip.values()):
        partLoadMin_ip = None
    if partLoadMin_ip is not None:
        for _ip in esM.investmentPeriodNames:
            # map name of investment period (e.g. 2020) to index (e.g. 0)
            ip = esM.investmentPeriodNames.index(_ip)
            if fullOperationMax[ip] is not None:
                if (
                    (
                        (fullOperationMax[ip] > 0)
                        & (fullOperationMax[ip] < partLoadMin_ip[ip])
                    )
                    .any()
                    .any()
                ):
                    raise ValueError(
                        '"operationRateMax" needs to be higher than "partLoadMin" or 0 for component '
                        + name
                    )
            if fullOperationFix[ip] is not None:
                if (
                    (
                        (fullOperationFix[ip] > 0)
                        & (fullOperationFix[ip] < partLoadMin_ip[ip])
                    )
                    .any()
                    .any()
                ):
                    raise ValueError(
                        '"fullOperationRateFix" needs to be higher than "partLoadMin" or 0 for component '
                        + name
                    )
            if fullOperationMin[ip] is not None:
                raise ValueError(
                    '"operationRateMin" must not be set if "partLoadMin" is set for component '
                    + name
                )
    return partLoadMin_ip


def checkAndSetInvestmentPeriodCostParameter(
    esM, name, data, dimension, locationalEligibility, years
):
    """MISSING."""
    # stock years are only considered for parameter for which the
    # years contain investment periods and stock years
    _years = [int(esM.startYear + ip * esM.investmentPeriodInterval) for ip in years]
    checkInvestmentPeriodParameters(name, data, _years)

    # set the costs
    parameter = {}
    for ip in years:
        # map of year name (e.g. 2020) to intenral name (e.g. 0)
        # ip=int((_ip-esM.startYear)/esM.investmentPeriodInterval)
        _ip = int(esM.startYear + ip * esM.investmentPeriodInterval)
        if (
            isinstance(data, (int, np.integer))
            or isinstance(data, float)
            or isinstance(data, pd.Series)
        ):
            parameter[ip] = checkAndSetCostParameter(
                esM, name, data, dimension, locationalEligibility
            )
        elif isinstance(data, dict):
            parameter[ip] = checkAndSetCostParameter(
                esM, name, data[_ip], dimension, locationalEligibility
            )
        else:
            raise TypeError(
                f"Parameter of {name} should be a pandas series or a dictionary."
            )
    return parameter


def checkCostCurve(esM, costCurve, isSource):
    """Validate and normalize a stepwise (piecewise-linear, monotonic) cost/revenue curve."""

    isTimeVarying = isinstance(costCurve, pd.DataFrame)
    if isinstance(costCurve, (list, tuple)):
        if len(costCurve) == 0:
            raise ValueError("costCurve must contain at least one (width, price) segment.")
        for i, segment in enumerate(costCurve):
            if not (isinstance(segment, (tuple, list)) and len(segment) == 2):
                raise TypeError(f"costCurve segment {i} has to be a (width, price) tuple.")
            if not all(isinstance(value, (int, float)) for value in segment):
                raise TypeError(f"costCurve segment {i}: width and price have to be numbers.")
        costCurve = pd.DataFrame(
            [[value for segment in costCurve for value in segment]],
            columns=pd.MultiIndex.from_product([range(len(costCurve)), ["width", "price"]]),
        )
    elif isTimeVarying:
        # One row per time step of the esM, exactly like the other FINE time series.
        checkTimeSeriesIndex(esM, costCurve)
    else:
        raise TypeError(
            "costCurve has to be either a list of (width, price) tuples or a pandas "
            "DataFrame with a 2-level column MultiIndex of (segment, {'width','price'})."
        )


    if not isinstance(costCurve.columns, pd.MultiIndex) or costCurve.columns.nlevels != 2:
        raise TypeError(
            "costCurve DataFrame has to have a 2-level column MultiIndex of "
            "(segment, {'width','price'})."
        )
    fields = set(costCurve.columns.get_level_values(1))
    if fields != {"width", "price"}:
        raise TypeError(
            "costCurve DataFrame's second column level has to be exactly "
            f"{{'width', 'price'}}, got {fields}."
        )
    segments = sorted(set(costCurve.columns.get_level_values(0)))
    if segments != list(range(len(segments))):
        raise ValueError(
            "costCurve segment indices (first column level) have to be a contiguous "
            f"range starting at 0, got {segments}."
        )
    for seg in segments:
        if (seg, "width") not in costCurve.columns or (seg, "price") not in costCurve.columns:
            raise ValueError(f"costCurve segment {seg} is missing a 'width' or 'price' column.")
    if costCurve.isnull().any().any():
        raise ValueError("costCurve must not contain NaN values.")


    widths = [costCurve[(seg, "width")].astype(float) for seg in segments]
    prices = [costCurve[(seg, "price")].astype(float) for seg in segments]
    for seg in segments:
        if (widths[seg] < 0).any():
            raise ValueError(f"costCurve segment {seg}: widths have to be positive.")
        if (prices[seg] < 0).any():
            raise ValueError(f"costCurve segment {seg}: prices have to be positive.")
        infMask = np.isinf(widths[seg].to_numpy())
        if infMask.any() and seg != segments[-1]:
            raise ValueError(
                f"costCurve segment {seg}: only the last segment's width may be infinite."
            )
        if infMask.any() and not infMask.all():
            raise ValueError(
                "costCurve: the last segment's width has to be either infinite for every "
                "timestep or finite for every timestep."
            )

    direction = "non-decreasing" if isSource else "non-increasing"
    kind = "cost (Source)" if isSource else "revenue (Sink)"
    for seg in segments[:-1]:
        current, following = prices[seg], prices[seg + 1]
        violation = (current > following) if isSource else (current < following)
        if violation.any():
            badIndex = costCurve.index[violation.to_numpy()][0]
            where = f" at timestep {badIndex}" if isTimeVarying else ""
            raise ValueError(
                f"costCurve prices must be {direction} across segments for a {kind} "
                f"component{where}: segment {seg} (price={current[badIndex]}) is not "
                f"{direction} relative to segment {seg + 1} (price={following[badIndex]})."
            )


    if not isTimeVarying:
        return [float(w.iloc[0]) for w in widths], [float(p.iloc[0]) for p in prices], False
    return widths, prices, True


def processCommodityCost(esM, name, data, locationalEligibility):
    """Check a commodity cost or revenue parameter and convert it to a time series
    (DataFrame) per investment period. Zero or None results in None.
    """
    checkInvestmentPeriodParameters(name, data, esM.investmentPeriodNames)

    if (
        isinstance(data, dict)
        and any(x is None for x in data.values())
        and not all(x is None for x in data.values())
    ):
        raise TypeError(
            f"Parameter of {name} can not be None for individual investment periods if specified for as dict."
        )

    # a zero cost is treated as no cost, so that no zero time series is built
    if isinstance(data, (int, np.integer, float)) and data == 0:
        data = None

    parameterCost = {}
    for ip, _ip in zip(esM.investmentPeriods, esM.investmentPeriodNames):
        value = data[_ip] if isinstance(data, dict) else data
        if isinstance(value, (int, np.integer, float)) or (
            isinstance(value, pd.Series) and set(value.index) != set(esM.totalTimeSteps)
        ):
            parameterCost[ip] = checkAndSetCostParameter(
                esM, name, value, Dimension.ONE, locationalEligibility
            )
        elif isinstance(value, (pd.Series, pd.DataFrame, type(None))):
            parameterCost[ip] = checkAndSetTimeSeries(
                esM, name, value, locationalEligibility
            )
        else:
            raise TypeError(f"Parameter of {name} has an unsupported type.")

    # Convert any static Series parameters into DataFrames with MultiIndex and pass through checkAndSetTimeSeries
    for ip in esM.investmentPeriods:
        if isinstance(parameterCost[ip], pd.Series):
            series = parameterCost[ip]
            # A scalar or per-location value gets broadcast across every
            # location in the energy system model (see checkAndSetCostParameter),
            # including locations the component is not eligible for. Mask those
            # out before handing the data to checkAndSetTimeSeries, which
            # otherwise rejects nonzero values at ineligible locations.
            if locationalEligibility is not None:
                mask = locationalEligibility.reindex(series.index).fillna(0)
                series = series.where(mask != 0, 0.0)
            df = pd.DataFrame(
                [series.values] * len(esM.totalTimeSteps),
                index=esM.totalTimeSteps,
                columns=series.index,
            )
            parameterCost[ip] = checkAndSetTimeSeries(
                esM, name, df, locationalEligibility
            )
    return parameterCost


def checkAndSetTimeSeriesConversionFactors(
    esM, commodityConversionFactorsTimeSeries, locationalEligibility
):
    """MISSING."""
    if commodityConversionFactorsTimeSeries is not None:
        if not isinstance(commodityConversionFactorsTimeSeries, pd.DataFrame):
            if len(esM.locations) == 1:
                if isinstance(commodityConversionFactorsTimeSeries, pd.Series):
                    fullCommodityConversionFactorsTimeSeries = pd.DataFrame(
                        commodityConversionFactorsTimeSeries.values,
                        index=commodityConversionFactorsTimeSeries.index,
                        columns=list(esM.locations),
                    )
                else:
                    raise TypeError(
                        "The commodityConversionFactorsTimeSeries data type has to be a pandas DataFrame or Series"
                    )
            else:
                raise TypeError(
                    "The commodityConversionFactorsTimeSeries data type has to be a pandas DataFrame"
                )
        elif isinstance(commodityConversionFactorsTimeSeries, pd.DataFrame):
            fullCommodityConversionFactorsTimeSeries = (
                commodityConversionFactorsTimeSeries
            )
        else:
            raise TypeError(
                "The commodityConversionFactorsTimeSeries data type has to be a pandas DataFrame or Series"
            )

        checkTimeSeriesIndex(esM, fullCommodityConversionFactorsTimeSeries)

        fullCommodityConversionFactorsTimeSeries = checkRegionalColumnTitles(
            esM, fullCommodityConversionFactorsTimeSeries, locationalEligibility
        )

        if (
            locationalEligibility is not None
            and fullCommodityConversionFactorsTimeSeries is not None
        ):
            # Check if given conversion factors indicate the same eligibility
            data = fullCommodityConversionFactorsTimeSeries.copy().sum().abs()
            data[data > 0] = 1
            if (data.sort_index() > locationalEligibility.sort_index()).any().any():
                warnings.warn(
                    "The locationalEligibility and commodityConversionFactorsTimeSeries parameters "
                    "indicate different eligibilities."
                )

        fullCommodityConversionFactorsTimeSeries = (
            fullCommodityConversionFactorsTimeSeries.copy()
        )
        (
            fullCommodityConversionFactorsTimeSeries["Period"],
            fullCommodityConversionFactorsTimeSeries["TimeStep"],
        ) = (0, fullCommodityConversionFactorsTimeSeries.index)

        return fullCommodityConversionFactorsTimeSeries.set_index(
            ["Period", "TimeStep"]
        )
    return None


def _addColumnsBalanceLimit(balanceLimit, locations):
    # check and set lower bounds
    if "lowerBound" not in balanceLimit.columns:
        # default as in docs: lowerBound is set to False
        balanceLimit["lowerBound"] = 0
    elif any(x for x in balanceLimit["lowerBound"] if x not in [0, 1]):
        raise ValueError(
            "lowerBound in balanceLimit must be set to either True, False, 0 or 1"
        )
    # check and set locations:
    for loc in list(locations) + ["Total"]:
        if loc not in balanceLimit.columns:
            balanceLimit[loc] = None
    return balanceLimit


def checkAndSetPathwayBalanceLimit(esM, pathwayBalanceLimit, locations):
    """MISSING."""
    # pathwayBalanceLimit has to be DataFrame with locations as columns,
    # if valid for whole model
    if pathwayBalanceLimit is None:
        processedPathwayBalanceLimit = None
    else:
        if not isinstance(pathwayBalanceLimit, pd.DataFrame):
            raise ValueError("Wrong datatype for pathwayBalanceLimit")
        processedPathwayBalanceLimit = _addColumnsBalanceLimit(
            pathwayBalanceLimit, locations
        )
    return processedPathwayBalanceLimit


def checkAndSetComponentLimit(
    esM,
    componentLimit,
    componentLimitEligibility,
    componentLimitEligibility2dim,
    locations,
):
    """Check the componentLimit input arguments and return their processed form.

    ``componentLimit`` is a pd.DataFrame indexed by componentLimitID. It needs the
    columns "value", "bound", "type" and "commodity", and may carry "ip" and
    "ipEnd" to restrict a row to one investment period or to a range of them.
    ``componentLimitEligibility`` (indexed by location) and
    ``componentLimitEligibility2dim`` (indexed by transmission connection) mark
    with 0/1 which locations each ID is summed over.

    :param esM: EnergySystemModel instance representing the energy system in which the
        componentLimit should be modeled
    :type esM: EnergySystemModel class instance

    :param componentLimit: the componentLimit rows, or None
    :type componentLimit: None or pd.DataFrame

    :param componentLimitEligibility: 0/1 eligibility per location and componentLimitID, or None
    :type componentLimitEligibility: None or pd.DataFrame

    :param componentLimitEligibility2dim: 0/1 eligibility per transmission connection and
        componentLimitID, or None
    :type componentLimitEligibility2dim: None or pd.DataFrame

    :param locations: locations of the energy system model
    :type locations: set of strings

    :returns: the processed componentLimit, componentLimitEligibility and
        componentLimitEligibility2dim
    :rtype: tuple of three elements, each None or pd.DataFrame
    """
    # "lower"/"upper"/"fixed" compare against a fixed number; "shareMax"/"shareMin"
    # compare against a fraction of the total over all locations
    validBounds = ["lower", "upper", "fixed", *SHARE_BOUNDS]
    validTypes = ["capacity", "commissioning", "operation", "balance"]

    eligibilityFrames = (componentLimitEligibility, componentLimitEligibility2dim)
    if componentLimit is None:
        given = [
            name
            for name, value in (
                ("componentLimitEligibility", componentLimitEligibility),
                ("componentLimitEligibility2dim", componentLimitEligibility2dim),
            )
            if value is not None
        ]
        if given:
            raise ValueError(
                f"{', '.join(given)} given without componentLimit. They only "
                "describe the rows of a componentLimit."
            )
        return None, None, None
    if all(frame is None for frame in eligibilityFrames):
        raise ValueError(
            "componentLimit needs componentLimitEligibility (locations), "
            "componentLimitEligibility2dim (transmission connections) or both."
        )

    # copy, because the ip columns are mapped to internal indices below and the
    # caller's DataFrame must not change under it. Without the copy a model
    # cannot be rebuilt from its own exported dict.
    _componentLimit = componentLimit.copy()

    if not isinstance(_componentLimit, pd.DataFrame):
        raise TypeError(
            "The componentLimit input argument has to be a pandas.DataFrame."
        )

    required_columns = ["value", "bound", "type", "commodity"]
    if not all(col in _componentLimit.columns for col in required_columns):
        raise ValueError(
            "componentLimit has to contain the columns 'value', 'bound', 'type', 'commodity'"
        )

    # each componentLimitID defines exactly one constraint
    duplicateIDs = sorted(
        {str(ID) for ID in _componentLimit.index[_componentLimit.index.duplicated()]}
    )
    if duplicateIDs:
        raise ValueError(
            "Each componentLimitID may appear only once in the index of "
            f"componentLimit. Repeated: {duplicateIDs}."
        )

    invalidBounds = sorted(set(_componentLimit["bound"]) - set(validBounds))
    if invalidBounds:
        raise ValueError(
            f"componentLimit 'bound' column contains {invalidBounds}. "
            f"Valid bounds are {validBounds}."
        )

    invalidTypes = sorted(set(_componentLimit["type"]) - set(validTypes))
    if invalidTypes:
        raise ValueError(
            f"componentLimit 'type' column contains {invalidTypes}. "
            f"Valid types are {validTypes}."
        )

    # the value has to be a finite number; a NaN would otherwise only fail
    # when pyomo builds the constraint
    values = pd.to_numeric(_componentLimit["value"], errors="coerce")
    notFinite = sorted(
        str(ID) for ID, value in values.items() if not np.isfinite(value)
    )
    if notFinite:
        raise ValueError(
            "componentLimit 'value' has to be a finite number. The "
            f"componentLimitID(s) {notFinite} are not."
        )
    _componentLimit["value"] = values.astype(float)

    # a commodity restricts the row to the components that carry it; an empty
    # cell, also one that came back from a file as "None" or NaN, means none
    # object dtype, because pandas 3 would store a None in a string column as NaN
    _componentLimit["commodity"] = pd.Series(
        [
            None if pd.isna(commodity) or commodity in ("None", "") else commodity
            for commodity in _componentLimit["commodity"]
        ],
        index=_componentLimit.index,
        dtype=object,
    )
    unknownCommodities = sorted(
        {
            str(commodity)
            for commodity in _componentLimit["commodity"]
            if commodity is not None and commodity not in esM.commodities
        }
    )
    if unknownCommodities:
        raise ValueError(
            "componentLimit 'commodity' column contains the commodities "
            f"{unknownCommodities}, which are not commodities of the model."
        )

    if "ip" not in _componentLimit.columns:
        warnings.warn(
            "componentLimit 'ip' column is missing. Assuming the first investment "
            "period for every row."
        )
        _componentLimit["ip"] = esM.investmentPeriodNames[0]
    if "ipEnd" not in _componentLimit.columns:
        warnings.warn(
            "componentLimit 'ipEnd' column is missing. Every row applies to its "
            "'ip' only, not to a range of investment periods."
        )
        _componentLimit["ipEnd"] = None

    # translate ip and ipEnd to internal IPs using esM.investmentPeriodNames
    ip_map = {esM.investmentPeriodNames[ip]: ip for ip in esM.investmentPeriods}
    # a netCDF file gives the names of an object column back as strings, e.g. "2030"
    ip_map.update({str(name): ip for name, ip in list(ip_map.items())})
    ip_map[None] = None

    # an empty ip or ipEnd may arrive as None or, after a round trip through
    # a file, as NaN. Both mean "not set".
    # a float column keeps NaN even where None is inserted, so cast to object
    for column in ("ip", "ipEnd"):
        _componentLimit[column] = (
            _componentLimit[column]
            .astype(object)
            .where(_componentLimit[column].notna(), None)
        )

    missingIp = sorted(
        str(ID) for ID, ip in _componentLimit["ip"].items() if ip is None
    )
    if missingIp:
        raise ValueError(
            "componentLimit 'ip' has to name an investment period. It is empty "
            f"for the componentLimitID(s) {missingIp}."
        )

    # check that ip and ipEnd values are valid investment period names
    for column in ("ip", "ipEnd"):
        invalid = sorted(
            {
                str(ip)
                for ip in _componentLimit[column]
                if ip is not None and ip not in ip_map
            }
        )
        if invalid:
            raise ValueError(
                f"componentLimit '{column}' column contains the invalid "
                f"investment period names {invalid}. Valid names are "
                f"{esM.investmentPeriodNames}."
            )

    # from here on the columns hold internal investment period indices
    _componentLimit["ip"] = _componentLimit["ip"].map(ip_map)
    _componentLimit["ipEnd"] = _componentLimit["ipEnd"].map(ip_map)

    isRange = _componentLimit["ipEnd"].notna()
    reversedRange = sorted(
        str(ID)
        for ID, row in _componentLimit[isRange].iterrows()
        if row["ipEnd"] < row["ip"]
    )
    if reversedRange:
        raise ValueError(
            "componentLimit 'ipEnd' lies before 'ip' for the componentLimitID(s) "
            f"{reversedRange}."
        )

    # In a stochastic model the investment periods are alternative scenarios,
    # not steps of a pathway, so summing over a range of them has no meaning.
    if esM.stochasticModel and isRange.any():
        raise ValueError(
            "componentLimit rows cannot span a range of investment periods in a "
            "stochastic model, because its investment periods are alternative "
            "scenarios. Offending componentLimitID(s): "
            f"{sorted(str(ID) for ID in _componentLimit[isRange].index)}."
        )

    # An installed capacity is a stock, so it cannot be summed over a range of
    # investment periods. "commissioning" is the additive quantity and is the
    # one to use with an ipEnd.
    capacityRange = _componentLimit[(_componentLimit["type"] == "capacity") & isRange]
    if not capacityRange.empty:
        raise NotImplementedError(
            "componentLimit rows with type='capacity' cannot span a range of "
            "investment periods, because an installed capacity is a stock and "
            "not an additive quantity. Use type='commissioning' for a range, or "
            "leave 'ipEnd' empty. Offending componentLimitID(s): "
            f"{sorted(capacityRange.index)}."
        )

    if componentLimitEligibility is not None:
        if not isinstance(componentLimitEligibility, pd.DataFrame):
            raise TypeError(
                "The componentLimitEligibility input argument has to be a pandas.DataFrame."
            )
        if set(locations) != set(componentLimitEligibility.index):
            raise ValueError(
                "componentLimitEligibility does not have the same locations as the model"
            )
        if not componentLimitEligibility.isin([0, 1]).all().all():
            raise ValueError(
                "componentLimitEligibility has to contain only 0 and 1 as values"
            )

    if componentLimitEligibility2dim is not None:
        if not isinstance(componentLimitEligibility2dim, pd.DataFrame):
            raise TypeError(
                "The componentLimitEligibility2dim input argument has to be a pandas.DataFrame."
            )
        # the index holds (locFrom, locTo) connections between model locations
        connections = componentLimitEligibility2dim.index
        invalidConnections = sorted(
            str(connection)
            for connection in connections
            if not (
                isinstance(connection, tuple)
                and len(connection) == 2
                and connection[0] in locations
                and connection[1] in locations
                and connection[0] != connection[1]
            )
        )
        if invalidConnections:
            raise ValueError(
                "The index of componentLimitEligibility2dim has to hold "
                "(locFrom, locTo) pairs of two different model locations, e.g. a "
                "pd.MultiIndex. Invalid entries: "
                f"{invalidConnections}."
            )
        if not componentLimitEligibility2dim.isin([0, 1]).all().all():
            raise ValueError(
                "componentLimitEligibility2dim has to contain only 0 and 1 as values"
            )

    # a balance is the net amount that enters a group of locations, so it is not
    # defined for a set of connections
    if componentLimitEligibility2dim is not None:
        balanceOverConnections = sorted(
            str(ID)
            for ID, row in _componentLimit.iterrows()
            if row["type"] == "balance" and ID in componentLimitEligibility2dim.columns
        )
        if balanceOverConnections:
            raise ValueError(
                "componentLimit rows with type='balance' are summed over locations "
                "and cannot use componentLimitEligibility2dim. Offending "
                f"componentLimitID(s): {balanceOverConnections}."
            )

    shareRows = _componentLimit[_componentLimit["bound"].isin(SHARE_BOUNDS)]
    # the share is a fraction, so anything outside [0, 1] is either vacuous or
    # forces the group to zero, and is far more likely a typo
    outOfRange = sorted(
        str(ID) for ID, row in shareRows.iterrows() if not 0 <= row["value"] <= 1
    )
    if outOfRange:
        raise ValueError(
            "A share bound ('shareMax'/'shareMin') takes a fraction between 0 and 1. "
            f"The componentLimitID(s) {outOfRange} are outside that range."
        )
    # a share of a signed sum has no meaning: the total can be 0 or negative
    shareOfBalance = sorted(
        str(ID) for ID, row in shareRows.iterrows() if row["type"] == "balance"
    )
    if shareOfBalance:
        raise ValueError(
            "Share bounds ('shareMax'/'shareMin') are not defined for type='balance', "
            "whose total is signed. Offending componentLimitID(s): "
            f"{shareOfBalance}."
        )
    # share bounds are defined over locations only
    if componentLimitEligibility2dim is not None:
        shareOverConnections = sorted(
            str(ID)
            for ID in shareRows.index
            if ID in componentLimitEligibility2dim.columns
        )
        if shareOverConnections:
            raise ValueError(
                "Share bounds ('shareMax'/'shareMin') are summed over locations "
                "and cannot use componentLimitEligibility2dim. Offending "
                f"componentLimitID(s): {shareOverConnections}."
            )

    # every row has to name the locations or the connections it is summed over,
    # in exactly one of the two eligibility frames
    for ID in _componentLimit.index.unique():
        framesWithID = [
            frame
            for frame in eligibilityFrames
            if frame is not None and ID in frame.columns
        ]
        if len(framesWithID) != 1:
            raise ValueError(
                f"The componentLimitID '{ID}' has to be a column of exactly one of "
                "componentLimitEligibility and componentLimitEligibility2dim. It is "
                f"a column of {len(framesWithID)}."
            )
        if not (framesWithID[0][ID] == 1).any():
            raise ValueError(
                f"No location or connection is marked eligible for the "
                f"componentLimitID '{ID}'."
            )

    return (
        _componentLimit,
        componentLimitEligibility,
        componentLimitEligibility2dim,
    )


def checkAndSetBalanceLimit(esM, balanceLimit, locations):
    """MISSING."""
    # balanceLimit has to be DataFrame with locations as columns or Dict per
    # investment periods as keys and described dataframe as values,
    # if valid for whole model

    if balanceLimit is None:
        return None

    checkInvestmentPeriodParameters(
        "balanceLimit", balanceLimit, esM.investmentPeriodNames
    )
    processedBalanceLimit = {}

    for ip in esM.investmentPeriods:
        _ip = esM.investmentPeriodNames[ip]

        if isinstance(balanceLimit, dict):
            if balanceLimit[_ip] is None:
                _balanceLimit = None
            else:
                _balanceLimit = balanceLimit[_ip].copy()
        else:
            _balanceLimit = balanceLimit.copy()

        if _balanceLimit is not None:
            if not isinstance(_balanceLimit, pd.DataFrame):
                raise TypeError(
                    "The balanceLimit input argument has to be a pandas.DataFrame."
                )
            if not all(
                [
                    col in list(locations) + ["Total", "lowerBound"]
                    for col in _balanceLimit.columns
                ]
            ):
                raise ValueError(
                    "Location indices in the balanceLimit do not match the input locations.\n"
                    + "balanceLimit columns: "
                    + str(set(_balanceLimit.columns))
                    + "\n"
                    + "Input regions: "
                    + str(locations)
                )
            processedBalanceLimit[ip] = _balanceLimit
        else:
            processedBalanceLimit[ip] = None

        if processedBalanceLimit[ip] is not None:
            processedBalanceLimit[ip] = _addColumnsBalanceLimit(
                processedBalanceLimit[ip], locations
            )
    return processedBalanceLimit


def checkAndSetFullLoadHoursParameter(
    esM, name, data, dimension, locationalEligibility
):
    """MISSING."""
    checkInvestmentPeriodParameters(name, data, esM.investmentPeriodNames)
    parameter = {}
    for ip in esM.investmentPeriods:
        _ip = esM.investmentPeriodNames[ip]
        if data is None:
            parameter[ip] = None
        else:
            if isinstance(data, dict):
                _data = data[_ip]
            else:
                _data = data

            if isinstance(_data, int) or isinstance(_data, float):
                if _data < 0:
                    raise ValueError(
                        "Value error in "
                        + name
                        + " detected.\n Full load hours limitations have to be positive."
                    )
                if dimension == Dimension.ONE:
                    parameter[ip] = pd.Series(
                        [float(_data) for loc in esM.locations], index=esM.locations
                    )
                elif dimension == Dimension.TWO:
                    parameter[ip] = pd.Series(
                        [float(_data) for loc in locationalEligibility.index],
                        index=locationalEligibility.index,
                    )
            elif isinstance(_data, pd.Series):
                _data = checkConnectionIndex(_data, locationalEligibility)
                _data = _data.astype(float)
                if _data.isnull().any():
                    raise ValueError(
                        "Value error in "
                        + name
                        + " detected.\n"
                        + "An economic parameter contains values which are not numbers."
                    )
                if (_data < 0).any():
                    raise ValueError(
                        "Value error in "
                        + name
                        + " detected.\n"
                        + "All entries in economic parameter series have to be positive."
                    )
                parameter[ip] = _data
            elif _data is None:
                parameter[ip] = None
    return parameter


def parsePeriodDurationHours(periodDuration):
    """Return the length of one period in hours.

    :param periodDuration: Length of a period, either a number of hours or a
        pandas Timedelta string such as '24h', '1d' or '1w'.
    :type periodDuration: integer, float or string

    :returns: The period length in hours.
    :rtype: float
    """
    if isinstance(periodDuration, str):
        return pd.Timedelta(periodDuration).total_seconds() / 3600
    return float(periodDuration)


def checkClusteringInput(
    numberOfTypicalPeriods, numberOfTimeStepsPerPeriod, totalNumberOfTimeSteps
):
    """MISSING."""
    (
        isStrictlyPositiveInt(numberOfTypicalPeriods),
        isStrictlyPositiveInt(numberOfTimeStepsPerPeriod),
    )
    if not totalNumberOfTimeSteps % numberOfTimeStepsPerPeriod == 0:
        raise ValueError(
            f"The numberOfTimeStepsPerPeriod ({numberOfTimeStepsPerPeriod}) has to be an integer divisor of the total number of time"
            + f" steps considered in the energy system model ({totalNumberOfTimeSteps})."
        )
    if totalNumberOfTimeSteps < numberOfTypicalPeriods * numberOfTimeStepsPerPeriod:
        raise ValueError(
            "The product of the numberOfTypicalPeriods and the numberOfTimeStepsPerPeriod has to be \n"
            + "smaller than the total number of time steps considered in the energy system model."
        )


def checkDeclareOptimizationProblemInput(
    timeSeriesAggregation, isTimeSeriesDataClustered
):
    """MISSING."""
    if not isinstance(timeSeriesAggregation, bool):
        raise TypeError("The timeSeriesAggregation parameter has to be a boolean.")

    if timeSeriesAggregation and not isTimeSeriesDataClustered:
        raise ValueError(
            "The time series flag indicates possible inconsistencies in the aggregated time series "
            " data.\n--> Call the cluster function first, then the optimize function."
        )


def checkOptimizeInput(
    timeSeriesAggregation,
    isTimeSeriesDataClustered,
    logFileName,
    threads,
    solver,
    timeLimit,
    optimizationSpecs,
    warmstart,
):
    """Ensure validity of input parameters for the optimization."""
    checkDeclareOptimizationProblemInput(
        timeSeriesAggregation, isTimeSeriesDataClustered
    )

    if not isinstance(logFileName, str):
        raise TypeError("The logFileName parameter has to be a string.")

    if not isinstance(threads, int) or threads < 0:
        raise TypeError("The threads parameter has to be a nonnegative integer.")

    if not isinstance(solver, str):
        raise TypeError("The solver parameter has to be a string.")

    if timeLimit is not None:
        isStrictlyPositiveNumber(timeLimit)

    if not isinstance(optimizationSpecs, str):
        raise TypeError("The optimizationSpecs parameter has to be a string.")

    if not isinstance(warmstart, bool):
        raise ValueError("The warmstart parameter has to be a boolean.")


def buildFullTimeSeries(df, periodsOrder, ip, axis=1, esM=None, divide=True):
    """MISSING."""
    # If segmentation is chosen, the segments of each period need to be unravelled to the original number of
    # time steps first
    if esM is not None and esM.segmentation:
        dataAllPeriods = []
        for p in esM.typicalPeriods:
            # Repeat each segment in each period as often as time steps are represented by the corresponding
            # segment
            repList = (
                esM.timeStepsPerSegment[ip].loc[p, :].tolist()
            )  # timeStepsPerSegment now ip-dependent
            # if divide is set to True, the values are divided when being unravelled, e.g. in order to fit provided
            # energy per segment provided energy per time step
            if divide:
                dataPeriod = pd.DataFrame(
                    np.repeat(np.divide(df.loc[p].values, repList), repList, axis=1),
                    index=df.xs(p, level=0, drop_level=False).index,
                )

            # if divide is set to Frue, the values are not divided when being unravelled e.g. in case of time-
            # independent costs
            else:
                dataPeriod = pd.DataFrame(
                    np.repeat(df.loc[p].values, repList, axis=1),
                    index=df.xs(p, level=0, drop_level=False).index,
                )
            dataAllPeriods.append(dataPeriod)
        # Concat data to multiindex dataframe with periods, components and locations as indices and inner-
        # period time steps as columns
        df = pd.concat(dataAllPeriods, axis=0)
    # Concat data according to periods order to cover the full time horizon
    data = []
    for p in periodsOrder:
        data.append(df.loc[p])

    return pd.concat(data, axis=axis, ignore_index=True)


def _operationIndexNames(nlevels):
    """Index level names for a formatted 1-dim operation frame.

    The frame is ``(component, location)`` by default. Variables carrying an extra pyomo
    set (currently only the part-load discretization point/segment) add middle level(s)
    between ``component`` and ``location``, named ``discretizationIndex``.

    :param nlevels: number of index levels of the formatted frame.
    :return: list of level names, length ``nlevels``.
    :rtype: list
    """
    nExtra = nlevels - 2
    if nExtra <= 0:
        return ["component", "location"]
    extras = [
        "discretizationIndex" if nExtra == 1 else f"discretizationIndex{i}"
        for i in range(nExtra)
    ]
    return ["component", *extras, "location"]


def formatOptimizationOutput(
    data, varType, dimension, ip, periodsOrder=None, compDict=None, esM=None
):
    """Functionality for formatting the optimization output. The function is used by the
    result pipeline of the ComponentModel class.

    **Required arguments:**

    :param data: Optimized values that should be formatted given as dictionary with the keys (component, location).
    :type data: dict

    :param varType: Define which type of variables are formatted. Options:
        * 'designVariables',
        * 'operationVariables'.
    :type varType: string

    :param dimension: Define the dimension of the data. Options:
        * '1dim',
        * '2dim'.
    :type dimension: string

    :param ip: investment period of transformation path analysis.
    :type ip: int

    **Default arguments:**
    :param periodsOrder: order of the periods of the time series data
        (list, [0] when considering a full temporal resolution,
        [typicalPeriod(0), ... ,typicalPeriod(totalNumberOfTimeSteps/numberOfTimeStepsPerPeriod-1)]
        when applying time series aggregation).
        The periodsOrder must be given if the varType is operationVariables because the full time series has to
        be re-engineered (not necessarily required if no time series aggregation methods are used).
        |br| * the default value is None.
    :type periodsOrder: list

    :param compDict: Dictionary of the component instances of interest.
        compDict is required if dimension is set to 2.
        |br| * the default value is None.
    :type compDict: dict

    :param esM: EnergySystemModel instance representing the energy system in which the components are modeled.
        An esM instance must be given if the varType is operationVariables because the full time series has to
        be re-engineered (not necessarily required if no time series aggregation methods are used).
        |br| * the default value is None
    :type esM: EnergySystemModel instance

    :return: formatted version of data. If data is an empty dictionary, it returns None.
    :rtype: pandas DataFrame
    """
    # If data is an empty dictionary (because no variables of that type were declared) return None
    if not data:
        return None
    # If the dictionary is not empty, format it into a DataFrame
    if varType == VarType.DESIGN and dimension == Dimension.ONE:
        # Convert dictionary to DataFrame, transpose, put the components name first and sort the index
        # Results in a one dimensional DataFrame
        df = pd.DataFrame(data, index=[0]).T.swaplevel(i=0, j=1, axis=0).sort_index()
        df = df[df.index.get_level_values(2) == ip]
        df = df.reset_index(level=2, drop=True)
        # Unstack the regions (convert to a two dimensional DataFrame with the region indices being the columns)
        # and fill NaN values (i.e. when a component variable was not initiated for that region)

        df = df.unstack(level=-1)
        # Get rid of the unnecessary 0 level
        df.columns = df.columns.droplevel()
        # Label the axes so downstream consumers (e.g. the xarray export) can rely on
        # names instead of positions. 1-dim design: rows = component, columns = location.
        df.index = df.index.set_names("component")
        df.columns = df.columns.set_names("location")
        return df
    if varType == VarType.DESIGN and dimension == Dimension.TWO:
        # Convert dictionary to DataFrame, transpose, put the components name first while keeping the order of the
        # regions and sort the index
        # Results in a one dimensional DataFrame
        df = pd.DataFrame(data, index=[0]).T
        df = df[df.index.get_level_values(2) == ip]
        df = df.reset_index(level=2, drop=True)
        indexNew = []
        for tup in df.index.tolist():
            loc1, loc2 = compDict[tup[1]]._mapC[tup[0]]
            indexNew.append((loc1, loc2, tup[1]))
        df.index = pd.MultiIndex.from_tuples(indexNew)
        df = df.swaplevel(i=0, j=2, axis=0).swaplevel(i=1, j=2, axis=0).sort_index()
        # Unstack the regions (convert to a two dimensional DataFrame with the region indices being the columns)
        # and fill NaN values (i.e. when a component variable was not initiated for that region)
        df = df.unstack(level=-1)
        # Get rid of the unnecessary 0 level
        df.columns = df.columns.droplevel()
        # Label the axes. 2-dim design: rows = (component, locationIn), columns =
        # locationOut (following the mapC convention "locationIn_locationOut").
        df.index = df.index.set_names(["component", "locationIn"])
        df.columns = df.columns.set_names("locationOut")
        return df
    if varType == VarType.OPERATION and dimension == Dimension.ONE:
        # Convert dictionary to DataFrame, transpose, put the period column first and sort the index

        # Results in a one dimensional DataFrame
        df = (
            pd.DataFrame(data, index=[0]).T.swaplevel(i=0, j=-2).sort_index()
        )  # swap location with periods --> periods is first column
        # Unstack the time steps (convert to a two dimensional DataFrame with the time indices being the columns)
        df = df.unstack(level=-1)
        # Get rid of the unnecessary 0 level
        df.columns = df.columns.droplevel()
        # Re-engineer full time series by using Pandas' concat method (only one loop if time series aggregation was not
        # used)
        # filter results for ip
        df = df[df.index.get_level_values(2) == ip]
        # drop ip from index
        df = df.reset_index(level=2, drop=True)
        df = buildFullTimeSeries(df, periodsOrder, ip, esM=esM)
        # Label the axes. 1-dim operation: rows = (component, location) with columns =
        # time. Variables with an extra pyomo set (the part-load discretization
        # point/segment) carry an additional middle level, named "discretizationIndex".
        df.index = df.index.set_names(_operationIndexNames(df.index.nlevels))
        df.columns = df.columns.set_names("time")
        return df
    if varType == VarType.OPERATION and dimension == Dimension.TWO:
        # Convert dictionary to DataFrame, transpose, put the period column first while keeping the order of the
        # regions and sort the index
        # Results in a one dimensional DataFrame
        df = pd.DataFrame(data, index=[0]).T
        indexNew = []
        for tup in df.index.tolist():
            loc1, loc2 = compDict[tup[1]]._mapC[tup[0]]
            indexNew.append((loc1, loc2, tup[1], tup[2], tup[3], tup[4]))
            # indexNew.append((loc1, loc2, tup[1], tup[2], tup[3]))
        df.index = pd.MultiIndex.from_tuples(indexNew)

        # Select rows where ip is equal to investigated ip
        df = df.iloc[df.index.get_level_values(3) == ip]
        # Delete ip from multiindex
        df = df.droplevel(3, axis=0)

        df = (
            df.swaplevel(i=1, j=2, axis=0)
            .swaplevel(i=0, j=3, axis=0)
            .swaplevel(i=2, j=3, axis=0)
            .sort_index()
        )
        # Unstack the time steps (convert to a two dimensional DataFrame with the time indices being the columns)
        df = df.unstack(level=-1)

        # Get rid of the unnecessary 0 level
        df.columns = df.columns.droplevel()

        # Re-engineer full time series by using Pandas' concat method (only one loop if time series aggregation was not
        # used)
        df = buildFullTimeSeries(df, periodsOrder, ip, esM=esM)
        # Label the axes. 2-dim operation: rows = (component, locationIn, locationOut),
        # columns = time.
        df.index = df.index.set_names(["component", "locationIn", "locationOut"])
        df.columns = df.columns.set_names("time")
        return df
    raise ValueError(
        "The varType parameter has to be either 'designVariables' or 'operationVariables'\n"
        + "and the dimension parameter has to be either '1dim' or '2dim'."
    )


def process2dimCapacityData(esM, name, data, years):
    """MISSING."""
    data = preprocess2dimInvestmentPeriodData(esM, name, data, years)
    for year in years:
        data[year] = preprocess2dimData(data[year])
    return data


def preprocess2dimInvestmentPeriodData(
    esM,
    name,
    data,
    ComponentInvestmentPeriods,
    locationalEligibility=None,
    mapC=None,
    discard=True,
):
    """MISSING."""
    parameter = {}
    for ip in ComponentInvestmentPeriods:
        # map of year name (e.g. 2020) to internal name (e.g. 0)
        year = int(esM.startYear + ip * esM.investmentPeriodInterval)

        if (
            isinstance(data, (int, np.integer))
            or isinstance(data, float)
            or isinstance(data, pd.DataFrame)
            or isinstance(data, pd.Series)
            or data is None
        ):
            parameter[ip] = data
        elif isinstance(data, dict):
            parameter[ip] = preprocess2dimData(
                data[year], mapC, locationalEligibility, discard
            )
        else:
            raise TypeError(
                f"Parameter of {name} should be a pandas dataframe or a dictionary."
            )

    return parameter


def preprocess2dimData(data, mapC=None, locationalEligibility=None, discard=True):
    """Change format of 2-dimensional data (for transmission components)."""

    def preprocessDataPerIp(data):
        if data is not None and isinstance(data, pd.DataFrame):
            if mapC is None:
                index, data_ = [], []
                counter = 0
                if data.isnull().values.any():
                    data = data.fillna(0)
                    warnings.warn(
                        "Invalid input.  A matrix contains NaNs. NaN-values are adapted to Zero automatically. Please check your input!"
                    )

                for loc1 in data.columns:
                    for loc2 in data.index:
                        if loc1 != loc2:
                            if discard:
                                # Structure: data[column][row]
                                if data[loc1][loc2] > 0:
                                    (
                                        index.append(loc1 + "_" + loc2),
                                        data_.append(data[loc1][loc2]),
                                    )
                            elif data[loc1][loc2] >= 0:
                                (
                                    index.append(loc1 + "_" + loc2),
                                    data_.append(data[loc1][loc2]),
                                )
                        elif counter == 0:
                            if data[loc1][loc2] != 0:
                                warnings.warn(
                                    "Matrix diagonale contains Non-Zeros. Location is connected to itself. Matrix adapted automatically. Please check your input!"
                                )
                                counter = counter + 1

                data_ = pd.Series(data_, index=index)
                return data_.sort_index()
            data_ = pd.Series(mapC).apply(lambda loc: data[loc[0]][loc[1]])
            return data_.sort_index()
        if isinstance(data, float) and locationalEligibility is not None:
            data_ = data * locationalEligibility
            return data_.sort_index()
        if isinstance(data, int) and locationalEligibility is not None:
            data_ = data * locationalEligibility
            return data_.sort_index()
        if isinstance(data, pd.Series):
            return data.sort_index()
        return data

    if isinstance(data, dict):
        return {ip: preprocessDataPerIp(data[ip]) for ip in data.keys()}
    return preprocessDataPerIp(data)


def output(output, verbose, val):
    """Output a message using logging.

    :param output: The message to output
    :type output: str
    :param verbose: The current verbosity level
    :type verbose: int
    :param val: The verbosity threshold for this message (0 = INFO, >0 = DEBUG)
    :type val: int
    """
    if verbose == val:
        logger = logging.getLogger(__name__)
        if val == 0:
            logger.info(output)
        else:
            logger.debug(output)


def checkNumberOfConversionFactors(commods):
    """Missing."""
    if len(commods) > 2:
        if all([isinstance(value, (int, float)) for value in commods.values()]):
            raise ValueError(
                "Currently commodityConversionFactors are overwritten by commodityConversionFactorsPartLoad."
            )
        raise ValueError(
            "Currently only two commodities are allowed in conversion processes that use commodityConversionFactorsPartLoad."
        )
    return True


# ruff: noqa: PLW0127 # included technically unnecessary elif for readability
def checkAndSetTimeHorizon(
    startYear, endYear=None, nbOfSteps=None, nbOfRepresentedYears=None
):
    """Check if there are enough input parameters given for defining the time horizon for the myopic approach.
    Calculate the number of optimization steps and the number of represented years per each step if not given.
    """
    if (endYear is not None) & (nbOfSteps is None) & (nbOfRepresentedYears is None):
        # endYear is given; determine the nbOfRepresentedYears
        diff = endYear - startYear

        def biggestDivisor(diff):
            for i in [10, 5, 3, 2, 1]:
                if diff % i == 0:
                    return i
            return i

        nbOfRepresentedYears = biggestDivisor(diff)
        nbOfSteps = int(diff / nbOfRepresentedYears)
    elif (
        (endYear is None) & (nbOfSteps is not None) & (nbOfRepresentedYears is not None)
    ):
        # Endyear will be calculated by nbOfSteps and nbOfRepresentedYears
        nbOfSteps = nbOfSteps
    elif (endYear is None) & (nbOfSteps is not None) & (nbOfRepresentedYears is None):
        # If number of steps is given but no endyear and no the number of represented years per optimization run,
        # nbOfRepresentedYears is set to 1 year.
        nbOfRepresentedYears = 1
    elif (endYear is not None) & (nbOfSteps is not None):
        diff = endYear - startYear
        if diff % nbOfSteps != 0:
            raise ValueError(
                "Number of Steps does not fit for the given time horizon between start and end year."
            )
        if (diff % nbOfSteps == 0) & (nbOfRepresentedYears is not None):
            if diff / nbOfSteps != nbOfRepresentedYears:
                raise ValueError(
                    "Number of represented years does not fit for the given time horizon and the number of steps."
                )
    elif (
        (endYear is not None) & (nbOfSteps is None) & (nbOfRepresentedYears is not None)
    ):
        diff = endYear - startYear
        if diff % nbOfRepresentedYears != 0:
            raise ValueError(
                "Number of represented Years is not an integer divisor of the requested time horizon."
            )
        nbOfSteps = int(diff / nbOfRepresentedYears)
    else:
        nbOfSteps = 1
        nbOfRepresentedYears = 1

    return nbOfSteps, nbOfRepresentedYears


def checkStockYears(
    stockCommissioning, startYear, investmentPeriodInterval, ipTechnicalLifetime
):
    """Missing."""
    if stockCommissioning is None:
        return [], []
    if not isinstance(stockCommissioning, dict):
        raise ValueError("stockCommissioning must be None or a dict")

    # check years
    for year, yearly_stock in stockCommissioning.items():
        if not isinstance(year, int):
            raise ValueError("Years of stockCommissioning must be int")
        if year >= startYear:
            raise ValueError("Stock years must be smaller than the start year")
        if (year - startYear) % investmentPeriodInterval != 0:
            raise ValueError(
                f"stockCommissioning was initialized for {year} "
                + "but can only be initialized for "
                + "years which are a multiple of the investment period length."
            )
    stockYears = [x for x in stockCommissioning.keys()]
    processedStockYears = [
        int((x - startYear) / investmentPeriodInterval)
        for x in stockCommissioning.keys()
    ]
    processedStockYears = [
        x for x in processedStockYears if x >= -ipTechnicalLifetime.max()
    ]

    return stockYears, processedStockYears


def checkAndSetStock(component, esM, stockCommissioning):
    """Missing."""
    if stockCommissioning is None:
        return stockCommissioning

    # check type of stockCommissioning
    if not isinstance(stockCommissioning, dict):
        raise TypeError("stockCommissioning must be None or a dict")

    # get regions
    if component.dimension == Dimension.ONE:
        regions = esM.locations
    if component.dimension == Dimension.TWO:
        regions = [
            loc1 + "_" + loc2
            for loc1 in esM.locations
            for loc2 in esM.locations
            if loc1 != loc2
        ]
    # check data for stockCommissioning
    for year, yearly_stock in stockCommissioning.items():
        if not isinstance(year, int):
            raise ValueError("Years of stockCommissioning must be int")
        if (year - esM.startYear) % esM.investmentPeriodInterval != 0:
            raise ValueError(
                f"stockCommissioning was initialized for {year} "
                + "but can only be initialized for "
                + "years which are a multiple of the investment period length."
            )
        # float and int for capacity are only allowed if there is only one region
        if isinstance(yearly_stock, int) or isinstance(yearly_stock, float):
            if not len(esM.locations) == 1:
                raise ValueError(
                    "esM has more than one location, so the location of the stock has to be set."
                )
            # if there is only one region, convert into pd.series region:stock
            isPositiveNumber(yearly_stock)
            stockCommissioning[year] = pd.Series(
                data={list(esM.locations)[0]: yearly_stock}
            )
        elif isinstance(yearly_stock, pd.Series):
            # series must have all locations as index and float/int for values

            if not sorted(yearly_stock.index) == sorted(regions):
                raise ValueError(
                    f"Initialize the stock for all regions for the year '{year}'"
                    + " even if its just 0"
                )
            if any(
                not isinstance(x, float)
                and not isinstance(x, int)
                and not isinstance(x, np.int64)
                for x in yearly_stock.values
            ):
                raise ValueError(f"Stock capacities in year '{year}' must be int/float")
            if not (yearly_stock >= 0).all():
                raise ValueError(
                    f"stockCommissioning of '{component.name}' is negative or NaN for {year} "
                    + f"in location(s) {yearly_stock[~(yearly_stock >= 0)].index.tolist()}; "
                    + "stock must be >= 0."
                )

        else:
            raise TypeError(
                "stockCommissioning must be a dict of keys for years and "
                + "pd.Series with location as index and stock as value."
            )

    # check if capacityFix and capacityMax is kept per region
    for loc in regions:
        installed_sum = 0
        for year in stockCommissioning.keys():
            if year < esM.startYear - component.technicalLifetime[loc]:
                pass
            else:
                # for floating numbers a normal sum can lead to floating point issues,
                # e.g. 4.19+2.19=6.380000000000001
                # therefore a rounding is applied, as otherwise the following
                if (
                    stockCommissioning[year][loc]
                    - round(stockCommissioning[year][loc], 10)
                    != 0
                ):
                    warnings.warn(
                        f"A stock comissioning of {stockCommissioning[year][loc]} was "
                        + f"passed for location {loc} in year {year}. "
                        + "It will be rounded to 10 digits to "
                        + "check if the installed stock capacity does "
                        + "not exceed capacityMax and capacityFix"
                    )
                installed_sum += round(stockCommissioning[year][loc], 10)
                installed_sum = round(installed_sum, 10)
        # reduce the installed_sum by the decommissioning, which will occur in
        # the first year
        if (
            esM.startYear - component.technicalLifetime[loc]
            in stockCommissioning.keys()
        ):
            installed_sum -= stockCommissioning[
                esM.startYear - component.technicalLifetime[loc]
            ][loc]
        if component.processedCapacityMax[0] is not None:
            if installed_sum > component.processedCapacityMax[0][loc]:
                raise ValueError(
                    f"The stock of {installed_sum} for '{component.name}' in region '{loc}' "
                    + f"exceeds its capacityMax of '{component.processedCapacityMax}' in the first year"
                )
        if component.processedCapacityFix[0] is not None:
            if installed_sum > component.processedCapacityFix[0][loc]:
                raise ValueError(
                    f"The stock of '{component.name}' in region '{loc}' "
                    + f"exceeds its capacityFix of '{component.processedCapacityFix}' in the first year"
                )

    # set into correct format, add 0'values and transform ip into [-1,-2,-3,...]
    # filter for commissioned stock older than technical lifetime and set to 0
    stock_df = pd.DataFrame.from_dict(stockCommissioning).T
    for loc in regions:
        yearsWithStockOlderThanTechLifetime = [
            x
            for x in stock_df.index
            if x < esM.startYear - component.technicalLifetime[loc]
        ]
        stockOlderThanTechnicalLifetime = stock_df.loc[
            yearsWithStockOlderThanTechLifetime, loc
        ]
        if len(yearsWithStockOlderThanTechLifetime) > 0:
            warnings.warn(
                f"Stock of component {component.name} in location "
                + f"{loc} will not be considered "
                + f"for years {list(stockOlderThanTechnicalLifetime.index)} as it "
                + "exceeds the technical lifetime. A capacity of "
                + f"{stockOlderThanTechnicalLifetime.sum().sum()} will be dropped."
            )
            stock_df.loc[yearsWithStockOlderThanTechLifetime, loc] = 0

    # convert original years to ip named years (e.g. -1,-2,-3)
    stock_df.index = [
        int((x - esM.startYear) / esM.investmentPeriodInterval) for x in stock_df.index
    ]

    # fill missing year for timeframe of entire technical lifetime
    if component.floorTechnicalLifetime:
        maxTechnicalLifetime = math.floor(component.ipTechnicalLifetime.max())
    else:
        maxTechnicalLifetime = math.ceil(component.ipTechnicalLifetime.max())
    allStockYears = [x for x in range(-1, -maxTechnicalLifetime - 1, -1)]
    stock_df = stock_df.reindex(allStockYears).fillna(0)
    return stock_df.T.to_dict(orient="series")


def setStockCapacityStartYear(component, esM, dimension):
    """Missing."""
    if dimension == Dimension.ONE:
        regions = esM.locations
    elif dimension == Dimension.TWO:
        regions = [
            loc1 + "_" + loc2
            for loc1 in esM.locations
            for loc2 in esM.locations
            if loc1 != loc2
        ]
    if component.processedStockCommissioning is None:
        return pd.Series(index=regions, data=0)

    stockCapacityStartYear = pd.Series()
    for loc in regions:
        _stock_location = 0
        if component.floorTechnicalLifetime:
            ipTechLifetime = math.floor(component.ipTechnicalLifetime[loc])
        else:
            ipTechLifetime = math.ceil(component.ipTechnicalLifetime[loc])
        for year in range(-1, -ipTechLifetime - 1, -1):
            _stock_location += component.processedStockCommissioning[year].loc[loc]
        stockCapacityStartYear[loc] = _stock_location
    return stockCapacityStartYear


def checkCO2ReductionTargets(CO2ReductionTargets, nbOfSteps):
    """Check if the CO2 reduction target is either None or the length of the given list equals the number of optimization steps."""
    if CO2ReductionTargets is not None:
        if len(CO2ReductionTargets) != nbOfSteps + 1:
            raise ValueError(
                "CO2ReductionTargets has to be None, or the length of the given list must equal the number \
 of optimization steps."
            )


def checkSinkCompCO2toEnvironment(esM, CO2ReductionTargets):
    """Check if a sink component object called >CO2 to environment< exists.
    This component is required if CO2 reduction targets are given.
    """
    if CO2ReductionTargets is not None:
        if "CO2 to environment" not in esM.componentNames:
            warnings.warn(
                "CO2 emissions are not considered in the current esM. CO2ReductionTargets will be ignored."
            )
            return None
    return CO2ReductionTargets


def checkSimultaneousChargeDischarge(tsCharge, tsDischarge):
    """Check if simultaneous charge and discharge occurs for StorageComponent.
    :param tsCharge: Charge time series of component, which is checked. Can be retrieved from
        chargeOperationVariablesOptimum.loc[compName]. Columns are the time steps, index are the regions.
    :type tsCharge: pd.DataFrame
    :param tsDischarge: Discharge time series of component, which is checked. Can be retrieved from
        dischargeOperationVariablesOptimum.loc[compName]. Columns are the time steps, index are the regions.
    :type tsDischarge: pd.DataFrame.

    :return: simultaneousChargeDischarge: Boolean with information if simultaneous charge & discharge happens
    :type simultaneousChargeDischarge: bool
    """
    # Merge Charge and Discharge Series
    ts = pd.concat([tsCharge.T, tsDischarge.T], axis=1)
    # If no simultaneous charge and discharge occurs ts[region][ts[region] > 0] will only return nan values. After
    # dropping them the len() is 0 and the check returns False. This is done for all regions in the list comprehension.
    # If any() region returns True the check returns True.
    return any(
        [
            len(ts[region][ts[region] > 0].dropna()) > 0
            for region in set(ts.columns.values)
        ]
    )


def addEmptyRegions(esM, data):
    """Check empty regions.
    If data for a region is missing, fill with 0s.
    """
    esM_locations = esM.locations
    data_locations = data.index
    missing_locations = [loc for loc in esM_locations if loc not in data_locations]

    if isinstance(data, pd.Series):
        for loc in missing_locations:
            tst = pd.Series([0], index=[loc])
            data = pd.concat([data, tst], axis=0)

    elif isinstance(data, pd.DataFrame):
        for loc in missing_locations:
            if loc not in data.columns:
                data[loc] = 0

    return data


def annuityPresentValueFactor(esM, compName, loc, years):
    """Calculate annuity of present value factor."""
    # DE:Rentenbarwertfaktor
    interestRate = esM.getComponent(compName).interestRate[loc]
    if interestRate == 0:
        return years
    return (((1 + interestRate) ** (years)) - 1) / (
        interestRate * (1 + interestRate) ** (years)
    )


def discountFactor(esM, ip, compName, loc):
    """Calculate discount factors."""
    return (
        1
        / (1 + esM.getComponent(compName).interestRate[loc])
        ** (ip * esM.investmentPeriodInterval)
        * (1 + esM.getComponent(compName).interestRate[loc])
    )


def checkConversionFactorProperties(comp, esM, commisDependingCcf):
    """Check commodity conversion factors (ccf) in order to determine if the conversion component is.
    a) ipDepending (ccf changes with investment period it is operated (e.g. due to weather changes))
    b) commisDepending (ccf changes based on year a component is commissioned (e.g. due to technological improvements)
    c) flexibleConversion (component can decide which commodity to use (within a specified commodity group)).
    """
    isIpDepending = False
    isCommisDepending = False
    flexibleConversion = False
    # Check that type is a dict
    if not isinstance(comp.commodityConversionFactors, dict):
        raise ValueError("commodityConversionFactor must be a dict")

    # 0. get a copy of the commodityConversionFactors
    commodityConversionFactors = comp.commodityConversionFactors.copy()

    # 1. check if the commodity conversion varies
    # a) not at all over transformation pathway
    # b) per investment period -> weather dependency
    # c) per commissioning year and investment period
    dictInDict = any(isinstance(x, dict) for x in commodityConversionFactors.values())
    commisInvestmentPeriodTuple = [
        (x, y)
        for x in (comp.stockYears + esM.investmentPeriodNames)
        for y in esM.investmentPeriodNames
        if x <= y < x + comp.technicalLifetime.max()
    ]
    dictKeys = sorted(list(commodityConversionFactors.keys()))

    if not dictInDict and commisDependingCcf:
        raise ValueError(
            'If parameter "commisDependingCcf" is set to True '
            "commodity conversion factors must be specified per "
            f"investment period. Please check {comp.name}"
        )
    if dictInDict and dictKeys == esM.investmentPeriodNames:
        # commodity conversion is not varied between the investment periods
        # the CCF can either be depended on the commissioning year or investment period
        if commisDependingCcf:
            isCommisDepending = True
        else:
            isIpDepending = True
        if any(
            isinstance(x, dict)
            for x in commodityConversionFactors[dictKeys[0]].values()
        ):
            flexibleConversion = True

    elif dictInDict and dictKeys == sorted(commisInvestmentPeriodTuple):
        # input keys of commodity conversion are varied over investment periods and commissioning years
        if any(
            isinstance(x, dict)
            for x in commodityConversionFactors[dictKeys[0]].values()
        ):
            raise NotImplementedError(
                "The combination of flexible and "
                "commissioning dependent conversion is not supported"
            )
        isIpDepending = True
        isDataVariating = False
        # check if also data is varied over commissioning year
        for ip in esM.investmentPeriodNames:
            # get commodity conversion factors in ip for all possible commissioning years
            _commisYearsForIp = [
                (x, y) for (x, y) in commisInvestmentPeriodTuple if y == ip
            ]
            _commodConvFactorForIp = [
                commodityConversionFactors[(x, y)] for (x, y) in _commisYearsForIp
            ]
            # define first one commodityConversionFactor of the ip as base to compare
            _baseCommodConvFactor = commodityConversionFactors[_commisYearsForIp[0]]

            # compare if all commodities are same as in the baseCommodConvFactor
            for ccf in _commodConvFactorForIp:
                for commod in ccf.keys():
                    # check for same datatype
                    if type(ccf[commod]) is not type(_baseCommodConvFactor[commod]):
                        raise ValueError(
                            f"Unallowed data type variation for commodity {commod} for yearly dependency."
                        )
                    if isinstance(ccf[commod], (pd.Series, pd.DataFrame)):
                        if not ccf[commod].equals(_baseCommodConvFactor[commod]):
                            isDataVariating = True
                            break
                    elif not ccf[commod] == _baseCommodConvFactor[commod]:
                        isDataVariating = True
                        break
        # if data is varying, set commis depending true
        if isDataVariating:
            isCommisDepending = True
    elif dictInDict and all(isinstance(x, str) for x in dictKeys):
        flexibleConversion = True
    elif dictInDict:
        raise ValueError(
            f"Wrong format for commodityConversionFactors for {comp.name}. "
            f"Please check the init."
        )

    return (isIpDepending, isCommisDepending, flexibleConversion)


def checkNestedNanValues(obj):
    """Missing."""
    if isinstance(obj, dict):
        return any(checkNestedNanValues(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(checkNestedNanValues(v) for v in obj)
    if isinstance(obj, pd.Series):
        return obj.isnull().any()
    if isinstance(obj, pd.DataFrame):
        return obj.isnull().values.any()
    if isinstance(obj, float):
        return math.isnan(obj)
    return False


def checkAndSetCommodityConversionFactor(comp, esM):
    """Set up the full commodity conversion factor, if necessary depending on
    commissioning year and investment period. Location-dependent parameter
    can be provided as pandas.Series indexed by locations or pandas.DataFrame
    with locations as columns and timesteps as index.
    """
    iterationList = esM.investmentPeriodNames
    commodityConversionFactors = comp.commodityConversionFactors.copy()
    if comp.isCommisDepending:
        iterationList = [
            (x, y)
            for x in (comp.stockYears + esM.investmentPeriodNames)
            for y in esM.investmentPeriodNames
            if x <= y < x + comp.technicalLifetime.max()
        ]
    elif comp.isIpDepending and isinstance(
        list(comp.commodityConversionFactors.keys())[0], tuple
    ):
        commodityConversionFactors = {
            ip: comp.commodityConversionFactors[(x, y)]
            for ip in esM.investmentPeriodNames
            for (x, y) in comp.commodityConversionFactors.keys()
            if y == ip
        }

    # 2. Check and set up commodity conversion factors
    def checkFactorCommod(ccf):
        if comp.flexibleConversion:
            commodities = []
            commodTypes = []
            for item in ccf.items():
                if isinstance(item[1], dict):
                    if item[0] in esM.commodities:
                        raise ValueError(
                            "Commodity group names must be different from commodity names. "
                            f"Group name '{item[0]}' is not valid.\n"
                            "Hint: If you want investment-period-dependent conversion factors, use:\n"
                            "  {YEAR: {'electricity': ..., 'hydrogen': ...}, ...}\n"
                            "and not:\n"
                            "  {'hydrogen': {YEAR: ...}}"
                        )
                    commodities += list(item[1].keys())
                    commodTypes += [
                        type(x)
                        for x in item[1].values()
                        if isinstance(x, (pd.Series, pd.DataFrame))
                    ]
                    if checkNestedNanValues(item[1]):
                        raise ValueError(
                            f"Commodity conversion factors for '{item[0]}' contain NaN values."
                        )
                    vals = list(item[1].values())
                    if not any(isinstance(v, (pd.Series, pd.DataFrame)) for v in vals):
                        if not (all(v > 0 for v in vals) or all(v < 0 for v in vals)):
                            raise ValueError(
                                f"All commodity conversion factors of {comp.name}"
                                f" in commodity group '{item[0]}' must have the same sign."
                            )
                else:
                    commodities.append(item[0])
                    commodTypes.append(type(item[1]))
        else:
            commodities = list(set(ccf.keys()))
            commodTypes = [
                type(x)
                for x in ccf.values()
                if isinstance(x, (pd.Series, pd.DataFrame))
            ]

            for key, value in ccf.items():
                if isinstance(value, dict):
                    raise ValueError(
                        f"{comp.name}: Invalid commodityConversionFactors format: found a nested dict under key '{key}'. "
                        "If you want investment-period-dependent conversion factors, use:\n"
                        "  {YEAR: {'electricity': ..., 'hydrogen': ...}, ...}\n"
                        "and not:\n"
                        "  {'hydrogen': {YEAR: ...}}"
                    )

                if isinstance(value, float) and math.isnan(value):
                    raise ValueError(f"NaN found at key '{key}'")

                if isinstance(value, list):
                    for i, v in enumerate(value):
                        if isinstance(v, float) and math.isnan(v):
                            raise ValueError(
                                f"NaN found at key '{key}' in list index {i}"
                            )

        checkCommodities(esM, set(commodities))
        return commodTypes

    def isLocationSeries(series):
        return set(series.index) <= set(esM.locations)

    if comp.isIpDepending or comp.isCommisDepending:
        commodTypesList = []
        for ccf in commodityConversionFactors.values():
            commodTypes = checkFactorCommod(ccf)
            commodTypesList += commodTypes
        if (pd.Series in commodTypesList or pd.DataFrame in commodTypesList) and len(
            set(commodTypesList)
        ) > 1:
            raise ValueError(
                f"Unallowed data type variation in commodity conversion factors of {comp.name} for yearly dependency."
            )
    else:
        checkFactorCommod(commodityConversionFactors)

    # 3. Setup of fullCommodityConversionFactor, processedConversionFactor and preprocessedConversionFactor
    fullCommodityConversionFactor = {}
    processedCommodityConversionFactor = {}
    preprocessedCommodityConversionFactor = {}
    for _key in iterationList:
        # get the required name for the keys of the resulting dict
        if comp.isCommisDepending:
            (y1, y2) = _key
            commisYearInternalName = int(
                (y1 - esM.startYear) / esM.investmentPeriodInterval
            )
            yearInternalName = esM.investmentPeriodNames.index(y2)
            newKeyName = (commisYearInternalName, yearInternalName)
        else:
            newKeyName = esM.investmentPeriodNames.index(_key)

        # get the original commodity conversion
        if comp.isIpDepending or comp.isCommisDepending:
            _commodityConversionFactors = commodityConversionFactors[_key]
        else:
            _commodityConversionFactors = commodityConversionFactors

        # initialize empty
        fullCommodityConversionFactor[newKeyName] = {}
        processedCommodityConversionFactor[newKeyName] = {}
        preprocessedCommodityConversionFactor[newKeyName] = {}

        for key, value in _commodityConversionFactors.items():
            if isinstance(value, dict):
                group = key
                processedCommodityConversionFactor[newKeyName][group] = {}
                processedCommodityConversionFactor[newKeyName][group] = {}
                preprocessedCommodityConversionFactor[newKeyName][group] = {}
                for commod in value.keys():
                    if isinstance(
                        _commodityConversionFactors[group][commod],
                        (pd.Series, pd.DataFrame),
                    ):
                        raise NotImplementedError(
                            "Flexible conversion components currently do not support "
                            "time series data for commodity conversion factors."
                        )

                    if isinstance(
                        _commodityConversionFactors[group][commod], (int, float)
                    ):
                        # fix values do not need a time-series aggregation and are written
                        # directly to processedCommodityConversion
                        processedCommodityConversionFactor[newKeyName][group][
                            commod
                        ] = _commodityConversionFactors[group][commod]
                        preprocessedCommodityConversionFactor[newKeyName][group][
                            commod
                        ] = processedCommodityConversionFactor[newKeyName][group][
                            commod
                        ]
                    else:
                        raise ValueError(
                            f"Data type '{_commodityConversionFactors}' for commodity "
                            + f"{commod} in {_key} not accepted."
                        )
            else:
                commod = key
                _factor = _commodityConversionFactors[commod]
                if isinstance(_factor, pd.Series):
                    if isLocationSeries(_factor):
                        processedCommodityConversionFactor[newKeyName][commod] = (
                            checkRegionalIndex(
                                esM, _factor.copy(), comp.locationalEligibility
                            )
                        )
                        preprocessedCommodityConversionFactor[newKeyName][commod] = (
                            processedCommodityConversionFactor[newKeyName][commod]
                        )
                    else:
                        fullCommodityConversionFactor[newKeyName][commod] = (
                            checkAndSetTimeSeriesConversionFactors(
                                esM, _factor, comp.locationalEligibility
                            )
                        )
                        preprocessedCommodityConversionFactor[newKeyName][commod] = (
                            fullCommodityConversionFactor[newKeyName][commod]
                        )
                elif isinstance(_factor, pd.DataFrame):
                    fullCommodityConversionFactor[newKeyName][commod] = (
                        checkAndSetTimeSeriesConversionFactors(
                            esM, _factor, comp.locationalEligibility
                        )
                    )
                    preprocessedCommodityConversionFactor[newKeyName][commod] = (
                        fullCommodityConversionFactor[newKeyName][commod]
                    )
                elif isinstance(_factor, (int, float)):
                    # fix values do not need a time-series aggregation and are written
                    # directly to processedCommodityConversion
                    processedCommodityConversionFactor[newKeyName][commod] = (
                        _commodityConversionFactors[commod]
                    )
                    preprocessedCommodityConversionFactor[newKeyName][commod] = (
                        processedCommodityConversionFactor[newKeyName][commod]
                    )
                else:
                    raise ValueError(
                        f"Data type '{_commodityConversionFactors}' for commodity "
                        + f"{commod} in {_key} not accepted."
                    )

    if comp.isCommisDepending and comp.flexibleConversion:
        raise ValueError(
            "Flexible Conversion is currently not available for commissioning"
            " year depended commodity conversion factors"
        )
    return (
        fullCommodityConversionFactor,
        processedCommodityConversionFactor,
        preprocessedCommodityConversionFactor,
    )


def checkEmissionFactors(comp, esM):
    """Check emission factors for flexible conversion components."""

    def is_nan(val):
        return isinstance(val, float) and math.isnan(val)

    if comp.emissionFactors is None:
        return None
    if not comp.flexibleConversion:
        raise NotImplementedError(
            "Emission factors can only be defined for flexible conversion components. "
            "For non flexible conversion components emission factors must be introduced "
            "within the commodity conversion factors. "
            f"Please check parameters for {comp.name}."
        )

    if any(not isinstance(key, str) for key in comp.emissionFactors.keys()):
        raise NotImplementedError(
            "Emission factors can not be specified per investment period."
        )
    for key, value in comp.emissionFactors.items():
        if isinstance(value, float) and is_nan(value):
            raise ValueError(f"NaN found in emission factor for key '{key}'")
        if isinstance(value, list):
            for i, v in enumerate(value):
                if isinstance(v, float) and is_nan(v):
                    raise ValueError(
                        f"NaN found in emission factor list for key '{key}', index {i}"
                    )
        if checkNestedNanValues(value):
            raise ValueError(
                f"Emission factors for '{comp.name}', '{key}' contain NaN values."
            )

    emission_commodities = list(comp.emissionFactors.keys())
    commodities = [
        commod
        for ef_group in comp.emissionFactors.values()
        for commod in ef_group.keys()
    ]

    if not set(emission_commodities + commodities).issubset(esM.commodities):
        raise ValueError(
            f"Error in emission commodities of emission factors for {comp.name}. "
            f"One or more of the emission commodities are not defined in the model."
        )

    flex_commodities = [
        commod
        for group in list(comp.processedCommodityConversionFactors.values())[0].values()
        if isinstance(group, dict)
        for commod in group.keys()
    ]

    if not set(commodities).issubset(flex_commodities):
        raise ValueError(
            "Emission factor commodities must also be present in conversion factor commodities. "
            f"Please check {comp.name}"
        )

    if any(
        emission_factor <= 0
        for emission_commod in comp.emissionFactors.keys()
        for emission_factor in comp.emissionFactors[emission_commod].values()
    ):
        raise ValueError(f"Emission factors of {comp.name} must be positive numbers.")

    return comp.emissionFactors


def checkAndSetFlowShares(comp, esM):
    """Check flow shares for flexible conversion components."""
    if comp.flowShares is None:
        return None
    if not comp.flexibleConversion:
        raise NotImplementedError(
            "Flow shares can only be defined for flexible conversion components. "
            f"Please check parameters for {comp.name}."
        )
    if not isinstance(comp.flowShares, dict):
        raise ValueError("Flow shares must be defined as a dictionary.")
    flex_commodities = [
        commod
        for group in list(comp.processedCommodityConversionFactors.values())[0].values()
        if isinstance(group, dict)
        for commod in group.keys()
    ]

    def checkFlowShares(flowShares):
        if not set(flowShares.keys()).issubset({"min", "max", "fix"}):
            raise ValueError(
                'Flow shares must be specified as "min", "max", or "fix" '
                f"values. Please check parameters for {comp.name}."
            )
        if "fix" in flowShares.keys() and not len(flowShares.keys()) == 1:
            raise ValueError(
                "If a flow share fix is passed no other flow shares are allowed."
            )
        for param in flowShares.keys():
            for commod, flowShare in flowShares[param].items():
                if commod not in flex_commodities:
                    raise ValueError(
                        "Flow shares commodities must be defined as flexible "
                        f"commodity. Please check {commod} in {comp.name}"
                    )
                if isinstance(flowShare, pd.Series):
                    if not ((flowShare <= 1).all() and (flowShare >= 0).all()):
                        raise ValueError("Flow shares must be between 0 and 1.")
                    if not flowShare.index.isin(esM.locations).all():
                        raise ValueError(
                            "Some of the specified locations in the "
                            "Flow shares are not represented in the ESM."
                        )
                elif not (0 <= flowShare <= 1):
                    raise ValueError("Flow shares must be between 0 and 1.")
                else:
                    flowShares[param][commod] = pd.Series(
                        flowShare, index=esM.locations
                    )
        return flowShares

    if set(comp.flowShares.keys()).issubset(set(esM.investmentPeriodNames)):
        if list(comp.flowShares.keys()) != esM.investmentPeriodNames:
            warnings.warn(
                f"Flow shares for {comp.name} were not defined for all investment periods."
            )
        processedFlowShares = {}
        for ipName, flowSharesIp in comp.flowShares.items():
            ip = esM.investmentPeriodNames.index(ipName)
            processedFlowShares[ip] = checkFlowShares(flowSharesIp)
    else:
        processedFlowShares = {
            ip: checkFlowShares(comp.flowShares) for ip in esM.investmentPeriods
        }

    return processedFlowShares


def getParametersForUnevenLifetimes(compName, loc, lifetimeAttr, esM):
    """Get parameters for uneven lifetimes."""
    comp = esM.getComponent(compName)
    ipEconomicLifetime = comp.ipEconomicLifetime[loc]
    ipTechnicalLifetime = comp.ipTechnicalLifetime[loc]

    # A) Fix operational costs for design variables.
    # Fix operation costs are applied over the entire operational time.
    # The duration of the operation time depends on the technical lifetime and
    # (in case it is not a multiple of the interval) weather it is floored
    # or ceiled to the next interval.
    if lifetimeAttr == "ipTechnicalLifetime":
        if esM.getComponent(compName).floorTechnicalLifetime:
            intervalsWithCompleteCosts = math.floor(ipTechnicalLifetime)
        else:
            intervalsWithCompleteCosts = math.ceil(ipTechnicalLifetime)
        # The following two parameters unrelevant for operation costs
        hasDesignCostsInEndingPartOfLastTechnicalLifetimeInterval = False
        hasDesignCostsInStartingPartOfLastEconomicLifetimeInterval = False

    # B) Costs for design variables.
    # The applied costs for the design variables are more complex.
    # The cost distrubutiuon depends on the economic lifetime, the technical
    # lifetime, the flooring/ceiling of the technical lifetime to the next
    # interval and the length of the interval.
    # Complex example: interval of 5 years, economic lifetime of 8 years,
    # technical lifetime of 13 years and technical lifetime is ceiled to 15 years
    # Then design costs need to be applied for
    # - first interval (0-4): all years of interval with costs
    # - second interval (5-9): costs only in years 5,6,7
    # - third interval (10-14): costs only in years 14,15 (as new capacity is required,
    #   the specific costs of the first interval are used)
    else:
        # if the technical and economic lifetime are in the same interval, both are affected by flooring
        economicAndTechnicalLifetimeInSameInterval = math.floor(
            ipEconomicLifetime
        ) == math.floor(ipTechnicalLifetime)
        if (
            economicAndTechnicalLifetimeInSameInterval
            and esM.getComponent(compName).floorTechnicalLifetime
        ):
            # example: interval 5, economic lifetime 6, technical lifetime 7
            # both lifetimes are then floored to 5
            _ipEconomicLifetime = math.floor(ipEconomicLifetime)
            _ipTechnicalLifetime = math.floor(ipTechnicalLifetime)
            # by rounding, no intervals will contain costs only for a few years
            hasDesignCostsInEndingPartOfLastTechnicalLifetimeInterval = False
            hasDesignCostsInStartingPartOfLastEconomicLifetimeInterval = False
        else:
            # example: interval 5, economic lifetime 7, technical lifetime 12
            _ipEconomicLifetime = ipEconomicLifetime
            if esM.getComponent(compName).floorTechnicalLifetime:
                # example: technical lifetime is floored to 10, year 10 and 11 not relevant and without costs
                hasDesignCostsInEndingPartOfLastTechnicalLifetimeInterval = False
                _ipTechnicalLifetime = math.floor(ipTechnicalLifetime)
            else:
                # example: technical lifetime is ceiled to 15, year 10 and 11 without costs, year 12,13,14 require additional costs
                hasDesignCostsInEndingPartOfLastTechnicalLifetimeInterval = True
                _ipTechnicalLifetime = ipTechnicalLifetime

            # economic lifetime leading to overhead years in last interval
            if _ipEconomicLifetime % 1 != 0:
                hasDesignCostsInStartingPartOfLastEconomicLifetimeInterval = True
            else:
                hasDesignCostsInStartingPartOfLastEconomicLifetimeInterval = False

        # interval with cost in all included years
        intervalsWithCompleteCosts = math.floor(_ipEconomicLifetime)

    return (
        intervalsWithCompleteCosts,
        hasDesignCostsInStartingPartOfLastEconomicLifetimeInterval,
        hasDesignCostsInEndingPartOfLastTechnicalLifetimeInterval,
    )


class _Solver:
    """Solver identifier with mutable value."""

    def __init__(self, value):
        self.value = value


class ImplementedSolvers:
    """Implemented solvers."""

    GLPK = _Solver("glpk")
    GUROBI = _Solver("gurobi")
    HIGHS = _Solver("highs")
    # Set by set_standard_solver(): the solver selected via the FINE_SOLVER
    # environment variable, otherwise Gurobi if available, otherwise HiGHS
    STANDARD_SOLVER = _Solver("gurobi")

    # Environment variable to select the standard solver explicitly (e.g. in CI)
    SOLVER_ENV_VARIABLE = "FINE_SOLVER"

    @classmethod
    def supported_solvers(cls):
        """Return the names of all solvers that can be selected explicitly.

        :return: names of the supported solvers
        :rtype: tuple of str
        """
        return (cls.GUROBI.value, cls.HIGHS.value, cls.GLPK.value)

    @classmethod
    def solver_from_environment(cls):
        """Return the solver selected via the FINE_SOLVER environment variable.

        The value is read at call time, stripped and lower-cased, but not
        validated (see set_standard_solver()).

        :return: name of the selected solver, or an empty string if
            FINE_SOLVER is not set
        :rtype: str
        """
        return os.environ.get(cls.SOLVER_ENV_VARIABLE, "").strip().lower()

    @staticmethod
    def _gurobi_available():
        """Check if Gurobi is installed with a valid full (non-size-limited) license.

        Creates a Gurobi model that exceeds the 2000-variable limit of the
        restricted license bundled with the gurobipy pip package, then tries
        to optimize it.  If creating the environment fails, no license is
        available at all; if optimize fails, only the restricted license is
        present.  Model and environment are properly disposed of so that
        license tokens are released.

        See https://support.gurobi.com/hc/en-us/articles/4424054948881
        """
        env = None
        model = None
        try:
            import gurobipy as gp  # noqa: PLC0415
        except ImportError:
            return False
        try:
            env = gp.Env(empty=True)
            env.setParam("OutputFlag", 0)
            env.start()
            model = gp.Model(env=env)
            model.addVars(2001)
            model.optimize()
            return True
        except gp.GurobiError:
            return False
        finally:
            if model is not None:
                model.close()
            if env is not None:
                env.close()

    @classmethod
    def is_available(cls, solver):
        """Check if a supported solver is installed and usable.

        For Gurobi, a full (non-size-limited) license is required, see
        _gurobi_available().

        :param solver: name of the solver, one of supported_solvers()
        :type solver: str

        :return: True if the solver can be used, False otherwise
        :rtype: bool
        """
        if solver == cls.GUROBI.value:
            return cls._gurobi_available()
        if solver == cls.HIGHS.value:
            from pyomo.contrib.appsi.solvers import Highs  # noqa: PLC0415

            return bool(Highs().available())
        if solver == cls.GLPK.value:
            # pyomo.environ registers the solver plugins, including GLPK
            import pyomo.environ as pyomo  # noqa: PLC0415

            return bool(pyomo.SolverFactory(solver).available(exception_flag=False))
        raise ValueError(
            f"Unsupported solver '{solver}'. "
            f"Supported solvers are: {', '.join(cls.supported_solvers())}."
        )

    @classmethod
    def set_standard_solver(cls):
        """Set STANDARD_SOLVER, either explicitly or by automatic detection.

        If a solver is selected via the FINE_SOLVER environment variable, it
        is used as STANDARD_SOLVER without any fallback: an unsupported or
        unavailable solver raises an error.

        Otherwise, Gurobi is used if it is available with a full license, and
        HiGHS if not.

        :raises ValueError: if the selected solver is not supported
        :raises RuntimeError: if the selected solver is not available
        """
        solver = cls.solver_from_environment()

        if solver:
            if solver not in cls.supported_solvers():
                raise ValueError(
                    f"Unsupported solver '{solver}' selected via {cls.SOLVER_ENV_VARIABLE}. "
                    f"Supported solvers are: {', '.join(cls.supported_solvers())}."
                )
            if not cls.is_available(solver):
                raise RuntimeError(
                    f"Solver '{solver}' was selected via {cls.SOLVER_ENV_VARIABLE}, but it is "
                    "not available. Check its installation"
                    + (
                        " and that a full (non-size-limited) license is active."
                        if solver == cls.GUROBI.value
                        else "."
                    )
                )
            cls.STANDARD_SOLVER.value = solver
        elif cls._gurobi_available():
            cls.STANDARD_SOLVER.value = cls.GUROBI.value
        else:
            cls.STANDARD_SOLVER.value = cls.HIGHS.value

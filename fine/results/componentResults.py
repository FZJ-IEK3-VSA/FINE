"""Post-processing of a solved component model.

Split out of :class:`fine.component.ComponentModel` so that the class keeps the model
formulation (sets, variables, constraints) as its subject. Everything here runs after the
solver: it reads the solved pyomo variables once, derives the economics from them and
assembles the optimization summary and the result accessors as views of those frames.

The methods are unchanged and still run as methods of the modeling class, because every
one of the seven modeling classes overrides one of the hooks
(``_extractSubclassRawResults``, ``_deriveSubclassEconomics``,
``_buildSubclassOptimizationSummary``, ...).
"""

import math
import warnings

import numpy as np
import pandas as pd

from fine import utils
from fine.enums import CostType, Dimension, VarType
from fine.results import frames, summary

# The four design cost contributions the summary reports, keyed by the summary property
# they end up in. Each is evaluated once per cost type - the arguments below are the same
# for NPV and TAC, only ``getOptValueCostType`` differs - by
# :meth:`~fine.results.componentEconomics.ComponentEconomicsMixin.getEconomicsDesign`.
# The two "IfBuilt" contributions read the binary commissioning variable and have no
# quadratic part.
DESIGN_COST_ARGUMENTS = {
    "capexCap": {
        "factorNames": ["processedInvestPerCapacity", "QPcostDev"],
        "QPfactorNames": ["processedQPcostScale", "processedInvestPerCapacity"],
        "lifetimeAttr": "ipEconomicLifetime",
        "varName": "commis",
        "divisorName": "CCF",
        "QPdivisorNames": ["QPbound", "CCF"],
    },
    "opexCap": {
        "factorNames": ["processedOpexPerCapacity", "QPcostDev"],
        "QPfactorNames": ["processedQPcostScale", "processedOpexPerCapacity"],
        "lifetimeAttr": "ipTechnicalLifetime",
        "varName": "commis",
        "QPdivisorNames": ["QPbound"],
    },
    "capexIfBuilt": {
        "factorNames": ["processedInvestIfBuilt"],
        "lifetimeAttr": "ipEconomicLifetime",
        "varName": "commisBin",
        "divisorName": "CCF",
    },
    "opexIfBuilt": {
        "factorNames": ["processedOpexIfBuilt"],
        "lifetimeAttr": "ipTechnicalLifetime",
        "varName": "commisBin",
    },
}


class OptimumView:
    """Read-only public ``*VariablesOptimum`` name of a modeling class.

    The optimal values are stored only in the raw results dict (``_rawResults``). The name
    is looked up in the class's :meth:`~ComponentResultsMixin._exportOptimumVarMap`, so that
    map is the only list of a class's optimum variables and of their raw results keys.

    For a single investment period the frame itself is returned, otherwise a dict keyed by
    investment period name. Reading the name raises ``AttributeError`` if the class has no
    such variable or holds no results for it (before ``optimize()``), as the plain
    attribute that this property replaces did.
    """

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        rawKey = next(
            (raw for raw, opt, _, _ in obj._exportOptimumVarMap() if opt == self.name),
            None,
        )
        rawResults = obj._rawResults
        values = {
            ip: results[rawKey]
            for ip, results in rawResults.items()
            if rawKey is not None and rawKey in results
        }
        if not values:
            raise AttributeError(
                f"'{type(obj).__name__}' holds no optimal values for '{self.name}'."
            )
        if len(rawResults) == 1:
            return next(iter(values.values()))
        return values

    def __set__(self, obj, value):
        raise AttributeError(
            f"'{self.name}' is read from the raw optimization results and cannot be set."
        )


class ComponentResultsMixin:
    """Result extraction, optimization summary and result accessors of a component model.

    Mixed into :class:`fine.component.ComponentModel`; not meant to be used on its own.
    The result state it owns is initialized in :meth:`__init__`.

    Attributes are populated by the result pipeline that
    :meth:`fine.energySystemModel.EnergySystemModel.optimize` runs:
    :meth:`extractRawResults`, :meth:`deriveEconomics` and
    :meth:`buildOptimizationSummary`.

    The public ``*VariablesOptimum`` names are :class:`OptimumView` properties that read
    ``_rawResults``; subclasses declare their own next to their
    :meth:`_exportOptimumVarMap` entries.
    """

    capacityVariablesOptimum = OptimumView()
    isBuiltVariablesOptimum = OptimumView()
    operationVariablesOptimum = OptimumView()
    commissioningVariablesOptimum = OptimumView()
    decommissioningVariablesOptimum = OptimumView()

    # Raw results keys of _exportOptimumVarMap that optimize() stores only if the Pyomo model
    # declares the variable. For every other key it stores a frame or None. The netCDF reader
    # restores a key missing from the file as None only if it is not listed here, so a loaded
    # model reports the same variables as the optimized one.
    _conditionalOptimumRawKeys = frozenset()

    def __init__(self):
        """Initialize the result state; empty until the model is solved."""
        super().__init__()
        self._optSummary = {}
        # Raw results dict: the only storage of the optimal values, and the source of the
        # summary, the result export and the public *VariablesOptimum properties. Filled by
        # extractRawResults/deriveEconomics during optimize(), or rebuilt by the netCDF
        # reader. Empty until the model is solved.
        self._rawResults = {}
        self._rawResults1dim = {}
        # Additional summary rows contributed by expansion modules that run after
        # the result pipeline (currently the piecewise linear cost function, see
        # registerExtraSummaryRows). Keyed by investment period name.
        self._extraSummaryRows = {}

    def extractRawResults(self, esM, pyM):
        """Extract the raw solved variable values into a results dictionary.

        The function is called after a successful optimization. It reads the solved pyomo
        design variables (capacity, commissioning, decommissioning, isBuilt) once per
        investment period and formats them with :func:`utils.formatOptimizationOutput`. It
        deliberately performs *no* economics calculations, big-M warnings or summary
        assembly. Subclass specific variables (e.g. operation, charge/discharge, state of
        charge) are added through the overridable :meth:`_extractSubclassRawResults` hook.

        **Required arguments**

        :param esM: EnergySystemModel instance representing the energy system in which the
            components are modeled.
        :type esM: EnergySystemModel instance

        :param pyM: pyomo ConcreteModel which stores the mathematical formulation of the model.
        :type pyM: pyomo ConcreteModel

        The results are stored on the component as ``self._rawResults`` (native dimension)
        and ``self._rawResults1dim`` (1-dim companion used by the economics/summary phase).
        Nothing is returned.
        """
        compDict, abbrvName = self.componentsDict, self.abbrvName
        capVar = getattr(esM.pyM, "cap_" + abbrvName)
        binVar = getattr(esM.pyM, "commisBin_" + abbrvName)
        commisVar = getattr(esM.pyM, "commis_" + abbrvName)
        decommisVar = getattr(esM.pyM, "decommis_" + abbrvName)

        # raw results key -> pyomo variable
        designVars = [
            ("capacity", capVar),
            ("commissioning", commisVar),
            ("decommissioning", decommisVar),
            ("isBuilt", binVar),
        ]

        rawResults = {}
        # 1-dim companion frames (used by the economics and summary phases)
        self._rawResults1dim = {}
        # drop rows contributed by expansion modules during a previous optimization
        self._extraSummaryRows = {}
        for ip in esM.investmentPeriods:
            ipName = esM.investmentPeriodNames[ip]
            rawResults[ipName] = {}
            self._rawResults1dim[ipName] = {}
            for varName, pyomoVar in designVars:
                values = pyomoVar.get_values()
                optVal = utils.formatOptimizationOutput(
                    values, VarType.DESIGN, Dimension.ONE, ip
                )
                optVal_ = utils.formatOptimizationOutput(
                    values, VarType.DESIGN, self.dimension, ip, compDict=compDict
                )
                # The public *VariablesOptimum properties return these frame objects
                # themselves, so treat them as immutable after optimization: mutating one
                # in place would change the summary and the export as well.
                rawResults[ipName][varName] = optVal_
                self._rawResults1dim[ipName][varName] = optVal

        self._rawResults = rawResults
        # let subclasses add their specific variables (operation, charge/discharge, ...)
        self._extractSubclassRawResults(esM, pyM, rawResults)

    def _extractSubclassRawResults(self, esM, pyM, rawResults):
        """Extract subclass specific raw variables (overridable hook).

        Subclasses add their variables (e.g. ``operation``) to ``rawResults`` in place. The
        base implementation does nothing.

        :param esM: EnergySystemModel instance.
        :type esM: EnergySystemModel instance

        :param pyM: pyomo ConcreteModel.
        :type pyM: pyomo ConcreteModel

        :param rawResults: nested dictionary built by :meth:`extractRawResults`, keyed by
            investment period name then variable name. Mutated in place.
        :type rawResults: dict
        """
        pass

    def deriveEconomics(self, esM, pyM):
        """Derive the economic (cost) results and write them into ``self._rawResults``.

        Called after :meth:`extractRawResults` populated ``self._rawResults`` with the solved
        raw variables. It computes the cost rows that are shown in the optimization summary
        (``invest``, ``capexCap``, ``opexCap``, ``capexIfBuilt``, ``opexIfBuilt``,
        ``investLifetimeExtension``, ``revenueLifetimeShorteningResale``, ``TAC`` and
        ``NPVcontribution``) from the component parameters and the raw 1-dim variable frames
        (:attr:`_rawResults1dim`). The derived frames are stored into the *same*
        ``self._rawResults`` dictionary under keys that match the summary property rows, so
        that the later summary assembly is a mechanical write. Subclass specific cost
        contributions (e.g. a storage's charge/discharge opex) are added through the
        overridable :meth:`_deriveSubclassEconomics` hook. Nothing is returned; the results
        dictionary is mutated in place.

        **Required arguments**

        :param esM: EnergySystemModel instance representing the energy system in which the
            components are modeled.
        :type esM: EnergySystemModel instance

        :param pyM: pyomo ConcreteModel which stores the mathematical formulation of the model.
        :type pyM: pyomo ConcreteModel
        """
        compDict = self.componentsDict

        # Derive every design cost contribution once per cost type; the keys are the
        # summary properties they feed (see DESIGN_COST_ARGUMENTS). Each call returns a
        # dict keyed by investment period.
        designCosts = {
            (prop, costType): self.getEconomicsDesign(
                pyM,
                esM,
                getOptValue=True,
                getOptValueCostType=costType,
                **arguments,
            )
            for prop, arguments in DESIGN_COST_ARGUMENTS.items()
            for costType in (CostType.NPV, CostType.TAC)
        }

        for ip in esM.investmentPeriods:
            ipName = esM.investmentPeriodNames[ip]
            # write the economic frames into the same results dict
            results_ip = self._rawResults[ipName]

            # Read raw solved design variables (1-dim) extracted by extractRawResults
            commisOptVal = self._rawResults1dim[ipName]["commissioning"]
            capOptVal = self._rawResults1dim[ipName]["capacity"]
            binCapOptVal = self._rawResults1dim[ipName]["isBuilt"]

            if capOptVal is not None:
                # Calculate the investment costs i (proportional to commissioning)
                i = commisOptVal.apply(
                    lambda commis: (
                        commis
                        * compDict[commis.name].processedInvestPerCapacity[ip]
                        * compDict[commis.name].QPcostDev[ip]
                        + (
                            compDict[commis.name].processedInvestPerCapacity[ip]
                            * compDict[commis.name].processedQPcostScale[ip]
                            / (compDict[commis.name].QPbound[ip])
                            * commis
                            * commis
                        )
                    ),
                    axis=1,
                )
                results_ip["invest"] = i

                # Annualized investment (CAPEX) and operational (OPEX) costs due to
                # capacity expansion.
                results_ip["capexCap"] = designCosts["capexCap", CostType.TAC][ip]
                results_ip["opexCap"] = designCosts["opexCap", CostType.TAC][ip]

                # add additional costs for lifetime extension or scrapping bonus if lifetime
                # is floored or ceiled to next interval
                investLifetimeExtension = pd.DataFrame(
                    0.0, index=i.index, columns=i.columns
                )
                revenueLifetimeShorteningResale = pd.DataFrame(
                    0.0, index=i.index, columns=i.columns
                )
                for component in i.index:
                    for loc in i.columns:
                        # only relevant if there is any invest
                        if np.isnan(i.loc[component, loc]):
                            val_investLifetimeExtension = 0
                            val_revenueLifetimeShorteningResale = 0
                        else:
                            techLifetime = compDict[component].technicalLifetime[loc]
                            econLifetime = compDict[component].economicLifetime[loc]
                            sameInterval = math.floor(
                                compDict[component].ipTechnicalLifetime[loc]
                            ) == math.floor(compDict[component].ipEconomicLifetime[loc])

                            # investLifetimeExtension
                            if (
                                esM.numberOfInvestmentPeriods > 1
                                and (techLifetime % esM.investmentPeriodInterval != 0)
                                and not compDict[component].floorTechnicalLifetime
                            ):
                                intervalPart = 1 - (
                                    compDict[component].ipTechnicalLifetime[loc] % 1
                                )
                                val_investLifetimeExtension = (
                                    i.loc[component, loc]
                                    * intervalPart
                                    / compDict[component].ipEconomicLifetime[loc]
                                )
                            else:
                                val_investLifetimeExtension = 0

                            # revenueLifetimeShorteningResale
                            if (
                                esM.numberOfInvestmentPeriods > 1
                                and econLifetime % esM.investmentPeriodInterval != 0
                                and compDict[component].floorTechnicalLifetime
                                and sameInterval
                            ):
                                intervalPart = (
                                    compDict[component].ipEconomicLifetime[loc] % 1
                                )
                                val_revenueLifetimeShorteningResale = (
                                    i.loc[component, loc]
                                    * intervalPart
                                    / compDict[component].ipEconomicLifetime[loc]
                                )
                            else:
                                val_revenueLifetimeShorteningResale = 0

                        investLifetimeExtension.loc[component, loc] = (
                            val_investLifetimeExtension
                        )
                        revenueLifetimeShorteningResale.loc[component, loc] = (
                            val_revenueLifetimeShorteningResale
                        )

                results_ip["investLifetimeExtension"] = investLifetimeExtension
                results_ip["revenueLifetimeShorteningResale"] = (
                    revenueLifetimeShorteningResale
                )

            if binCapOptVal is not None:
                # Calculate the investment costs i (fix value if component is built)
                i_bin = binCapOptVal.apply(
                    lambda dec: dec * compDict[dec.name].processedInvestIfBuilt[ip],
                    axis=1,
                )
                # invest is the sum of capacity expansion and isBuilt contributions
                if "invest" in results_ip:
                    results_ip["invest"] = results_ip["invest"].add(i_bin, fill_value=0)
                else:
                    results_ip["invest"] = i_bin

                # Annualized investment (CAPEX) and operational (OPEX) costs if built
                results_ip["capexIfBuilt"] = designCosts["capexIfBuilt", CostType.TAC][
                    ip
                ]
                results_ip["opexIfBuilt"] = designCosts["opexIfBuilt", CostType.TAC][ip]

            # Summarize all annualized contributions to the total annual cost. Mirrors the
            # former summary groupby (note: opexIfBuilt is intentionally not part of the TAC,
            # matching the previous behavior).
            tacParts = [
                results_ip[key]
                for key in ("capexCap", "opexCap", "capexIfBuilt")
                if key in results_ip
            ]
            if tacParts:
                results_ip["TAC"] = pd.concat(tacParts).groupby(level=0).sum()

            # Net present value contribution
            npv = pd.DataFrame()
            if capOptVal is not None:
                npv = npv.add(designCosts["capexCap", CostType.NPV][ip], fill_value=0)
                npv = npv.add(designCosts["opexCap", CostType.NPV][ip], fill_value=0)
            if binCapOptVal is not None:
                npv = npv.add(
                    designCosts["capexIfBuilt", CostType.NPV][ip], fill_value=0
                )
                npv = npv.add(
                    designCosts["opexIfBuilt", CostType.NPV][ip], fill_value=0
                )
            results_ip["NPVcontribution"] = npv

        # let subclasses add their specific cost contributions (e.g. charge/discharge opex)
        self._deriveSubclassEconomics(esM, pyM, self._rawResults)

        # Label the derived economic frames so the raw results dict is self-describing,
        # consistent with the solved-variable frames named in utils.formatOptimizationOutput.
        # All derived economics are flat ``component x location`` (2-dim connections are the
        # 1-dim pseudo-location convention) frames; the raw design/operation frames are already
        # named and either multi-level (2-dim, operation) or time-columned, so this sweep only
        # touches the flat component-indexed cost frames and needs no per-cost-term upkeep.
        for ipResults in self._rawResults.values():
            for frame in ipResults.values():
                if (
                    isinstance(frame, pd.DataFrame)
                    and frame.index.nlevels == 1
                    and frame.columns.nlevels == 1
                    and frame.index.name != "component"
                ):
                    frame.index = frame.index.set_names("component")
                    frame.columns = frame.columns.set_names("location")

    def _deriveSubclassEconomics(self, esM, pyM, rawResults):
        """Add subclass specific economic (cost) contributions (overridable hook).

        Subclasses add their cost frames (e.g. a storage's ``opexCharge``/``opexDischarge``)
        to ``rawResults`` in place and, where applicable, augment the aggregated ``TAC`` and
        ``NPVcontribution`` frames. The base implementation does nothing.

        :param esM: EnergySystemModel instance.
        :type esM: EnergySystemModel instance

        :param pyM: pyomo ConcreteModel.
        :type pyM: pyomo ConcreteModel

        :param rawResults: nested dictionary built by :meth:`extractRawResults` and extended
            by :meth:`deriveEconomics`, keyed by investment period name then variable name.
            Mutated in place.
        :type rawResults: dict
        """
        pass

    def _summaryIndexColumns(self, esM):
        """Column indices of the optimization summary, derived from the model's dimension.

        1-dim models are summarized per location, 2-dim models per connection between two
        locations (``"locIn_locOut"`` keys, see :meth:`_connectionLocationMap`).

        :param esM: EnergySystemModel instance (provides ``locations``).
        :type esM: EnergySystemModel instance

        :return: the column indices of the summary.
        :rtype: iterable of strings
        """
        if self.dimension == Dimension.TWO:
            return self._connectionLocationMap(esM).keys()
        return esM.locations

    def buildOptimizationSummary(self, esM):
        """Assemble the optimization summary and store it in ``self._optSummary``.

        Third and last phase of the result pipeline run by
        :meth:`fine.energySystemModel.EnergySystemModel.optimize`, after
        :meth:`extractRawResults` and :meth:`deriveEconomics` have populated
        ``self._rawResults``. It reads those frames only - no extraction, no economics.

        The summary is built in two steps: the design/economics rows shared by every
        component (:meth:`_buildOptimizationSummary`), followed by the component specific
        operation rows contributed by :meth:`_buildSubclassOptimizationSummary`. The
        summary units and column indices come from :meth:`_summaryPlantUnit` and
        :meth:`_summaryIndexColumns`, so a modeling class declares them once.

        :param esM: EnergySystemModel instance representing the energy system in which the
            components are modeled.
        :type esM: EnergySystemModel instance
        """
        plantUnit, unitApp = self._summaryPlantUnit()
        optSummaryBasic = self._buildOptimizationSummary(
            esM, self._summaryIndexColumns(esM), plantUnit, unitApp
        )
        self._optSummary = self._buildSubclassOptimizationSummary(esM, optSummaryBasic)

    def _publishOptimizationSummary(self, esM):
        """Set the public ``optSummary`` from ``self._optSummary``.

        For a perfect-foresight run the per-investment-period dict is kept as is; for a
        single-year optimization it is unwrapped to the one dataframe it contains, so that
        models built before the multi-investment-period support was added keep working.
        The ``*VariablesOptimum`` names need no such step: they are :class:`OptimumView`
        properties that read ``self._rawResults``.

        Called by :meth:`fine.energySystemModel.EnergySystemModel.optimize` once per
        modeling class, after :meth:`buildOptimizationSummary` has set ``self._optSummary``.

        :param esM: EnergySystemModel instance representing the energy system in which the
            components are modeled.
        :type esM: EnergySystemModel instance
        """
        if esM.numberOfInvestmentPeriods == 1:
            self.optSummary = self._optSummary[esM.investmentPeriodNames[0]]
        else:
            self.optSummary = self._optSummary

    def _connectionLocationMap(self, esM):
        """Return the ``"locIn_locOut" -> (locIn, locOut)`` map for 2-dim connections.

        :param esM: EnergySystemModel instance (provides ``locations``).
        :rtype: dict
        """
        return frames.connectionLocationMap(esM.locations)

    def _economicSummaryUnits(self, esM):
        """Property -> unit string for the derived economic summary rows.

        :param esM: EnergySystemModel instance (provides ``costUnit``).
        :rtype: dict
        """
        return frames.economicSummaryUnits(esM.costUnit)

    def _buildOptimizationSummary(self, esM, indexColumns, plantUnit, unitApp=""):
        r"""Assemble the optimization summary as a view of ``self._rawResults``.

        Called by :meth:`buildOptimizationSummary` after :meth:`extractRawResults` and
        :meth:`deriveEconomics` have populated ``self._rawResults`` (raw solved variables and
        derived economic frames) and ``self._rawResults1dim`` (1-dim companions). This method
        performs no extraction or economics; it only writes the already computed frames into
        the ``(Component, Property, Unit) x Locations`` summary DataFrame, keyed per
        investment period. It also emits the big-M proximity warning for capacities close to
        the chosen big-M value.

        **Required arguments**

        :param esM: EnergySystemModel instance representing the energy system in which the
            components are modeled.
        :type esM: EnergySystemModel instance

        :param indexColumns: set of strings with the column indices of the summary (locations
            or connections between locations).
        :type indexColumns: set

        :param plantUnit: attribute of the component that describes the unit of the plants
            (e.g. "commodityUnit" or "physicalUnit").
        :type plantUnit: string

        **Default arguments**

        :param unitApp: string appended to the capacity unit in the summary (e.g. '\\*h' for
            storage). |br| * the default value is ''.
        :type unitApp: string

        :return: summary of the optimized values, keyed by investment period name.
        :rtype: dict
        """
        return summary.buildOptimizationSummary(
            self.componentsDict,
            self._rawResults,
            self._rawResults1dim,
            esM,
            indexColumns,
            plantUnit,
            unitApp,
        )

    def getOptimalValues(self, name="all", ip=None):
        """Return optimal values of the components.

        :param name: name of the variable whose optimal values should be returned, e.g.
            'capacityVariablesOptimum', 'isBuiltVariablesOptimum',
            'operationVariablesOptimum', 'commissioningVariablesOptimum' or
            'decommissioningVariablesOptimum'; subclasses add their own (see
            :meth:`_exportOptimumVarMap`). For 'all', all variables are returned.
            |br| * the default value is 'all'
        :type name: string

        The returned frames carry named axes: the index is ``component`` and ``location``
        (1-dim) or ``component``, ``locationIn`` and ``locationOut`` (2-dim), and for
        operation variables the columns are ``time``. Code that relies on the axes being
        unnamed (e.g. ``reset_index()`` producing ``level_0``/``level_1`` columns) has to
        be adapted.

        :param ip: name of the investment period, e.g. 2020 for a model with
            startYear=2020.
            |br| * the default value is None, which selects the first investment period
        :type ip: int or None

        :returns: for a single variable ``{"values", "timeDependent", "dimension"}``; for
            all variables a dict of those, keyed by variable name. A variable the model did
            not produce results for (e.g. the maintenance variable of a model without
            maintenance) is left out.
        :rtype: dict

        :raises ValueError: if ``name`` is neither 'all' nor the name of a variable with
            results in this investment period.
        """
        if ip is None:
            # Investment periods are named by year (startYear + i * interval), so the
            # first one is not necessarily 0.
            ip = min(self._rawResults, default=None)
        results_ip = self._requireRawResults(ip)
        entries = {
            optName: {
                "values": results_ip[rawKey],
                "timeDependent": timeDependent,
                "dimension": dimension,
            }
            for rawKey, optName, timeDependent, dimension in self._exportOptimumVarMap()
            if rawKey in results_ip
        }
        if name == "all":
            return entries
        if name in entries:
            return entries[name]
        knownNames = [optName for _, optName, _, _ in self._exportOptimumVarMap()]
        if name in knownNames:
            raise ValueError(
                f"'{type(self).__name__}' has no results for '{name}' in investment "
                f"period {ip}. Variables with results: {list(entries)}."
            )
        raise ValueError(
            f"Unknown variable name '{name}' for '{type(self).__name__}'. Pass 'all' or "
            f"one of {knownNames}."
        )

    # ------------------------------------------------------------------
    # Results-dict accessors used by the xarray/netCDF export. They read the raw results
    # dict (``self._rawResults`` / ``self._rawResults1dim``) directly instead of reparsing
    # the summary DataFrame.
    # ------------------------------------------------------------------

    def _requireRawResults(self, ip):
        """Return ``self._rawResults[ip]``, with an explanatory error if it is not available.

        The raw results dict is populated by :meth:`extractRawResults` /
        :meth:`deriveEconomics` during ``esM.optimize()``, and is also reconstructed by
        :func:`fine.IOManagement.xarrayIO.readNetCDFtoEnergySystemModel` when an
        EnergySystemModel is read back from a netCDF file. It is only empty for a model that
        has neither been optimized nor loaded from a file with results.

        :param ip: investment period name (key into ``self._rawResults``).
        :type ip: string

        :return: the raw results of that investment period.
        :rtype: dict
        """
        if not self._rawResults:
            raise RuntimeError(
                f"No raw optimization results available for '{type(self).__name__}'. They are "
                "created by esM.optimize() or restored by reading a netCDF file with results - "
                "optimize the model or load an optimized model before exporting its results."
            )
        if ip not in self._rawResults:
            raise KeyError(
                f"No raw optimization results for investment period '{ip}' in "
                f"'{type(self).__name__}'. Available: {sorted(self._rawResults)}."
            )
        return self._rawResults[ip]

    def _exportOptimumVarMap(self):
        """Map raw result keys to the public optimum variable names.

        This list is the only place where a modeling class names its optimum variables:
        :meth:`getOptimalValues`, the :class:`OptimumView` properties and the result export
        all read it. A subclass that adds a variable extends this list and declares an
        :class:`OptimumView` property of the same name.

        Each entry carries an explicit ``dimension`` so a variable can be shaped
        independently of the component's own dimension (e.g. the LOPF phase angle is
        1-dim on a 2-dim component). Subclasses extend this list with their own
        variables (see :meth:`fine.storage.StorageModel._exportOptimumVarMap`).

        :return: list of ``(rawResultsKey, optimumVariableName, timeDependent, dimension)``
            tuples, in the order :meth:`getOptimalValues` returns them.
        :rtype: list
        """
        d = self.dimension
        return [
            ("capacity", "capacityVariablesOptimum", False, d),
            ("isBuilt", "isBuiltVariablesOptimum", False, d),
            ("operation", "operationVariablesOptimum", True, d),
            ("commissioning", "commissioningVariablesOptimum", False, d),
            ("decommissioning", "decommissioningVariablesOptimum", False, d),
        ]

    def getResultOptimalValues(self, ip, exclude=()):
        """Return the design/operation optima for the export, read from ``self._rawResults``.

        Per component, each optimum variable is shaped into a ``Series`` ready for
        ``.to_xarray()`` (same structure / dimension names the export produced before), from
        the same frames that :meth:`getOptimalValues` and the ``*VariablesOptimum`` properties
        return. These optima carry no unit, so the entries pair the series with ``None``.

        :param ip: investment period name (key into ``self._rawResults``).
        :type ip: string

        :param exclude: optimum variable names to leave out. Shaping a variable costs a
            ``stack``/``transpose`` per component, so a caller that discards a variable anyway
            should name it here instead of filtering the result afterwards.
            |br| * the default value is ()
        :type exclude: iterable of string

        :return: ``{componentName: {optimumVariableName: (values, None)}}``.
        :rtype: dict
        """
        results_ip = self._requireRawResults(ip)
        exclude = set(exclude)
        out = {compName: {} for compName in self.componentsDict}
        for rawKey, optName, timeDependent, dimension in self._exportOptimumVarMap():
            if optName in exclude:
                continue
            frame = results_ip.get(rawKey)
            if frame is None:
                continue
            for compName in self.componentsDict:
                if compName not in frame.index.get_level_values(0):
                    continue
                series = self._shapeOptimumResult(
                    frame.loc[compName], optName, timeDependent, dimension
                )
                out[compName][optName] = (series, None)
        return out

    def _shapeOptimumResult(self, sub, name, timeDependent, dimension):
        """Shape a single component's optimum frame into a ``to_xarray``-ready ``Series``.

        The shaping uses the variable's own ``dimension`` (from
        :meth:`_exportOptimumVarMap`), which may differ from ``self.dimension`` (e.g. the
        LOPF phase angle is 1-dim on a 2-dim component).

        :param sub: the component slice ``frame.loc[component]``.
        :param name: variable name (becomes the data variable name).
        :param timeDependent: whether the variable carries a ``time`` dimension.
        :param dimension: ``"1dim"`` or ``"2dim"`` shaping to apply to this variable.

        :rtype: pandas.Series
        """
        return frames.shapeOptimumResult(sub, name, timeDependent, dimension)

    def _summaryPlantUnit(self):
        """(plant unit attribute name, capacity unit suffix) for the design summary rows.

        :rtype: tuple(str, str)
        """
        return "commodityUnit", ""

    def _buildSubclassOptimizationSummary(self, esM, optSummaryBasic):
        """Add the subclass specific summary rows to the basic summary (overridable hook).

        Called by :meth:`buildOptimizationSummary` with the design/economics summary that
        every component shares. Subclasses prepend their operation rows (see e.g.
        :meth:`fine.conversion.ConversionModel._buildSubclassOptimizationSummary`) by reading
        the frames already present in ``self._rawResults``; they perform no extraction and no
        economics. The base implementation has no operation rows and passes the summary
        through unchanged.

        :param esM: EnergySystemModel instance.
        :type esM: EnergySystemModel instance

        :param optSummaryBasic: basic summary, keyed by investment period name.
        :type optSummaryBasic: dict

        :return: full optimization summary, keyed by investment period name.
        :rtype: dict
        """
        return optSummaryBasic

    def _subclassSummaryFrames(self, esM, ip):
        """Operation summary rows (per subclass) derived from ``self._rawResults``.

        These frames are the single source of the aggregated operation rows: they feed the
        optimization summary (written into the summary skeleton by
        :meth:`_writeOperationSummaryRows`) and the result export (:meth:`getResultSummaryDict`).

        :return: ordered list of ``(property, frame, unitFn)`` where ``frame`` is indexed by
            component with locations (1dim) / connections (2dim) as columns, and ``unitFn`` maps
            a component name to its unit string. The base class has no operation rows.
        :rtype: list
        """
        return []

    def _writeOperationSummaryRows(self, optSummary, esM, ipName):
        """Write the subclass operation rows (:meth:`_subclassSummaryFrames`) into the summary.

        Shared by every subclass' ``_buildSubclassOptimizationSummary`` so the operation
        aggregation is computed once (in :meth:`_subclassSummaryFrames`) and reused by the
        summary and the result export (:meth:`getResultSummaryDict`).

        :param optSummary: summary skeleton with a ``(Component, Property, Unit) x columns``
            MultiIndex; filled in place.
        :param esM: EnergySystemModel instance.
        :param ipName: investment period name (key into ``self._rawResults``).

        :return: the ``{property: frame}`` mapping (so callers can reuse the aggregated frames,
            e.g. for the storage charge/discharge warning).
        :rtype: dict
        """
        return frames.writeOperationSummaryRows(
            optSummary, self._subclassSummaryFrames(esM, ipName)
        )

    def getResultSummaryDict(self, esM, ip):
        """Assemble the time-independent summary results for the export from ``self._rawResults``.

        Reproduces, per component, the variable -> (values, unit) entries the export previously
        obtained by re-parsing ``getOptimizationSummary``. Design rows come from
        ``self._rawResults1dim`` and the derived economic rows from ``self._rawResults``; the
        subclass operation rows are added through :meth:`_subclassSummaryFrames`. For 1-dim
        components a value is a per-location ``Series`` (NaN-filled where absent, matching the
        summary's fixed columns); for 2-dim components it is a ``Series`` indexed by
        ``(locationIn, locationOut)`` with absent/NaN connections dropped (matching the summary's
        ``stack``), or ``None`` when the whole property is absent.

        :param esM: EnergySystemModel instance.
        :type esM: EnergySystemModel instance

        :param ip: investment period name (key into ``self._rawResults``).
        :type ip: string

        :return: ``{componentName: {property: (values, unit)}}``.
        :rtype: dict
        """
        compDict = self.componentsDict
        results_ip = self._requireRawResults(ip)
        results1dim_ip = self._rawResults1dim[ip]
        plantUnit, unitApp = self._summaryPlantUnit()

        def plantUnitFn(compName, suffix):
            return "[" + getattr(compDict[compName], plantUnit) + suffix + "]"

        # (property, frame, unit) in the order the summary lists them. ``unit`` is either a
        # fixed string or a callable ``comp -> unit`` for the per-component plant units. Design
        # rows use the 1-dim companion frames; economic rows use the derived frames. The
        # economic units are shared with the summary via :meth:`_economicSummaryUnits`.
        designRows = [
            (
                "capacity",
                results1dim_ip.get("capacity"),
                lambda c: plantUnitFn(c, unitApp),
            ),
            (
                "commissioning",
                results1dim_ip.get("commissioning"),
                lambda c: plantUnitFn(c, unitApp),
            ),
            (
                "decommissioning",
                results1dim_ip.get("decommissioning"),
                lambda c: plantUnitFn(c, unitApp),
            ),
            ("isBuilt", results1dim_ip.get("isBuilt"), "[-]"),
        ]
        econRows = [
            (prop, results_ip.get(prop), unit)
            for prop, unit in self._economicSummaryUnits(esM).items()
        ]
        rows = designRows + econRows + self._subclassSummaryFrames(esM, ip)

        mapC = self._connectionLocationMap(esM)
        out = {compName: {} for compName in compDict}
        for compName in compDict:
            for prop, frame, unit in rows:
                values = self._extractComponentResult(frame, compName, esM, mapC)
                if prop in frames.FOLDED_SUMMARY_PROPERTIES:
                    # The public optimization summary normalizes uncovered cells of these
                    # folded cost rows to zero (see ``buildOptimizationSummary``). Recreate
                    # its complete index here before the raw-results export turns the series
                    # into xarray; otherwise omitted 2-dim connections reappear as NaN when
                    # xarray aligns this variable with the component dataset's coordinates.
                    if self.dimension == Dimension.ONE:
                        fullIndex = pd.Index(sorted(esM.locations))
                    else:
                        fullIndex = pd.MultiIndex.from_tuples(mapC.values())
                    if values is None:
                        values = pd.Series(np.nan, index=fullIndex)
                    else:
                        values = values.reindex(fullIndex)
                    # Always export float. The summary fills an integer 0 into an object
                    # column, which made a fully filled row int64. A model read back from
                    # netCDF cannot tell a filled cell from a computed 0, so a dtype that
                    # depends on the filling would change on every netCDF round trip.
                    values = pd.to_numeric(values).astype(float).fillna(0.0)
                if values is None:
                    continue
                values = pd.to_numeric(values)
                series = self._nameResultSeries(values, prop)
                out[compName][prop] = (
                    series,
                    unit(compName) if callable(unit) else unit,
                )

        # Rows registered by expansion modules exist only for the components they apply to
        # (unlike the fixed property set above, which is NaN-filled for 1-dim components), so
        # they are only emitted where the component is actually present in the frame.
        for prop, frame, unit in self._extraSummaryRows.get(ip, []):
            for compName in compDict:
                if frame is None or compName not in frame.index:
                    continue
                values = self._extractComponentResult(frame, compName, esM, mapC)
                if values is None:
                    continue
                series = self._nameResultSeries(pd.to_numeric(values), prop)
                out[compName][prop] = (
                    series,
                    unit(compName) if callable(unit) else unit,
                )
        return out

    def registerExtraSummaryRows(self, ip, rows):
        """Publish result frames produced *after* the result pipeline into the results dict.

        Expansion modules that run once the component models are done (currently
        :class:`fine.expansionModules.piecewiseLinearCostFunction.PiecewiseLinearCostFunctionModel`,
        called from ``EnergySystemModel.optimize``) contribute additional result rows. They are
        stored in ``self._rawResults[ip]`` so the dict stays the single source of truth, and
        registered in ``self._extraSummaryRows`` so :meth:`getResultSummaryDict` exports them -
        the caller builds its optimization summary rows from the very same frames.

        :param ip: investment period name (key into ``self._rawResults``).
        :type ip: string

        :param rows: ``(property, frame, unit)`` triples - the same shape as
            :meth:`_subclassSummaryFrames` - where ``frame`` is indexed by component with one
            column per location and ``unit`` is a unit string or a ``component -> unit`` callable.
        :type rows: list

        :return: nothing; the frames are stored on the modeling class.
        """
        if not self._rawResults or ip not in self._rawResults or not rows:
            return
        if self.dimension != Dimension.ONE:
            # The frames are indexed by location, while a 2-dim model's result frames are
            # indexed by connection - there is no meaningful mapping, so nothing is published.
            warnings.warn(
                f"Extra result rows for the 2-dimensional modeling class "
                f"'{type(self).__name__}' cannot be added to the result export.",
                UserWarning,
            )
            return

        for prop, frame, _ in rows:
            self._rawResults[ip][prop] = frame
        self._extraSummaryRows.setdefault(ip, []).extend(rows)

    def _nameResultSeries(self, series, name):
        """Set the variable name and dimension-specific index names for the export.

        :param series: per-component result series (1dim: index = locations; 2dim: index =
            ``(locationIn, locationOut)`` tuples).
        :param name: variable name (becomes the data variable name after ``to_xarray``).

        :return: the same series, ready for ``.to_xarray()``.
        :rtype: pandas.Series
        """
        return frames.nameResultSeries(series, name, self.dimension)

    def _extractComponentResult(self, frame, compName, esM, mapC):
        """Shape a class-level result frame into the per-component export values.

        :param frame: frame indexed by component, columns are locations (1dim) or connections
            (2dim); may be ``None``.
        :param compName: component name to extract.
        :param esM: EnergySystemModel instance (provides ``locations``).
        :param mapC: mapping ``"locIn_locOut" -> (locIn, locOut)`` for the 2-dim split.

        :return: per-location ``Series`` (1dim, NaN-filled), ``(locationIn, locationOut)``
            ``Series`` (2dim, NaN dropped) or ``None`` to skip the variable.
        :rtype: pandas.Series or None
        """
        return frames.extractComponentResult(
            frame, compName, esM.locations, self.dimension, mapC
        )

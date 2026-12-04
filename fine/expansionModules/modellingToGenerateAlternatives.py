"""Modeling to Generate Alternatives (MGA) on top of ETHOS.FINE.

Workflow
  1. Solve the cost-optimal problem with esM.optimize() (skipped if the optimal cost is
     already known, e.g. given explicitly or restored from a netCDF-loaded esM).
  2. Add a constraint: total cost <= optimal cost + slack * |optimal cost|.
  3. Replace FINE's cost objective with a weighted sum of capacity / operation
     variables (minimized or maximized).
  4. Re-solve the existing Pyomo model (declaresOptimizationProblem=False).

  Operation variables are aggregated to annual sums (period occurrences and
  number of years are taken into account, so time series aggregation works).

  Before returning, the cost objective is restored and the near-optimal cost
  constraint is removed, so esM is left in the same state esM.optimize() would.
"""

import re
import time
import warnings
from pathlib import Path

import pyomo.environ as pyo
from netCDF4 import Dataset as NCDataset

from fine import utils
from fine.IOManagement.standardIO import writeOptimizationOutputToExcel
from fine.IOManagement.xarrayIO import writeEnergySystemModelToNetCDF

varPatterns = {
    "capacity": "cap_{}",
    "operation": "op_{}",
    "charge": "chargeOp_{}",
    "discharge": "dischargeOp_{}",
}
operationKinds = ("operation", "charge", "discharge")
selections = ("custom", "allCapacity", "allCapacityAndOperation")
senses = {
    "max": pyo.maximize,
    "maximize": pyo.maximize,
    "min": pyo.minimize,
    "minimize": pyo.minimize,
}


def safeName(name):
    """Filesystem- and netCDF-group-safe version of a name."""
    return re.sub(r"[^\w\-]+", "_", name)


# --------------------------------------------------------------------------- #
# Index helpers. FINE index layout: (loc, compName, [ip], [p, t])
# --------------------------------------------------------------------------- #
def periodOccurrence(esM, ip, p):
    """Return how many times typical period p occurs, for investment period ip if applicable."""
    occ = esM.periodOccurrences
    if isinstance(occ, dict):  # FINE versions with investment periods
        return occ[ip][p]
    return occ[p]


def _ip_of(idx):
    rest = idx[2:]
    return rest[0] if len(rest) in (1, 3) else None


def annualFactor(esM, idx):
    """1 for capacity variables, occurrence / numberOfYears for operation variables."""
    rest = idx[2:]
    if len(rest) < 2:
        return 1.0
    return periodOccurrence(esM, _ip_of(idx), rest[-2]) / esM.numberOfYears


def weightedParts(esM, var, weightOf):
    """One pass over a Pyomo variable. weightOf(idx) returns a weight or None (skip)."""
    parts = []
    for idx in var:
        w = weightOf(idx)
        if w is None:
            continue
        parts.append(w * annualFactor(esM, idx) * var[idx])
    return parts


# --------------------------------------------------------------------------- #
# (a) user-defined terms
# --------------------------------------------------------------------------- #
def termParts(esM, term):
    """Weighted objective terms for one user-defined term (see runMGA's 'custom' spec)."""
    pyM = esM.pyM
    comp = term["component"]
    kind = term["variable"]
    weight = float(term.get("weight", 1.0))
    locs = term.get("locations")
    ips = term.get("investmentPeriods")

    if comp not in esM.componentNames:
        raise KeyError(f"Unknown component '{comp}'.")
    if kind not in varPatterns:
        raise KeyError(f"Unknown variable '{kind}'. Use one of {list(varPatterns)}.")

    if ips is not None:
        nameToIndex = {name: i for i, name in enumerate(esM.investmentPeriodNames)}
        unknown = sorted(set(ips) - set(nameToIndex))
        if unknown:
            raise ValueError(
                f"Unknown investment period(s) {unknown} in term {term}; "
                f"valid periods are {list(esM.investmentPeriodNames)}."
            )
        ips = {nameToIndex[y] for y in ips}

    mdl = esM.componentModelingDict[esM.componentNames[comp]]
    var = pyM.find_component(varPatterns[kind].format(mdl.abbrvName))
    if var is None:
        available = [
            v.name
            for v in pyM.component_objects(pyo.Var)
            if v.name.endswith("_" + mdl.abbrvName)
        ]
        raise ValueError(
            f"'{kind}' is not available for '{comp}' "
            f"({type(mdl).__name__}). Variables of this class: {available}"
        )

    utils.output(
        f"    Adding {kind} of '{comp}' (weight {weight}) ...", esM.verboseLogLevel, 0
    )

    def weightOf(idx):
        if idx[1] != comp:
            return None
        if locs is not None and idx[0] not in locs:
            return None
        if ips is not None and _ip_of(idx) not in ips:
            return None
        return weight

    parts = weightedParts(esM, var, weightOf)
    if not parts:
        raise ValueError(f"No variables matched term {term}.")
    return parts


# --------------------------------------------------------------------------- #
# (b), (c) all capacity [and operation] variables of the model
# --------------------------------------------------------------------------- #
def lookupWeight(weights, comp, kind, default):
    """Resolve the weight of a component/variable pair, honoring per-variable overrides."""
    w = weights.get(comp, default)
    if isinstance(w, dict):  # per-variable override, e.g. {"capacity": 0.5}
        w = w.get(kind, default)
    return float(w)


def allVariableParts(esM, objSpec, includeOperation):
    """Weighted objective terms for all capacity (and, optionally, operation) variables."""
    pyM = esM.pyM
    default = float(objSpec.get("defaultWeight", 1.0))
    weights = objSpec.get("weights", {})
    exclude = set(objSpec.get("excludeComponents", []))
    unknown = (set(weights) | exclude) - set(esM.componentNames)
    if unknown:
        raise KeyError(
            f"Unknown components in weights/excludeComponents: {sorted(unknown)}"
        )

    kinds = ("capacity",) + (operationKinds if includeOperation else ())
    parts = []
    for mdl in esM.componentModelingDict.values():
        utils.output(
            f"    Adding variables of {type(mdl).__name__} ...", esM.verboseLogLevel, 0
        )
        for kind in kinds:
            varName = varPatterns[kind].format(mdl.abbrvName)
            var = pyM.find_component(varName)
            if var is None:  # e.g. no op_ variable for storage
                continue

            def weightOf(idx, kind=kind):
                comp = idx[1]
                if comp in exclude:
                    return None
                return lookupWeight(weights, comp, kind, default)

            parts += weightedParts(esM, var, weightOf)
    return parts


# --------------------------------------------------------------------------- #
# Objective, cost constraint, driver
# --------------------------------------------------------------------------- #
def objectiveParts(esM, objSpec):
    """Weighted objective terms for one MGA objective, dispatched on variableSelection."""
    selection = objSpec.get("variableSelection", "custom")
    if selection == "custom":
        if not objSpec.get("terms"):
            raise ValueError(
                f"Objective '{objSpec.get('name')}' is 'custom' but has no terms."
            )
        parts = [p for t in objSpec["terms"] for p in termParts(esM, t)]
    elif selection == "allCapacity":
        parts = allVariableParts(esM, objSpec, includeOperation=False)
    elif selection == "allCapacityAndOperation":
        parts = allVariableParts(esM, objSpec, includeOperation=True)
    else:
        raise ValueError(
            f"variableSelection must be one of {selections}, got '{selection}'."
        )
    if not parts:
        raise ValueError(f"Objective '{objSpec.get('name')}' contains no variables.")
    return parts


def setMGAObjective(esM, objSpec):
    """Replace the active objective with the weighted MGA objective."""
    pyM = esM.pyM
    t0 = time.perf_counter()
    sense = objSpec.get("sense", "max")
    pyoSense = senses.get(sense.lower())
    if pyoSense is None:
        raise ValueError(f"sense must be one of {sorted(senses)}, got '{sense}'.")
    selection = objSpec.get("variableSelection", "custom")
    utils.output(
        f"  Declaring MGA objective function ({sense}, variableSelection='{selection}') ...",
        esM.verboseLogLevel,
        0,
    )

    if pyM.find_component("Obj") is not None:
        utils.output(
            "    Removing previous objective function ...", esM.verboseLogLevel, 0
        )
        pyM.del_component("Obj")

    parts = objectiveParts(esM, objSpec)
    utils.output(
        f"    Building objective expression from {len(parts)} variables ...",
        esM.verboseLogLevel,
        0,
    )
    pyM.Obj = pyo.Objective(
        expr=pyo.quicksum(parts), sense=pyoSense
    )  # keep FINE's name "Obj"
    utils.output(
        f"  MGA objective function declared ({time.perf_counter() - t0:.1f} s).",
        esM.verboseLogLevel,
        0,
    )


def addCostSlackConstraint(esM, costExpr, optimalCost, slack):
    """Constrain total cost to optimalCost + slack * |optimalCost|."""
    pyM = esM.pyM
    t0 = time.perf_counter()
    bound = optimalCost + slack * abs(optimalCost)
    utils.output(
        f"Declaring cost constraint: total cost <= {bound:.6g} "
        f"(optimal cost {optimalCost:.6g}, slack {slack:.1%}) ...",
        esM.verboseLogLevel,
        0,
    )
    if pyM.find_component("mgaCostConstraint") is not None:
        pyM.del_component("mgaCostConstraint")
    # abs() keeps the bound correct if the optimum is negative (e.g. export revenues)
    pyM.mgaCostConstraint = pyo.Constraint(expr=costExpr <= bound)
    utils.output(
        f"Cost constraint declared ({time.perf_counter() - t0:.1f} s).",
        esM.verboseLogLevel,
        0,
    )


def _snapshot(esM, **summaryKwargs):
    """Copy the summaries, because every solve overwrites them in esM.

    One summary per modeling class for a single-investment-period model (the common
    case), keyed by investment period name for a model with several investment periods
    (one getOptimizationSummary call only ever returns one period's data).
    """
    summaryKwargs = dict(summaryKwargs)
    summaryKwargs.pop("ip", None)  # investment periods are now handled automatically
    utils.output("  Collecting optimization summaries ...", esM.verboseLogLevel, 0)
    ips = esM.investmentPeriodNames
    if len(ips) == 1:
        return {
            name: esM.getOptimizationSummary(
                name, ip=ips[0], outputLevel=2, **summaryKwargs
            ).copy()
            for name in esM.componentModelingDict
        }
    return {
        ip: {
            name: esM.getOptimizationSummary(
                name, ip=ip, outputLevel=2, **summaryKwargs
            ).copy()
            for name in esM.componentModelingDict
        }
        for ip in ips
    }


def writeExcel(esM, outputDir, fileStem, excelKwargs):
    """Write the current esM results with FINE's writeOptimizationOutputToExcel."""
    t0 = time.perf_counter()
    outputFileName = Path(outputDir) / safeName(fileStem)
    utils.output(
        f"  Writing results to Excel: {outputFileName}.xlsx ...", esM.verboseLogLevel, 0
    )
    writeOptimizationOutputToExcel(
        esM, outputFileName=str(outputFileName), **excelKwargs
    )
    utils.output(
        f"  Excel file written ({time.perf_counter() - t0:.1f} s).",
        esM.verboseLogLevel,
        0,
    )
    return str(outputFileName) + ".xlsx"


def writeNetCDF(
    esM, filePath, groupPrefix, status, cost, mgaObjective, overwriteExisting
):
    """Write the current esM results, plus MGA metadata, into one group of a shared netCDF file.

    Several alternatives (and the cost-optimal solution) can share one file, each under
    its own groupPrefix; the file (and groupPrefix) stays readable with
    fine.IOManagement.xarrayIO.readNetCDFtoEnergySystemModel.
    """
    t0 = time.perf_counter()
    utils.output(
        f"  Writing results to netCDF: {filePath} [{groupPrefix}] ...",
        esM.verboseLogLevel,
        0,
    )
    writeEnergySystemModelToNetCDF(
        esM,
        outputFilePath=str(filePath),
        overwriteExisting=overwriteExisting,
        groupPrefix=groupPrefix,
    )
    # Stamped on the groupPrefix group itself (not "Parameters"), so these MGA-specific
    # attributes aren't swept into esM's generic Parameters attrs on read.
    with NCDataset(filePath, "a") as root:
        grp = root[groupPrefix]
        grp.mgaStatus = status
        grp.mgaCost = cost
        grp.mgaObjective = mgaObjective if mgaObjective is not None else float("nan")
    utils.output(
        f"  netCDF group written ({time.perf_counter() - t0:.1f} s).",
        esM.verboseLogLevel,
        0,
    )
    return str(filePath)


# --------------------------------------------------------------------------- #
# Cost objective bookkeeping
# --------------------------------------------------------------------------- #
def _costExpression(esM):
    """Return FINE's cost expression and whether the model is still in its original state.

    The expression is stored on the Pyomo model the first time, so that repeated
    runMGA calls on the same esM keep using the cost objective even after Obj
    was replaced by an MGA objective.
    """
    pyM = esM.pyM
    stored = getattr(pyM, "_mgaCostExpr", None)
    if stored is None:
        pyM._mgaCostExpr = pyM.Obj.expr
        return pyM._mgaCostExpr, True
    return stored, False


def _restoreCostObjective(esM, costExpr):
    """Remove MGA objective / cost constraint of a previous run and restore the cost objective."""
    pyM = esM.pyM
    if pyM.find_component("mgaCostConstraint") is not None:
        pyM.del_component("mgaCostConstraint")
    if pyM.find_component("Obj") is not None:
        pyM.del_component("Obj")
    pyM.Obj = pyo.Objective(expr=costExpr, sense=pyo.minimize)


def _checkOptimal(esM, label):
    """Raise if the last solve of esM did not reach optimality."""
    status = esM.solverSpecs.get("terminationCondition", "")
    if status != "optimal":
        raise RuntimeError(
            f"{label} did not solve to optimality (status: '{status}'); "
            "MGA alternatives require a valid cost-optimal baseline."
        )
    return status


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def runMGA(
    esM,
    spec,
    summaryKwargs=None,
    save_mga_results_in_excel=False,
    excelOutputDir="mga_results",
    excelFilePrefix="MGA",
    excelKwargs=None,
    save_mga_results_in_netcdf=False,
    netcdfOutputDir="mga_results",
    netcdfFileName="MGA_results.nc",
    optimalCost=None,
    **optimizeKwargs,
):
    """Solve cost-optimal, then each MGA objective in spec["objectives"].

    **Arguments:**

    :param spec: states the parameters required for the MGA optimization.

        ``spec`` has two top-level keys:

        - ``"slack"``: allowed relative cost increase over the cost-optimal
          solution (e.g. ``0.10`` for 10 %). Must be >= 0.
        - ``"objectives"``: a list of MGA objectives (unique ``"name"``values).
          Each entry describes one alternative to generate; to generate several
          alternatives, add several objectives (e.g. with varying weights). Every
          objective is a dictionary with a ``"name"``, a ``"sense"`` (``"min"`` or
          ``"max"``), and a ``"variableSelection"`` that selects which
          variables make up the objective. Three selections are available,
          shown below as examples (a), (b), and (c).

        (a) ``"custom"`` (default) - objective built from explicitly listed
        (component, variable) terms::

            {
                "name": "max_wind",
                "sense": "max",
                "variableSelection": "custom",
                "terms": [
                    {"component": "Wind (onshore)", "variable": "capacity", "weight": 1.0},
                    {
                        "component": "PV",
                        "variable": "operation",
                        "weight": 0.5,
                        "locations": ["region1"],        # optional, default: all
                        "investmentPeriods": [2030],      # optional, default: all
                    },
                ],
            }

        (b) ``"allCapacity"`` - objective built from the capacity variable of
        every component in the model::

            {
                "name": "min_all_capacity",
                "sense": "min",
                "variableSelection": "allCapacity",
                "defaultWeight": 1.0,                      # optional, default: 1.0
                "weights": {                                # optional per-component/-variable overrides
                    "PV": 2.0,
                    "Li-ion": {"capacity": 0.5},
                },
                "excludeComponents": ["Electricity demand"],  # optional
            }

        (c) ``"allCapacityAndOperation"`` - objective built from the capacity
        variable and the operation/charge/discharge variable of every
        component in the model::

            {
                "name": "min_all_cap_and_op",
                "sense": "min",
                "variableSelection": "allCapacityAndOperation",
            }

        Putting it together, a full ``spec`` combining all three examples
        looks like::

            spec = {
                "slack": 0.10,
                "objectives": [
                    {...},  # (a), (b), or (c) as shown above
                    {...},
                    {...},
                ],
            }

        Each ``variable`` must match the modeling class of its ``component``:

        ========== ==============================================
        variable    valid component classes
        ========== ==============================================
        "capacity"  all modeling classes
        "operation" SourceSink, Conversion, Transmission
        "charge"    Storage
        "discharge" Storage
        ========== ==============================================

        E.g. a storage component has no "operation" variable, only "charge"
        and/or "discharge".

    :type spec: dictionary

    :param summaryKwargs: passed to getOptimizationSummary for every investment period
        (e.g. outputLevel is always 2; summaryKwargs could override other keyword
        arguments). ``ip`` is ignored if given, since investment periods are handled
        automatically.

        |br| * the default value is None
    :type summaryKwargs: dictionary

    :param save_mga_results_in_excel: if True, the cost-optimal solution and every MGA
        alternative are written with fn.writeOptimizationOutputToExcel to
        <excelOutputDir>/<excelFilePrefix>_costOptimal.xlsx and
        <excelOutputDir>/<excelFilePrefix>_<objective name>.xlsx. Skipped for an
        alternative whose solve did not reach optimality.

        |br| * the default value is False
    :type save_mga_results_in_excel: boolean

    :param excelOutputDir: defines <excelOutputDir> of the output Excel files

        |br| * the default value is "mga_results"
    :type excelOutputDir: string

    :param excelFilePrefix: defines <excelFilePrefix> of the output Excel files

        |br| * the default value is "MGA"
    :type excelFilePrefix: string

    :param excelKwargs: passed to writeOptimizationOutputToExcel

       |br| * the default value is None (writeOptimizationOutputToExcel's own defaults apply)
    :type excelKwargs: dictionary

    :param save_mga_results_in_netcdf: if True, the cost-optimal solution and every MGA
        alternative are written to one shared netCDF file at
        <netcdfOutputDir>/<netcdfFileName>, one group per solution (named "costOptimal"
        or after the objective's name), readable with
        fine.IOManagement.xarrayIO.readNetCDFtoEnergySystemModel(filePath,
        groupPrefix=<group name>). Each group additionally carries its solver status,
        total cost and MGA objective value as netCDF attributes (mgaStatus, mgaCost,
        mgaObjective). Skipped for an alternative whose solve did not reach optimality.

        |br| * the default value is False
    :type save_mga_results_in_netcdf: boolean

    :param netcdfOutputDir: defines <netcdfOutputDir> of the output netCDF file

        |br| * the default value is "mga_results"
    :type netcdfOutputDir: string

    :param netcdfFileName: defines <netcdfFileName> of the output netCDF file

        |br| * the default value is "MGA_results.nc"
    :type netcdfFileName: string

    :param optimalCost: cost-optimal objective value of exactly this model (e.g. stored after an
        earlier cost-optimal run, or automatically picked up from esM.objectiveValue of a
        model loaded with fine.IOManagement.xarrayIO.readNetCDFtoEnergySystemModel). If
        given (or already known this way), the cost-optimal solve is skipped and this
        value is used for the near-optimal cost constraint;
        results["costOptimal"]["summary"] is then None.

        |br| * the default value is None
    :type optimalCost: float

    :param optimizeKwargs: optimizeKwargs are passed to esM.optimize (solver, timeSeriesAggregation, ...).

       |br| * the default value is {}
    :type optimizeKwargs: dictionary

    """
    tStart = time.perf_counter()
    if spec["slack"] < 0:
        raise ValueError(f"slack must be >= 0, got {spec['slack']}.")
    names = [objSpec["name"] for objSpec in spec["objectives"]]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Objective names must be unique, duplicated: {duplicates}.")

    summaryKwargs = summaryKwargs or {}
    excelKwargs = excelKwargs or {}
    if save_mga_results_in_excel:
        Path(excelOutputDir).mkdir(parents=True, exist_ok=True)
    netcdfPath = Path(netcdfOutputDir) / netcdfFileName
    if save_mga_results_in_netcdf:
        Path(netcdfOutputDir).mkdir(parents=True, exist_ok=True)
    netcdfFileFresh = True  # the first netCDF write of this call may clear a stale file
    optimizeKwargs.pop("declaresOptimizationProblem", None)
    nObj = len(spec["objectives"])

    utils.output("=" * 70, esM.verboseLogLevel, 0)
    utils.output(
        f"MGA run: slack {spec['slack']:.1%}, {nObj} alternative(s)",
        esM.verboseLogLevel,
        0,
    )
    utils.output("=" * 70, esM.verboseLogLevel, 0)

    costExpr = None
    try:
        # 0) model set-up: declare (and solve, unless the optimal cost is already known)
        if esM.pyM is None:
            if optimalCost is None and esM.objectiveValue is not None:
                optimalCost = (
                    esM.objectiveValue
                )  # known from an imported/previous model
            if optimalCost is not None:
                utils.output(
                    "Declaring the optimization problem (optimal cost known, "
                    "cost-optimal solve skipped) ...",
                    esM.verboseLogLevel,
                    0,
                )
                esM.declareOptimizationProblem(
                    timeSeriesAggregation=optimizeKwargs.get(
                        "timeSeriesAggregation", False
                    ),
                    relaxIsBuiltBinary=optimizeKwargs.get("relaxIsBuiltBinary", False),
                    relevanceThreshold=optimizeKwargs.get("relevanceThreshold", None),
                )
            else:
                utils.output(
                    "Declaring and solving the cost-optimal problem ...",
                    esM.verboseLogLevel,
                    0,
                )
                esM.optimize(declaresOptimizationProblem=True, **optimizeKwargs)
                _checkOptimal(esM, "The cost-optimal problem")

        costExpr, firstRun = _costExpression(esM)
        if not firstRun:
            # a previous runMGA call replaced Obj: restore the cost objective
            utils.output(
                "Restoring the cost objective of a previous MGA run ...",
                esM.verboseLogLevel,
                0,
            )
            _restoreCostObjective(esM, costExpr)

        # cost-optimal solution can be reused if esM was optimized and nothing was changed since
        reuseCostOptimal = firstRun and esM.objectiveValue is not None

        # 1) cost-optimal solution
        providedCost = optimalCost
        costStatus = "provided"
        if providedCost is not None:
            utils.output(
                f"Using the provided cost-optimal value {providedCost:.6g} "
                "(cost-optimal solve skipped) ...",
                esM.verboseLogLevel,
                0,
            )
        elif reuseCostOptimal:
            utils.output(
                "Accessing the cost-optimal solution ...", esM.verboseLogLevel, 0
            )
            costStatus = "reused"
        else:
            utils.output("Solving the cost-optimal problem ...", esM.verboseLogLevel, 0)
            esM.optimize(declaresOptimizationProblem=False, **optimizeKwargs)
            costStatus = _checkOptimal(esM, "The cost-optimal problem")
        optimalCost = providedCost if providedCost is not None else pyo.value(costExpr)
        utils.output(
            f"Cost-optimal solution: total cost = {optimalCost:.6g}",
            esM.verboseLogLevel,
            0,
        )
        results = {
            "costOptimal": {
                "cost": optimalCost,
                "status": costStatus,
                "summary": None
                if providedCost is not None
                else _snapshot(esM, **summaryKwargs),
            }
        }
        if providedCost is None:
            if save_mga_results_in_excel:
                results["costOptimal"]["excelFile"] = writeExcel(
                    esM, excelOutputDir, f"{excelFilePrefix}_costOptimal", excelKwargs
                )
            if save_mga_results_in_netcdf:
                results["costOptimal"]["netcdfFile"] = writeNetCDF(
                    esM,
                    netcdfPath,
                    "costOptimal",
                    costStatus,
                    optimalCost,
                    None,
                    netcdfFileFresh,
                )
                netcdfFileFresh = False

        # 2) near-optimal cost constraint
        utils.output(
            "Adding the near-optimal cost constraint ...", esM.verboseLogLevel, 0
        )
        addCostSlackConstraint(esM, costExpr, optimalCost, spec["slack"])

        # 3) + 4) one solve per MGA objective, reusing the declared model
        utils.output("Solving MGA alternatives ...", esM.verboseLogLevel, 0)
        for i, objSpec in enumerate(spec["objectives"], start=1):
            tObj = time.perf_counter()
            utils.output("-" * 70, esM.verboseLogLevel, 0)
            utils.output(
                f"Alternative {i}/{nObj}: '{objSpec['name']}'", esM.verboseLogLevel, 0
            )
            setMGAObjective(esM, objSpec)

            utils.output("  Solving MGA problem ...", esM.verboseLogLevel, 0)
            esM.optimize(declaresOptimizationProblem=False, **optimizeKwargs)
            status = esM.solverSpecs.get("terminationCondition", "")

            if status != "optimal":
                warnings.warn(
                    f"MGA alternative '{objSpec['name']}' did not solve to optimality "
                    f"(status: '{status}'); no results recorded for it."
                )
                results[objSpec["name"]] = {
                    "cost": None,
                    "status": status,
                    "mgaObjective": None,
                    "summary": None,
                }
                continue

            cost = pyo.value(costExpr)
            mgaValue = pyo.value(esM.pyM.Obj)
            utils.output(
                f"  MGA objective value = {mgaValue:.6g}, total cost = {cost:.6g} "
                f"({(cost - optimalCost) / abs(optimalCost):+.2%} vs. cost-optimal)",
                esM.verboseLogLevel,
                0,
            )
            results[objSpec["name"]] = {
                "cost": cost,
                "status": status,
                "mgaObjective": mgaValue,
                "summary": _snapshot(esM, **summaryKwargs),
            }
            if save_mga_results_in_excel:
                results[objSpec["name"]]["excelFile"] = writeExcel(
                    esM,
                    excelOutputDir,
                    f"{excelFilePrefix}_{objSpec['name']}",
                    excelKwargs,
                )
            if save_mga_results_in_netcdf:
                results[objSpec["name"]]["netcdfFile"] = writeNetCDF(
                    esM,
                    netcdfPath,
                    safeName(objSpec["name"]),
                    status,
                    cost,
                    mgaValue,
                    netcdfFileFresh,
                )
                netcdfFileFresh = False
            utils.output(
                f"Alternative '{objSpec['name']}' done ({time.perf_counter() - tObj:.1f} s).",
                esM.verboseLogLevel,
                0,
            )
    finally:
        # Leave esM as esM.optimize() would: cost objective active, no MGA constraint,
        # objectiveValue matching whatever solution is currently loaded in pyM.
        if costExpr is not None:
            _restoreCostObjective(esM, costExpr)
            try:
                esM.objectiveValue = pyo.value(costExpr)
            except Exception:
                esM.objectiveValue = None

    utils.output("=" * 70, esM.verboseLogLevel, 0)
    utils.output(
        f"MGA run finished in {time.perf_counter() - tStart:.1f} s.",
        esM.verboseLogLevel,
        0,
    )
    utils.output("=" * 70, esM.verboseLogLevel, 0)
    return results

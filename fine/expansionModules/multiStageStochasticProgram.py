"""Multi-stage stochastic programming (MSSP) for FINE energy system models via mpi-sppy.

The module wraps FINE: a deterministic ``EnergySystemModel`` is
built with the normal FINE API, one independent copy of it is created per scenario with the
uncertain parameter values substituted, and the resulting pyomo models are handed to
mpi-sppy, which enforces non-anticipativity and solves the program either as an extensive
form (EF) or by progressive hedging (PH).

Uncertainty is described by a **scenario tree** given as a dictionary of nodes. Each node
carries its parent, its conditional probability given that parent, and the realization of
the uncertain parameters at that node. The leaves of the tree are the scenarios; a
scenario's probability is the product of the conditional probabilities along its path.
Because the data lives at the nodes, two scenarios that share a node necessarily share that
node's data, so non-anticipativity cannot be violated by inconsistent inputs.

Example::

    tree = {
        "ROOT": {
            "probability": 1.0,
            "values": {"Demand": {"operationRateFix": demand2020}},
        },
        "ROOT_0": {
            "parent": "ROOT", "probability": 0.7,
            "values": {"Demand": {"operationRateFix": demandHigh2025}},
        },
        "ROOT_1": {
            "parent": "ROOT", "probability": 0.3,
            "values": {"Demand": {"operationRateFix": demandLow2025}},
        },
        "ROOT_0_0": {"parent": "ROOT_0", "probability": 0.6, "values": {...}},
        "ROOT_0_1": {"parent": "ROOT_0", "probability": 0.4, "values": {...}},
        "ROOT_1_0": {"parent": "ROOT_1", "probability": 0.5, "values": {...}},
        "ROOT_1_1": {"parent": "ROOT_1", "probability": 0.5, "values": {...}},
    }

    results = optimizeMultiStageStochastic(esM, tree, solver="gurobi")
    results.objectiveValue
    results.scenarioModels["ROOT_0_0"].getOptimizationSummary("SourceSinkModel", ip=2020)

.. note::
    Only parameters that FINE holds per investment period can be made uncertain. Which
    ones those are is worked out from the components themselves at runtime, so it follows
    FINE rather than being listed here. This automatically excludes the parameters that
    describe what a component *is* (``hasCapacityVariable``, ``locationalEligibility``,
    ``commodity``, ``distances``, ...) as well as data that FINE stores for the whole
    horizon at once (``interestRate``, ``economicLifetime``, ...), which cannot differ
    between scenarios without making scenarios that still share a node disagree about the
    periods before they branch. On top of that the scenarios are compared against each
    other before solving, so a difference that does slip through and changes the model's
    design variables is reported rather than silently mismatched.

.. note::
    mpi-sppy is an optional dependency of FINE. Install it with
    ``pip install mpi-sppy``. Running in parallel additionally requires a working MPI
    runtime and ``mpi4py``; without those, mpi-sppy falls back to serial execution and this
    module works unchanged.

.. note::
    Per-node stage costs are reported as zero (see ``_attachScenarioTree``). This does not
    affect the optimal solution or the enforcement of non-anticipativity. mpi-sppy
    optimizes each scenario's own objective, but it does mean mpi-sppy's stage-cost and
    bound diagnostics are not meaningful. FINE builds its objective as a single aggregated
    expression per component modeling class, so a per-investment-period slice of it is not
    available without reimplementing FINE's cost accounting.
"""

import copy
import inspect
import logging
import warnings

import pandas as pd
import pyomo.environ as pyomo
from pyomo import opt

logger = logging.getLogger(__name__)

ROOT_NODE_NAME = "ROOT"

#: Prefixes under which FINE stores the normalized, per-investment-period form of a
#: constructor argument. Used to work out at runtime which parameters may be uncertain,
#: instead of maintaining a hard-coded list that would drift as FINE changes.
_PER_INVESTMENT_PERIOD_PREFIXES = ("processed", "full")

#: Prefixes of the design variables whose index sets have to agree across scenarios.
#: Operation variables are deliberately excluded: with time series aggregation enabled the
#: scenarios are clustered individually and legitimately end up with different typical
#: periods, which does not affect non-anticipativity because the investment decisions are
#: not time dependent.
_DESIGN_VARIABLE_PREFIXES = ("commis_", "commisBin_", "cap_", "decommis_")


def _requireMpisppy():
    """Import mpi-sppy on demand and return the pieces this module needs.

    :return: tuple of (ExtensiveForm, PH, ScenarioNode)
    :rtype: tuple
    """
    try:
        from mpisppy.opt.ef import ExtensiveForm  # noqa: PLC0415
        from mpisppy.opt.ph import PH  # noqa: PLC0415
        from mpisppy.scenario_tree import ScenarioNode  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "Multi-stage stochastic optimization requires the optional dependency "
            "'mpi-sppy', which could not be imported. Install it with "
            "'pip install mpi-sppy'."
        ) from exc
    return ExtensiveForm, PH, ScenarioNode


def _mpiProcessCount():
    """Return the number of MPI processes this program runs with (1 without MPI).

    :rtype: int
    """
    from mpisppy import MPI  # noqa: PLC0415

    return MPI.COMM_WORLD.Get_size()


class ScenarioTree:
    """A validated multi-stage scenario tree.

    The tree is built from a dictionary of nodes. Every node except the root declares its
    ``parent``; every node declares the conditional ``probability`` of reaching it given
    its parent, and optionally the ``values`` of the uncertain parameters realized at it.

    :param nodes: dictionary mapping node name to a node specification. A node
        specification is a dict with the keys

        * ``parent``: name of the parent node. Omitted (or None) for the root node.
        * ``probability``: conditional probability of this node given its parent. The
          root node's probability is 1.0. The conditional probabilities of all children
          of a node must sum to 1.
        * ``values``: optional, ``{componentName: {parameterName: value}}`` giving the
          realization of the uncertain parameters at this node. The value is either a
          single value (scalar, Series or DataFrame), which is used for every investment
          period of this node's stage, or a dict keyed by investment period name for
          finer control, which must hold exactly the investment periods of this node's
          stage. Stock years are not part of the tree: parameters that FINE also holds
          for the stock years of a component keep the base model's values there, since
          those years lie before the first investment period and are the same in every
          scenario.

    :type nodes: dict
    """

    def __init__(self, nodes):
        if not isinstance(nodes, dict) or not nodes:
            raise TypeError(
                "The scenario tree must be a non-empty dictionary of nodes."
            )

        self.nodes = {}
        for name, spec in nodes.items():
            if not isinstance(name, str):
                raise TypeError(
                    f"Scenario tree node names must be strings, got {name!r}."
                )
            if not isinstance(spec, dict):
                raise TypeError(
                    f"The specification of scenario tree node '{name}' must be a dict."
                )
            unknownKeys = set(spec) - {"parent", "probability", "values"}
            if unknownKeys:
                raise ValueError(
                    f"Unknown keys {sorted(unknownKeys)} in scenario tree node '{name}'. "
                    "Allowed keys are 'parent', 'probability' and 'values'."
                )
            self.nodes[name] = {
                "parent": spec.get("parent"),
                "probability": spec.get("probability", 1.0),
                "values": spec.get("values", {}) or {},
            }

        self._validateStructure()
        self._validateProbabilities()

        self.stageOfNode = self._deriveStages()
        self.stageCount = max(self.stageOfNode.values())
        self._validateUniformDepth()

        self.leafNames = sorted(
            name for name in self.nodes if self.stageOfNode[name] == self.stageCount
        )
        self.nonLeafNames = sorted(
            (name for name in self.nodes if self.stageOfNode[name] < self.stageCount),
            key=lambda name: (self.stageOfNode[name], name),
        )
        self._deriveMpisppyNames()

    def _deriveMpisppyNames(self):
        """Translate the node names into the naming scheme mpi-sppy requires.

        mpi-sppy reconstructs the shape of the tree from the node names alone: the root
        has to be called ``ROOT`` and the children of a node ``X`` have to be called
        ``X_0``, ``X_1``, ... consecutively, because a node counts as a leaf exactly when
        ``X_0`` is not among the node names. Node names are therefore translated rather
        than taken over, which leaves the user free to name nodes meaningfully.

        Sets ``mpisppyNodeName`` (the translation), ``mpisppyNodeNames`` (all translated
        names, leaves included, in the depth-first order mpi-sppy assumes) and
        ``scenarioNames`` (the leaf names in left-to-right tree order, i.e. grouped by branch
        and ordered like their mpi-sppy indices, which is the order in which mpi-sppy assigns scenarios to leaves).
        """
        self.mpisppyNodeName = {}
        self.mpisppyNodeNames = []
        self.scenarioNames = []

        def walk(nodeName, mpisppyName):
            self.mpisppyNodeName[nodeName] = mpisppyName
            self.mpisppyNodeNames.append(mpisppyName)
            children = self.childrenOfNode[nodeName]
            if not children:
                self.scenarioNames.append(nodeName)
            for index, child in enumerate(children):
                walk(child, f"{mpisppyName}_{index}")

        walk(self.rootName, ROOT_NODE_NAME)

    def _validateStructure(self):
        """Check that the nodes form a single tree rooted at exactly one node."""
        roots = [name for name, spec in self.nodes.items() if spec["parent"] is None]
        if len(roots) != 1:
            raise ValueError(
                "The scenario tree must have exactly one root node (a node without a "
                f"'parent' entry), but found {len(roots)}: {sorted(roots)}."
            )
        self.rootName = roots[0]

        for name, spec in self.nodes.items():
            parent = spec["parent"]
            if parent is not None and parent not in self.nodes:
                raise ValueError(
                    f"Scenario tree node '{name}' declares parent '{parent}', which is "
                    "not a node of the tree."
                )

        self.childrenOfNode = {name: [] for name in self.nodes}
        for name, spec in self.nodes.items():
            if spec["parent"] is not None:
                self.childrenOfNode[spec["parent"]].append(name)
        for children in self.childrenOfNode.values():
            children.sort()

        # Walking up from every node must terminate at the root, i.e. no cycles.
        for name in self.nodes:
            seen = set()
            current = name
            while current is not None:
                if current in seen:
                    raise ValueError(
                        f"The scenario tree contains a cycle involving node '{current}'."
                    )
                seen.add(current)
                current = self.nodes[current]["parent"]

    def _validateProbabilities(self):
        """Check that conditional probabilities are valid and that siblings sum to 1."""
        for name, spec in self.nodes.items():
            probability = spec["probability"]
            if not isinstance(probability, (int, float)) or isinstance(
                probability, bool
            ):
                raise TypeError(
                    f"The probability of scenario tree node '{name}' must be a number, "
                    f"got {probability!r}."
                )
            if not 0 <= probability <= 1:
                raise ValueError(
                    f"The conditional probability of scenario tree node '{name}' must "
                    f"lie between 0 and 1, got {probability}."
                )

        if abs(self.nodes[self.rootName]["probability"] - 1.0) > 1e-9:
            raise ValueError(
                f"The root node '{self.rootName}' must have probability 1.0, got "
                f"{self.nodes[self.rootName]['probability']}."
            )

        for name, children in self.childrenOfNode.items():
            if not children:
                continue
            total = sum(self.nodes[child]["probability"] for child in children)
            if abs(total - 1.0) > 1e-9:
                raise ValueError(
                    f"The conditional probabilities of the children of scenario tree "
                    f"node '{name}' must sum to 1, got {total}. Children: "
                    f"{ {child: self.nodes[child]['probability'] for child in children} }."
                )

    def _deriveStages(self):
        """Return the 1-based stage of every node (the root node is stage 1)."""
        stageOfNode = {}

        def stageOf(name):
            if name not in stageOfNode:
                parent = self.nodes[name]["parent"]
                stageOfNode[name] = 1 if parent is None else stageOf(parent) + 1
            return stageOfNode[name]

        for name in self.nodes:
            stageOf(name)
        return stageOfNode

    def _validateUniformDepth(self):
        """Check that all leaves sit at the same stage.

        mpi-sppy expects every scenario to pass through the same number of stages, so
        trees with leaves at different depths are rejected rather than silently producing
        scenarios with inconsistent node lists.
        """
        shallowLeaves = sorted(
            name
            for name in self.nodes
            if not self.childrenOfNode[name]
            and self.stageOfNode[name] < self.stageCount
        )
        if shallowLeaves:
            raise ValueError(
                "All leaves of the scenario tree must be at the same stage "
                f"({self.stageCount}), but these leaves end earlier: {shallowLeaves}. "
                "Extend the tree so that every scenario spans all stages."
            )

    def pathTo(self, nodeName):
        """Return the list of node names from the root down to ``nodeName``, inclusive.

        :param nodeName: name of the node
        :type nodeName: string

        :return: node names ordered from the root to the given node
        :rtype: list of strings
        """
        path = []
        current = nodeName
        while current is not None:
            path.append(current)
            current = self.nodes[current]["parent"]
        return list(reversed(path))

    def probabilityOf(self, nodeName):
        """Return the unconditional probability of reaching a node.

        :param nodeName: name of the node
        :type nodeName: string

        :return: product of the conditional probabilities along the path to the node
        :rtype: float
        """
        probability = 1.0
        for name in self.pathTo(nodeName):
            probability *= self.nodes[name]["probability"]
        return probability

    def describe(self):
        """Return a human readable summary of the tree.

        :return: multi-line description of nodes, stages, probabilities and scenarios
        :rtype: string
        """
        lines = [
            f"Scenario tree with {self.stageCount} stages, "
            f"{len(self.nodes)} nodes and {len(self.leafNames)} scenarios:"
        ]
        for name in sorted(self.nodes, key=lambda n: (self.stageOfNode[n], n)):
            spec = self.nodes[name]
            parent = spec["parent"] if spec["parent"] is not None else "-"
            uncertain = sorted(
                f"{comp}.{param}"
                for comp, params in spec["values"].items()
                for param in params
            )
            lines.append(
                f"  stage {self.stageOfNode[name]:>2}  {name:<20} parent={parent:<20} "
                f"p={spec['probability']:.4f}  values={uncertain}"
            )
        lines.append("Scenarios (leaves) and their probabilities:")
        for leaf in self.leafNames:
            lines.append(f"  {leaf:<20} p={self.probabilityOf(leaf):.6f}")
        return "\n".join(lines)


def _defaultStageInvestmentPeriods(esM, stageCount):
    """Map each tree stage onto one investment period.

    :param esM: energy system model
    :type esM: EnergySystemModel instance

    :param stageCount: number of stages of the scenario tree
    :type stageCount: int

    :return: list with one list of investment period indices per stage
    :rtype: list of lists of int
    """
    if stageCount != esM.numberOfInvestmentPeriods:
        raise ValueError(
            f"The scenario tree has {stageCount} stages but the energy system model has "
            f"{esM.numberOfInvestmentPeriods} investment periods. Either match them, or "
            "pass 'stageInvestmentPeriods' to state explicitly which investment periods "
            "belong to which stage."
        )
    return [[ip] for ip in esM.investmentPeriods]


def _validateStageInvestmentPeriods(esM, stageInvestmentPeriods, stageCount):
    """Check an explicit stage-to-investment-period mapping.

    Stages may cover different numbers of investment periods, but together they must cover
    every investment period of the model exactly once and in ascending order.

    :param esM: energy system model
    :type esM: EnergySystemModel instance

    :param stageInvestmentPeriods: list with one list of investment period indices per stage
    :type stageInvestmentPeriods: list of lists of int

    :param stageCount: number of stages of the scenario tree
    :type stageCount: int

    :return: the validated mapping, as lists of int
    :rtype: list of lists of int
    """
    if len(stageInvestmentPeriods) != stageCount:
        raise ValueError(
            f"'stageInvestmentPeriods' describes {len(stageInvestmentPeriods)} stages "
            f"but the scenario tree has {stageCount} stages."
        )

    validated = []
    seen = []
    for stage, stagePeriods in enumerate(stageInvestmentPeriods):
        periods = (
            [stagePeriods] if isinstance(stagePeriods, int) else list(stagePeriods)
        )
        if not periods:
            raise ValueError(
                f"Stage {stage + 1} of 'stageInvestmentPeriods' is empty. Every stage "
                "must cover at least one investment period."
            )
        for ip in periods:
            if ip not in esM.investmentPeriods:
                raise ValueError(
                    f"Stage {stage + 1} of 'stageInvestmentPeriods' refers to investment "
                    f"period {ip}, which is not one of the model's investment periods "
                    f"{esM.investmentPeriods}."
                )
        validated.append(periods)
        seen.extend(periods)

    if sorted(seen) != list(esM.investmentPeriods):
        raise ValueError(
            "'stageInvestmentPeriods' must cover every investment period of the model "
            f"exactly once. Expected {list(esM.investmentPeriods)}, got {sorted(seen)}."
        )
    if seen != sorted(seen):
        raise ValueError(
            "The investment periods in 'stageInvestmentPeriods' must be in ascending "
            f"order across stages, got {seen}."
        )
    return validated


def _perInvestmentPeriodParameters(esM, component):
    """Return the constructor arguments that FINE stores per investment period.

    Determined at runtime from the component itself rather than from a hard-coded list, so
    that it follows FINE as parameters are added, renamed or removed: a parameter counts as
    a per-investment-period parameter exactly when the component holds a normalized
    counterpart of it (``processedX`` or ``fullX``) that is a dictionary keyed by
    investment period.

    :param esM: energy system model
    :type esM: EnergySystemModel instance

    :param component: the component to inspect
    :type component: Component instance

    :return: names of the constructor arguments that may vary by investment period
    :rtype: set of strings
    """
    investmentPeriods = set(esM.investmentPeriods)
    perInvestmentPeriod = set()
    for parameterName in inspect.signature(type(component)).parameters:
        if parameterName in ("self", "esM"):
            continue
        capitalized = parameterName[:1].upper() + parameterName[1:]
        for prefix in _PER_INVESTMENT_PERIOD_PREFIXES:
            value = getattr(component, f"{prefix}{capitalized}", None)
            if isinstance(value, dict) and set(value) >= investmentPeriods:
                perInvestmentPeriod.add(parameterName)
                break
    return perInvestmentPeriod


def _validateTreeValues(esM, tree, stageInvestmentPeriods):
    """Check that the values in the scenario tree refer to real, uncertain-able parameters.

    Only parameters that FINE stores per investment period may be uncertain, which is
    determined from the component itself by :func:`_perInvestmentPeriodParameters`. This
    rules out the parameters that describe the structure of a component
    (``hasCapacityVariable``, ``locationalEligibility``, ``commodity``, ``distances``, ...)
    without needing to enumerate them, and it also rules out data that FINE holds for the
    whole horizon at once, such as ``interestRate`` or ``economicLifetime``: a single value
    covering every investment period cannot differ between scenarios without making
    scenarios that still share a node disagree about the periods before they branch.

    Also checks completeness: if a component parameter is uncertain, every stage must
    supply a value for it, so that the assembled per-investment-period dictionary covers
    all investment periods of the model. FINE requires per-investment-period parameters to
    be given for every investment period.

    :param esM: energy system model
    :type esM: EnergySystemModel instance

    :param tree: the scenario tree
    :type tree: ScenarioTree instance

    :param stageInvestmentPeriods: stage to investment period mapping
    :type stageInvestmentPeriods: list of lists of int
    """
    uncertainParameters = set()
    for nodeName, spec in tree.nodes.items():
        for compName, parameters in spec["values"].items():
            if compName not in esM.componentNames:
                raise ValueError(
                    f"Scenario tree node '{nodeName}' sets values for component "
                    f"'{compName}', which is not part of the energy system model. "
                    f"Known components: {sorted(esM.componentNames)}."
                )
            if not isinstance(parameters, dict):
                raise TypeError(
                    f"The values of component '{compName}' in scenario tree node "
                    f"'{nodeName}' must be a dict of parameter name to value."
                )
            component = esM.getComponent(compName)
            componentClass = type(component)
            classParameters = set(inspect.signature(componentClass).parameters)
            allowedParameters = _perInvestmentPeriodParameters(esM, component)
            for parameterName in parameters:
                if parameterName not in classParameters:
                    raise ValueError(
                        f"'{parameterName}' (set in scenario tree node '{nodeName}') is "
                        f"not a constructor argument of {componentClass.__name__}, the "
                        f"class of component '{compName}'."
                    )
                if parameterName not in allowedParameters:
                    raise ValueError(
                        f"'{parameterName}' of component '{compName}' (set in scenario "
                        f"tree node '{nodeName}') cannot be uncertain: FINE does not hold "
                        "it per investment period, so it describes either the structure of "
                        "the component or a property of the whole time horizon, and a "
                        "single value cannot differ between scenarios that still share a "
                        "node. Parameters that may be uncertain for this component are: "
                        f"{sorted(allowedParameters)}."
                    )
                uncertainParameters.add((compName, parameterName))
                _validateNodeValueKeys(
                    esM,
                    component,
                    nodeName,
                    parameterName,
                    parameters[parameterName],
                    stageInvestmentPeriods[tree.stageOfNode[nodeName] - 1],
                )

    # Completeness: every uncertain parameter must be set at every node, so that each
    # scenario ends up with a value for every investment period.
    for compName, parameterName in sorted(uncertainParameters):
        for nodeName in sorted(tree.nodes):
            if parameterName not in tree.nodes[nodeName]["values"].get(compName, {}):
                raise ValueError(
                    f"Parameter '{parameterName}' of component '{compName}' is uncertain "
                    f"(it is set in at least one node of the scenario tree) but node "
                    f"'{nodeName}' does not provide a value for it. Every node must "
                    "provide a value for every uncertain parameter, so that each scenario "
                    "has a value for every investment period."
                )


def _stockYearNames(esM, component):
    """Return the stock years of a component as FINE expects them in parameter dicts.

    These are the years of ``processedStockYears``, i.e. without stock that is already
    decommissioned at the start of the model, which FINE drops.

    :param esM: energy system model
    :type esM: EnergySystemModel instance

    :param component: the component to inspect
    :type component: Component instance

    :return: the stock years as calendar years
    :rtype: list of int
    """
    return [
        int(esM.startYear + ip * esM.investmentPeriodInterval)
        for ip in component.processedStockYears
    ]


def _isKeyedByStockYears(component, parameterName):
    """Return whether FINE holds a parameter for the stock years of a component, too.

    Determined from the component itself, like :func:`_perInvestmentPeriodParameters`:
    this is the case exactly when the component has stock and the normalized
    counterpart of the parameter is also keyed by its stock years (the cost parameters
    and ``leadTime``, as capacity commissioned before the first investment period keeps
    being paid for within the time horizon).

    :param component: the component to inspect
    :type component: Component instance

    :param parameterName: name of the constructor argument
    :type parameterName: string

    :return: True if the parameter is held for the stock years
    :rtype: bool
    """
    if not component.processedStockYears:
        return False
    capitalized = parameterName[:1].upper() + parameterName[1:]
    for prefix in _PER_INVESTMENT_PERIOD_PREFIXES:
        value = getattr(component, f"{prefix}{capitalized}", None)
        if isinstance(value, dict):
            return set(value) >= set(component.processedStockYears)
    return False


def _validateNodeValueKeys(
    esM, component, nodeName, parameterName, value, stagePeriods
):
    """Check that a node value given as a dict holds only the periods of the node's stage.

    Entries for the node's own periods are required by :func:`_assembleScenarioValues`.
    Any other key would be ignored silently, so it is rejected here: a period of another
    stage belongs to the node of that stage, a stock year is taken from the base model
    (see :func:`_addStockYearValues`), and anything else is most likely a typo.

    :param esM: energy system model
    :type esM: EnergySystemModel instance

    :param component: the component the value belongs to
    :type component: Component instance

    :param nodeName: name of the node giving the value
    :type nodeName: string

    :param parameterName: name of the parameter
    :type parameterName: string

    :param value: the value given by the node
    :type value: any

    :param stagePeriods: investment periods of the node's stage
    :type stagePeriods: list of int
    """
    if not isinstance(value, dict):
        return
    stagePeriodNames = [esM.investmentPeriodNames[ip] for ip in stagePeriods]
    extraKeys = [key for key in value if key not in stagePeriodNames]
    if not extraKeys:
        return
    stockYears = [key for key in extraKeys if key in _stockYearNames(esM, component)]
    if stockYears:
        raise ValueError(
            f"Node '{nodeName}' provides '{parameterName}' of component "
            f"'{component.name}' for the stock years {stockYears}. Stock years are not "
            "part of the scenario tree: they lie before the first investment period, so "
            "every scenario keeps the value of the base model for them. Remove these "
            "entries, or change the value in the base model."
        )
    raise ValueError(
        f"Node '{nodeName}' provides '{parameterName}' of component "
        f"'{component.name}' for {extraKeys}, which are not investment periods of this "
        f"node's stage. A node provides values for its own stage only, i.e. for "
        f"{stagePeriodNames}."
    )


def _addStockYearValues(esM, scenarioValues):
    """Add the stock years to the assembled values of the parameters that need them.

    FINE holds some per-investment-period parameters for the stock years of a component
    as well (see :func:`_isKeyedByStockYears`) and then requires a dict for them to cover
    the stock years, too. The scenario tree only covers the investment periods, and the
    stock years are history, identical in every scenario, so they are filled in from the
    base model's own value. That value is the raw constructor input: a dict gives its
    entry for the year, anything else applies to every stock year, as FINE applies it.

    ``leadTime`` is the exception: FINE applies a scalar or Series lead time to the
    investment periods only and gives the stock years 0, while it takes the entries of a
    dict literally. The scenario always passes a dict, so copying a raw scalar would make
    existing stock wait for that lead time in every scenario. Its stock years therefore
    get the base model's processed value, i.e. the lead time the base model actually
    uses for them. (The processed values of the cost parameters cannot be handed back
    the same way: for a Transmission they are scaled by distance.)

    Modifies ``scenarioValues`` in place.

    :param esM: the scenario's energy system model, before its scenario values are applied
    :type esM: EnergySystemModel instance

    :param scenarioValues: ``{componentName: {parameterName: {investmentPeriodName: value}}}``
    :type scenarioValues: dict
    """
    for compName, parameters in scenarioValues.items():
        component = esM.getComponent(compName)
        stockYearNames = _stockYearNames(esM, component)
        for parameterName, values in parameters.items():
            if not _isKeyedByStockYears(component, parameterName):
                continue
            if parameterName == "leadTime":
                for stockIp, year in zip(component.processedStockYears, stockYearNames):
                    values[year] = component.processedLeadTime[stockIp]
                continue
            baseValue = getattr(component, parameterName)
            for year in stockYearNames:
                values[year] = (
                    baseValue[year] if isinstance(baseValue, dict) else baseValue
                )


def _assembleScenarioValues(esM, tree, leafName, stageInvestmentPeriods):
    """Collect the parameter values a scenario sees, walking the tree from root to leaf.

    Each node on the path contributes the values for the investment periods of its own
    stage. The result is keyed by investment period *name* (the calendar year), which is
    the form FINE expects for per-investment-period parameters.

    :param esM: energy system model
    :type esM: EnergySystemModel instance

    :param tree: the scenario tree
    :type tree: ScenarioTree instance

    :param leafName: name of the leaf node identifying the scenario
    :type leafName: string

    :param stageInvestmentPeriods: stage to investment period mapping
    :type stageInvestmentPeriods: list of lists of int

    :return: ``{componentName: {parameterName: {investmentPeriodName: value}}}``
    :rtype: dict
    """
    assembled = {}
    for stageIndex, nodeName in enumerate(tree.pathTo(leafName)):
        periods = stageInvestmentPeriods[stageIndex]
        for compName, parameters in tree.nodes[nodeName]["values"].items():
            for parameterName, value in parameters.items():
                target = assembled.setdefault(compName, {}).setdefault(
                    parameterName, {}
                )
                for ip in periods:
                    ipName = esM.investmentPeriodNames[ip]
                    if isinstance(value, dict) and ipName in value:
                        target[ipName] = value[ipName]
                    elif isinstance(value, dict):
                        raise ValueError(
                            f"Node '{nodeName}' provides '{parameterName}' of component "
                            f"'{compName}' as a dict, but it has no entry for investment "
                            f"period '{ipName}', which belongs to this node's stage. "
                            f"Expected entries for {[esM.investmentPeriodNames[p] for p in periods]}."
                        )
                    else:
                        target[ipName] = value
    return assembled


def _componentParameterSnapshot(component):
    """Return the component's constructor arguments as currently stored on it.

    :param component: the component to inspect
    :type component: Component instance

    :return: mapping of constructor argument name to its stored value
    :rtype: dict
    """
    parameters = inspect.signature(type(component)).parameters
    return {
        name: getattr(component, name)
        for name in parameters
        if name not in ("self", "esM") and hasattr(component, name)
    }


def _sortedByLabels(data):
    """Return a pandas object with its index (and columns) sorted, if they can be sorted.

    FINE looks up its parameters by label only, so the order of the rows carries no
    meaning, and FINE does not keep it stable: a parameter given as a scalar is expanded
    in the iteration order of ``esM.locations`` (a set), whereas a parameter given as a
    Series is sorted. Rebuilding a component through ``updateComponent`` therefore
    reorders such parameters without changing them.

    :param data: the pandas object to sort
    :type data: pandas Series or DataFrame

    :return: the sorted copy, or the object unchanged if its labels cannot be ordered
    :rtype: pandas Series or DataFrame
    """
    try:
        data = data.sort_index()
        if isinstance(data, pd.DataFrame):
            data = data.sort_index(axis=1)
    except TypeError:
        pass
    return data


def _valuesEqual(left, right):  # noqa: PLR0911
    """Compare two parameter values, handling pandas objects and None.

    Pandas objects are compared independently of the order of their labels, see
    :func:`_sortedByLabels`.

    :return: True if the two values are considered equal
    :rtype: bool
    """
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (pd.DataFrame, pd.Series)) or isinstance(
        right, (pd.DataFrame, pd.Series)
    ):
        if type(left) is not type(right):
            return False
        return _sortedByLabels(left).equals(_sortedByLabels(right))
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return False
        return all(_valuesEqual(left[key], right[key]) for key in left)
    try:
        return bool(left == right)
    except ValueError:
        # Ambiguous truth value of an array-like comparison.
        return False


def _applyScenarioValues(esM, scenarioValues):
    """Replace the uncertain parameter values of a scenario's energy system model.

    Uses :meth:`EnergySystemModel.updateComponent`, which rebuilds the affected component
    through its constructor. All of FINE's input checks therefore run again and all
    derived quantities (``processed*`` attributes, capital charge factors, lifetimes in
    investment period units) are recomputed for the new values.

    :param esM: the scenario's own energy system model, modified in place
    :type esM: EnergySystemModel instance

    :param scenarioValues: ``{componentName: {parameterName: value}}`` for this scenario
    :type scenarioValues: dict
    """
    for compName in sorted(scenarioValues):
        parameters = scenarioValues[compName]
        before = _componentParameterSnapshot(esM.getComponent(compName))

        with warnings.catch_warnings():
            # updateComponent re-adds the component under the same name, which FINE
            # reports as an overwrite. That is exactly what is intended here.
            warnings.filterwarnings(
                "ignore", message=".*Data will be overwritten.*", category=UserWarning
            )
            esM.updateComponent(compName, dict(parameters))

        after = _componentParameterSnapshot(esM.getComponent(compName))

        # updateComponent rebuilds the component from the constructor arguments it can
        # find as attributes. A constructor argument that a subclass does not expose is
        # silently replaced by its default (this was a real defect for
        # LinearOptimalPowerFlow, fixed in commit 3a8b92be). Fail loudly if that happens
        # rather than silently optimizing a different model than the user described.
        lost = sorted(
            name
            for name in set(before) | set(after)
            if name not in parameters
            and not _valuesEqual(before.get(name), after.get(name))
        )
        if lost:
            raise RuntimeError(
                f"Updating component '{compName}' unintentionally changed the "
                f"parameters {lost}. This happens when a constructor argument of "
                f"{type(esM.getComponent(compName)).__name__} is not stored under the "
                "same name on the component, so 'EnergySystemModel.updateComponent' "
                "cannot carry it over. Please report this as a FINE bug."
            )


def buildScenarioEnergySystemModel(
    baseModel,
    tree,
    leafName,
    stageInvestmentPeriods,
    timeSeriesAggregation=False,
    temporalAggregationSpecs=None,
):
    """Create the energy system model of a single scenario.

    The base model is copied, the scenario's uncertain parameter values are substituted,
    and only afterwards is the pyomo model declared.

    :param baseModel: the deterministic energy system model to derive the scenario from
    :type baseModel: EnergySystemModel instance

    :param tree: the scenario tree
    :type tree: ScenarioTree instance

    :param leafName: name of the leaf node identifying the scenario
    :type leafName: string

    :param stageInvestmentPeriods: stage to investment period mapping
    :type stageInvestmentPeriods: list of lists of int

    **Default arguments:**

    :param timeSeriesAggregation: whether the scenario should be temporally aggregated
        before the optimization problem is declared. The aggregation runs per scenario and
        after the scenario values have been substituted, because adding or updating a
        component invalidates any existing clustering.
        |br| * the default value is False
    :type timeSeriesAggregation: boolean

    :param temporalAggregationSpecs: keyword arguments passed on to
        ``EnergySystemModel.aggregateTemporally`` when ``timeSeriesAggregation`` is True
        |br| * the default value is None
    :type temporalAggregationSpecs: dict or None

    :return: the scenario's energy system model, with its pyomo model declared
    :rtype: EnergySystemModel instance
    """
    # Do not drag an already declared pyomo model into the copy. The attribute is restored
    # on the original immediately afterwards.
    originalPyM = baseModel.pyM
    baseModel.pyM = None
    try:
        scenarioModel = copy.deepcopy(baseModel)
    finally:
        baseModel.pyM = originalPyM

    scenarioValues = _assembleScenarioValues(
        scenarioModel, tree, leafName, stageInvestmentPeriods
    )
    _addStockYearValues(scenarioModel, scenarioValues)
    _applyScenarioValues(scenarioModel, scenarioValues)

    if timeSeriesAggregation:
        scenarioModel.aggregateTemporally(**(temporalAggregationSpecs or {}))
    else:
        # EnergySystemModel.optimize sets this before declaring the problem, and the
        # result processing relies on it. This module declares the problem itself, so it
        # has to do the same.
        scenarioModel.segmentation = False

    scenarioModel.declareOptimizationProblem(
        timeSeriesAggregation=timeSeriesAggregation
    )
    return scenarioModel


def _nonAnticipativeVariables(
    esM, investmentPeriods, includeIsBuiltBinaryVariables=True
):
    """Collect the investment decision variables of the given investment periods.

    The commissioning variables ``commis_<abbrvName>[loc, comp, ip]`` are the decisions
    that have to be identical across scenarios that cannot yet be told apart. Where a
    component uses a binary is-built decision, ``commisBin_<abbrvName>`` is an independent
    decision as well and is included too. The decommissioning variables are *not*
    included: FINE ties them to the commissioning variables by an equality constraint, so
    they inherit non-anticipativity automatically.

    The variables are returned in a deterministic order (modeling class, then component,
    then location, then investment period) because mpi-sppy matches them positionally
    across scenarios.

    :param esM: the scenario's energy system model with a declared pyomo model
    :type esM: EnergySystemModel instance

    :param investmentPeriods: investment periods belonging to the node
    :type investmentPeriods: iterable of int

    :param includeIsBuiltBinaryVariables: whether binary is-built decisions are treated as
        non-anticipative as well
        |br| * the default value is True
    :type includeIsBuiltBinaryVariables: boolean

    :return: the pyomo variable data objects of this node
    :rtype: list
    """
    pyM = esM.pyM
    periods = set(investmentPeriods)
    variables = []

    variableNames = ["commis_"]
    if includeIsBuiltBinaryVariables:
        variableNames.append("commisBin_")

    for modelingClassName in sorted(esM.componentModelingDict):
        abbrvName = esM.componentModelingDict[modelingClassName].abbrvName
        for prefix in variableNames:
            variable = getattr(pyM, prefix + abbrvName, None)
            if variable is None:
                continue
            for key in sorted(variable):
                # Negative investment periods hold the historical stock, which is fixed
                # input data rather than a decision.
                if key[2] in periods:
                    variables.append(variable[key])
    return variables


#: What optimizeMultiStageStochastic does when progressive hedging has not converged.
_ON_NON_CONVERGENCE_OPTIONS = ("raise", "warn")


class ProgressiveHedgingNotConvergedError(RuntimeError):
    """Progressive hedging stopped before its scenarios agreed.

    The decisions that have to be equal in all scenarios are therefore not.
    """


def _progressiveHedgingConvergence(solverObject, convergenceMetric, tolerance):
    """Assess whether a progressive hedging run has converged.

    mpi-sppy stops when its convergence metric, the mean absolute deviation of the
    non-anticipative variables from their probability-weighted average (xbar), drops below
    ``convthresh``, but also when the iteration or time limit is reached, which it only
    logs. Being a mean, the metric can also hide a single large deviation. The run counts
    as converged only if it stopped at the threshold and no non-anticipative variable of
    any scenario deviates from xbar by more than ``tolerance`` (absolute, and relative to
    xbar for values above 1). The largest deviation is taken over all processes, so every
    process reaches the same verdict.

    :param solverObject: the mpi-sppy PH object after ``ph_main()``
    :type solverObject: mpisppy.opt.ph.PH instance

    :param convergenceMetric: the metric returned by ``ph_main()``
    :type convergenceMetric: float or None

    :param tolerance: largest accepted deviation of a non-anticipative variable from xbar
    :type tolerance: positive float

    :return: ``converged``, ``stopReason`` ("threshold", "iterationLimit" or "timeLimit"),
        ``iterations``, ``convergenceMetric``, ``convergenceThreshold``, ``maxDeviation``
        (absolute) and ``maxRelativeDeviation``
    :rtype: dict
    """
    from mpisppy import MPI  # noqa: PLC0415

    threshold = solverObject.options["convthresh"]
    iterations = solverObject._PHIter
    if convergenceMetric is not None and convergenceMetric < threshold:
        stopReason = "threshold"
    elif iterations >= int(solverObject.options["PHIterLimit"]):
        stopReason = "iterationLimit"
    else:
        stopReason = "timeLimit"

    # A PH iteration computes xbar before its solves, so after stopping at the iteration
    # limit xbar still belongs to the previous iterate. Recompute it from the solution that
    # is returned (a collective call, made by every process).
    solverObject.Compute_Xbar()
    maxDeviation = maxRelativeDeviation = 0.0
    for scenario in solverObject.local_scenarios.values():
        for index, variable in scenario._mpisppy_data.nonant_indices.items():
            if variable.value is None:
                continue
            xbar = pyomo.value(scenario._mpisppy_model.xbars[index])
            deviation = abs(variable.value - xbar)
            maxDeviation = max(maxDeviation, deviation)
            maxRelativeDeviation = max(
                maxRelativeDeviation, deviation / max(1.0, abs(xbar))
            )
    maxDeviation = float(solverObject.mpicomm.allreduce(maxDeviation, op=MPI.MAX))
    maxRelativeDeviation = float(
        solverObject.mpicomm.allreduce(maxRelativeDeviation, op=MPI.MAX)
    )

    return {
        "converged": bool(
            stopReason == "threshold" and maxRelativeDeviation <= tolerance
        ),
        "stopReason": stopReason,
        "iterations": int(iterations),
        "convergenceMetric": (
            None if convergenceMetric is None else float(convergenceMetric)
        ),
        "convergenceThreshold": float(threshold),
        "maxDeviation": maxDeviation,
        "maxRelativeDeviation": maxRelativeDeviation,
    }


def _reportNonConvergence(convergence, tolerance, onNonConvergence):
    """Raise or warn if progressive hedging has not converged.

    :param convergence: the result of :func:`_progressiveHedgingConvergence`
    :type convergence: dict

    :param tolerance: the accepted deviation from xbar the verdict was taken with
    :type tolerance: positive float

    :param onNonConvergence: "raise" or "warn"
    :type onNonConvergence: string

    :raises ProgressiveHedgingNotConvergedError: if ``onNonConvergence`` is "raise"
    """
    if convergence["converged"]:
        return
    stoppedBy = {
        "threshold": "the convergence threshold",
        "iterationLimit": "the iteration limit (PHIterLimit)",
        "timeLimit": "the time limit",
    }[convergence["stopReason"]]
    metric = convergence["convergenceMetric"]
    message = (
        f"Progressive hedging did not converge: it stopped at {stoppedBy} after "
        f"{convergence['iterations']} iterations with convergence metric "
        f"{'none' if metric is None else f'{metric:.3g}'} (threshold "
        f"{convergence['convergenceThreshold']:.3g}, in the model's own units), and a "
        "non-anticipative decision deviates from the scenarios' average by up to "
        f"{convergence['maxDeviation']:.3g} ({convergence['maxRelativeDeviation']:.3g} "
        f"relative; accepted: {tolerance:.3g}). The scenarios therefore disagree on "
        "decisions that have to be equal in all of them. Increase PHIterLimit or the time "
        "limit, fit defaultPHrho to the model's cost scale, or use method='ef'."
    )
    if onNonConvergence == "raise":
        raise ProgressiveHedgingNotConvergedError(
            message + " Pass onNonConvergence='warn' to get the results anyway."
        )
    warnings.warn(message)


def _checkSolverStatus(solverResults):
    """Raise a readable error if the extensive form was not solved to optimality.

    Without this, an infeasible scenario only surfaces much later as a pyomo error about
    uninitialized variables, which says nothing about what went wrong.

    :param solverResults: the results object returned by the solver
    :type solverResults: pyomo SolverResults instance or None

    :raises RuntimeError: if the extensive form is infeasible or unbounded

    :return: the solver's termination condition, e.g. "optimal", or None if the solver
        reported none
    :rtype: string or None
    """
    if solverResults is None or not hasattr(solverResults, "solver"):
        return None
    terminationCondition = solverResults.solver.termination_condition
    if terminationCondition == opt.TerminationCondition.optimal:
        return str(terminationCondition)
    if terminationCondition in (
        opt.TerminationCondition.infeasible,
        opt.TerminationCondition.infeasibleOrUnbounded,
        opt.TerminationCondition.unbounded,
    ):
        raise RuntimeError(
            f"The extensive form is {terminationCondition}. Every scenario has to be "
            "solvable on its own, so check whether the parameter values of one of the "
            "scenarios make the system infeasible, for instance a scenario whose demand "
            "cannot be met, or whose capacity limits are too tight."
        )
    warnings.warn(
        "The extensive form was not solved to optimality "
        f"(termination condition: {terminationCondition}). The results are those of the "
        "best solution found so far."
    )
    return str(terminationCondition)


def _designVariableSignature(esM):
    """Describe the design variable index sets of a scenario.

    mpi-sppy matches the non-anticipative variables of two scenarios by their position in
    the node's variable list, so the scenarios have to agree on which design variables
    exist and in which order they are collected. This signature captures exactly that, and
    is compared across scenarios by :func:`_verifyStructuralConsistency`.

    :param esM: a scenario's energy system model with a declared pyomo model
    :type esM: EnergySystemModel instance

    :return: for every modeling class and design variable, the ordered index keys
    :rtype: tuple
    """
    signature = []
    for modelingClassName in sorted(esM.componentModelingDict):
        abbrvName = esM.componentModelingDict[modelingClassName].abbrvName
        for prefix in _DESIGN_VARIABLE_PREFIXES:
            variable = getattr(esM.pyM, prefix + abbrvName, None)
            if variable is None:
                continue
            signature.append((modelingClassName, prefix, tuple(sorted(variable))))
    return tuple(signature)


def _verifyStructuralConsistency(scenarioModels):
    """Check that all scenarios describe the same system, differing only in data.

    This is what actually guarantees that mpi-sppy's positional matching of the
    non-anticipative variables is meaningful. It compares the scenarios themselves rather
    than reasoning about which input parameters might have changed the structure, so it
    also covers parameters that :data:`STRUCTURAL_PARAMETERS` does not list, including
    ones added to FINE after this module was written.

    :param scenarioModels: mapping of scenario name to the scenario's energy system model
    :type scenarioModels: dict

    :raises ValueError: if two scenarios differ in their design variable index sets
    """
    reference = None
    referenceName = None
    for scenarioName in sorted(scenarioModels):
        signature = _designVariableSignature(scenarioModels[scenarioName])
        if reference is None:
            reference, referenceName = signature, scenarioName
            continue
        if signature == reference:
            continue

        # Report the first difference concretely rather than dumping both signatures.
        referenceEntries = {(entry[0], entry[1]): entry[2] for entry in reference}
        scenarioEntries = {(entry[0], entry[1]): entry[2] for entry in signature}
        details = []
        for key in sorted(set(referenceEntries) | set(scenarioEntries)):
            expected = set(referenceEntries.get(key, ()))
            actual = set(scenarioEntries.get(key, ()))
            missing = sorted(expected - actual)[:3]
            added = sorted(actual - expected)[:3]
            if missing or added:
                details.append(
                    f"{key[1]}{key[0]}: missing {missing}, unexpected {added}"
                )
        raise ValueError(
            f"Scenarios '{referenceName}' and '{scenarioName}' do not describe the same "
            "system: their design variables differ. Scenarios may only differ in the "
            "values of their parameters, because mpi-sppy matches the non-anticipative "
            "variables of the scenarios by position. Differences found: "
            + "; ".join(details)
        )


def _attachScenarioTree(
    esM,
    tree,
    leafName,
    stageInvestmentPeriods,
    includeIsBuiltBinaryVariables=True,
):
    """Attach the mpi-sppy scenario tree information to a scenario's pyomo model.

    One :class:mpisppy.scenario_tree.ScenarioNode is created for every non-leaf node on
    the scenario's path. A leaf belongs to a single scenario, so the investment decisions
    of the last stage need no non-anticipativity constraint, and mpi-sppy accordingly
    expects no ScenarioNode for the leaves. The leaf names still appear in all_nodenames,
    from which mpi-sppy reconstructs the shape of the tree.

    The per-node cost expression is set to zero. mpi-sppy uses it for stage-cost
    bookkeeping and bound reporting only -- what it actually optimizes is each scenario's
    own objective -- so the optimal solution and the non-anticipativity constraints are
    unaffected, but stage-wise cost diagnostics are not meaningful. FINE aggregates its
    objective into a single expression per component modeling class, so a per-stage slice
    of it is not available without reimplementing FINE's cost accounting.

    :param esM: the scenario's energy system model with a declared pyomo model
    :type esM: EnergySystemModel instance

    :param tree: the scenario tree
    :type tree: ScenarioTree instance

    :param leafName: name of the leaf node identifying the scenario
    :type leafName: string

    :param stageInvestmentPeriods: stage to investment period mapping
    :type stageInvestmentPeriods: list of lists of int

    :param includeIsBuiltBinaryVariables: whether binary is-built decisions are treated as
        non-anticipative as well
        |br| * the default value is True
    :type includeIsBuiltBinaryVariables: boolean
    """
    _, _, ScenarioNode = _requireMpisppy()

    pyM = esM.pyM
    path = tree.pathTo(leafName)
    nodeList = []

    for stageIndex, nodeName in enumerate(path[:-1]):
        variables = _nonAnticipativeVariables(
            esM,
            stageInvestmentPeriods[stageIndex],
            includeIsBuiltBinaryVariables=includeIsBuiltBinaryVariables,
        )

        costExpressionName = f"_msspStageCost_{tree.mpisppyNodeName[nodeName]}"
        if not hasattr(pyM, costExpressionName):
            setattr(pyM, costExpressionName, pyomo.Expression(expr=0.0))

        parentName = tree.nodes[nodeName]["parent"]
        nodeList.append(
            ScenarioNode(
                name=tree.mpisppyNodeName[nodeName],
                cond_prob=tree.nodes[nodeName]["probability"],
                stage=stageIndex + 1,
                cost_expression=getattr(pyM, costExpressionName),
                nonant_list=variables,
                scen_model=pyM,
                parent_name=(
                    None if parentName is None else tree.mpisppyNodeName[parentName]
                ),
            )
        )

    pyM._mpisppy_node_list = nodeList
    pyM._mpisppy_probability = tree.probabilityOf(leafName)


def scenario_creator(scenario_name, **kwargs):
    """Build one scenario, in the form mpi-sppy expects.

    This is the callback handed to mpi-sppy. It is a module level function so that it can
    be pickled and sent to worker processes when running under MPI.

    :param scenario_name: name of the leaf node identifying the scenario
    :type scenario_name: string

    **Keyword arguments** (passed through by ``scenario_creator_kwargs``):

    :param baseModel: the deterministic energy system model
    :type baseModel: EnergySystemModel instance

    :param tree: the scenario tree
    :type tree: ScenarioTree instance

    :param stageInvestmentPeriods: stage to investment period mapping
    :type stageInvestmentPeriods: list of lists of int

    :param includeIsBuiltBinaryVariables: whether binary is-built decisions are
        non-anticipative as well
    :type includeIsBuiltBinaryVariables: boolean

    :param timeSeriesAggregation: whether to temporally aggregate each scenario
    :type timeSeriesAggregation: boolean

    :param temporalAggregationSpecs: keyword arguments for ``aggregateTemporally``
    :type temporalAggregationSpecs: dict or None

    :return: the scenario's pyomo model, carrying the scenario tree information and a
        reference to its energy system model in the attribute ``_fineEsM``
    :rtype: pyomo ConcreteModel
    """
    baseModel = kwargs["baseModel"]
    tree = kwargs["tree"]
    stageInvestmentPeriods = kwargs["stageInvestmentPeriods"]
    includeIsBuiltBinaryVariables = kwargs.get("includeIsBuiltBinaryVariables", True)
    timeSeriesAggregation = kwargs.get("timeSeriesAggregation", False)
    temporalAggregationSpecs = kwargs.get("temporalAggregationSpecs")

    logger.debug("Building scenario %s", scenario_name)

    esM = buildScenarioEnergySystemModel(
        baseModel,
        tree,
        scenario_name,
        stageInvestmentPeriods,
        timeSeriesAggregation=timeSeriesAggregation,
        temporalAggregationSpecs=temporalAggregationSpecs,
    )
    _attachScenarioTree(
        esM,
        tree,
        scenario_name,
        stageInvestmentPeriods,
        includeIsBuiltBinaryVariables=includeIsBuiltBinaryVariables,
    )

    # Keep the energy system model alive next to its pyomo model so that FINE's regular
    # result processing can run on it once mpi-sppy has populated the variable values.
    esM.pyM._fineEsM = esM
    return esM.pyM


def _processScenarioResults(esM):
    """Run FINE's regular result processing on a solved scenario.

    Mirrors the post-processing loop of ``EnergySystemModel.optimize``, which only reads
    the values of the already solved pyomo variables and is therefore independent of how
    the model was solved.

    :param esM: the scenario's energy system model, with values loaded into its pyomo model
    :type esM: EnergySystemModel instance
    """
    for mdl in esM.componentModelingDict.values():
        if not isinstance(mdl._capacityVariablesOptimum, dict):
            mdl._capacityVariablesOptimum = {}
        mdl.extractRawResults(esM, esM.pyM)
        mdl.deriveEconomics(esM, esM.pyM)
        mdl.buildOptimizationSummary(esM)
        mdl._convertOptimalValueNames(esM)
    esM.objectiveValue = esM.pyM.Obj()


class StochasticOptimizationResults:
    """Container for the outcome of a multi-stage stochastic optimization.

    :param tree: the scenario tree that was solved
    :type tree: ScenarioTree instance

    :param solverObject: the mpi-sppy object that carried out the solve, i.e. an
        ``ExtensiveForm`` or a ``PH`` instance. Use it to reach mpi-sppy's own diagnostics.
    :type solverObject: object

    :param scenarioModels: mapping of scenario name to the scenario's energy system model,
        for the scenarios held by this process. Each of them carries FINE's regular
        results, so ``getOptimizationSummary`` and the plotting functions work as usual.
    :type scenarioModels: dict

    :param objectiveValue: the optimal value of the stochastic program, i.e. the expected
        net present value over all scenarios
    :type objectiveValue: float or None

    :param stageInvestmentPeriods: the validated stage to investment period mapping the
        program was solved with
    :type stageInvestmentPeriods: list of lists of int

    :param includeIsBuiltBinaryVariables: whether the binary is-built decisions were
        non-anticipative as well
        |br| * the default value is True
    :type includeIsBuiltBinaryVariables: boolean

    :param convergence: how the solve ended. For progressive hedging: ``converged``,
        ``stopReason`` ("threshold", "iterationLimit" or "timeLimit"), ``iterations``,
        ``convergenceMetric`` and ``convergenceThreshold`` (mpi-sppy's mean absolute
        deviation from xbar and its threshold, in the model's units), ``maxDeviation`` and
        ``maxRelativeDeviation`` (the largest deviation of a non-anticipative variable from
        xbar, over all scenarios). For the extensive form ``converged`` is True,
        ``stopReason`` is "extensiveForm" and ``terminationCondition`` is the solver's
        termination condition ("optimal", or e.g. "maxTimeLimit" for a solve that ended
        with a feasible but not provably optimal solution, which also warns).
        |br| * the default value is None
    :type convergence: dict or None
    """

    def __init__(
        self,
        tree,
        solverObject,
        scenarioModels,
        objectiveValue,
        stageInvestmentPeriods,
        includeIsBuiltBinaryVariables=True,
        convergence=None,
    ):
        self.tree = tree
        self.solverObject = solverObject
        self.scenarioModels = scenarioModels
        self.objectiveValue = objectiveValue
        self.stageInvestmentPeriods = stageInvestmentPeriods
        self.includeIsBuiltBinaryVariables = includeIsBuiltBinaryVariables
        self.convergence = convergence

    @property
    def converged(self):
        """Whether the scenarios agree on their non-anticipative decisions: always True for
        the extensive form, for progressive hedging see ``convergence``. None if unknown.
        """
        return None if self.convergence is None else self.convergence["converged"]

    def firstStageDecisions(self, isBuiltDecisions=False, tolerance=1e-5):
        """Return the decisions of the first stage, which are equal in all scenarios.

        Covers every investment period of the first stage. The values are read from the
        first scenario held by this process. Non-anticipativity makes them equal in all
        scenarios, but only up to the solver's tolerances, and for progressive hedging
        only once it has converged; a warning is issued if the scenarios held by this
        process differ by more than ``tolerance``.

        **Default arguments:**

        :param isBuiltDecisions: return the binary is-built decisions (``commisBin_``) of
            components with ``hasIsBuiltBinaryVariable=True`` instead of the commissioned
            capacities (``commis_``). Only available if the program was solved with
            ``includeIsBuiltBinaryVariables=True``.
            |br| * the default value is False
        :type isBuiltDecisions: boolean

        :param tolerance: largest difference between the scenarios that is accepted
            without a warning, absolute, and relative to the value for values above 1
            |br| * the default value is 1e-5
        :type tolerance: positive float

        :return: mapping of ``(modelingClass, componentName, location, investmentPeriod)``
            to the commissioned capacity, or to the is-built decision
        :rtype: dict
        """
        if isBuiltDecisions and not self.includeIsBuiltBinaryVariables:
            raise ValueError(
                "The is-built decisions were not non-anticipative in this program "
                "(includeIsBuiltBinaryVariables=False), so they can differ between the "
                "scenarios and have no first-stage value."
            )
        if not self.scenarioModels:
            return {}
        prefix = "commisBin_" if isBuiltDecisions else "commis_"
        firstStagePeriods = set(self.stageInvestmentPeriods[0])

        def decisionsOf(esM):
            decisions = {}
            for modelingClassName in sorted(esM.componentModelingDict):
                mdl = esM.componentModelingDict[modelingClassName]
                variable = getattr(esM.pyM, prefix + mdl.abbrvName, None)
                if variable is None:
                    continue
                for key in sorted(variable):
                    loc, compName, ip = key
                    if ip in firstStagePeriods:
                        decisions[(modelingClassName, compName, loc, ip)] = variable[
                            key
                        ].value
            return decisions

        scenarioNames = list(self.scenarioModels)
        decisions = decisionsOf(self.scenarioModels[scenarioNames[0]])
        for scenarioName in scenarioNames[1:]:
            other = decisionsOf(self.scenarioModels[scenarioName])
            deviations = {}
            for key, value in decisions.items():
                if value is None or other[key] is None:
                    continue
                deviation = abs(other[key] - value)
                if deviation > tolerance * max(1.0, abs(value)):
                    deviations[key] = deviation
            if deviations:
                worst = max(deviations, key=deviations.get)
                warnings.warn(
                    f"The first-stage decisions of scenarios '{scenarioNames[0]}' and "
                    f"'{scenarioName}' differ in {len(deviations)} variables, by up to "
                    f"{deviations[worst]:.3g} for {worst}. The values of "
                    f"'{scenarioNames[0]}' are returned. With progressive hedging this "
                    "means it has not converged."
                )
                break
        return decisions


def optimizeMultiStageStochastic(
    baseModel,
    tree,
    stageInvestmentPeriods=None,
    method="ef",
    solver="gurobi",
    solverOptions=None,
    mpisppyOptions=None,
    includeIsBuiltBinaryVariables=True,
    timeSeriesAggregation=False,
    temporalAggregationSpecs=None,
    processResults=True,
    onNonConvergence="raise",
    nonanticipativityTolerance=1e-3,
):
    """Solve an energy system model as a multi-stage stochastic program.

    The deterministic model given as ``baseModel`` describes the structure of the system
    and holds the values of all parameters that are certain. The scenario ``tree``
    describes the uncertain ones: which parameters vary, what values they take at each
    node, and with which probability. One independent copy of the base model is built per
    scenario with those values substituted, and mpi-sppy enforces that decisions which are
    taken before the scenarios can be told apart are identical across them.

    **Required arguments:**

    :param baseModel: the deterministic energy system model. It is not modified. Its own
        parameter values for the uncertain parameters are irrelevant: every scenario
        overwrites them, and the scenario tree is validated to make sure of that.
    :type baseModel: EnergySystemModel instance

    :param tree: the scenario tree, either as a dictionary of nodes (see
        :class:`ScenarioTree`) or as an already built ``ScenarioTree``
    :type tree: dict or ScenarioTree instance

    **Default arguments:**

    :param stageInvestmentPeriods: which investment periods belong to which stage, as one
        list of investment period indices per stage, for instance ``[[0, 1], [2], [3, 4]]``.
        Stages may cover different numbers of investment periods, but together they have to
        cover every investment period exactly once and in ascending order. If not given,
        every stage corresponds to exactly one investment period, which requires the tree
        to have as many stages as the model has investment periods.
        |br| * the default value is None
    :type stageInvestmentPeriods: list of lists of int, or None

    :param method: how to solve the program.

        (a) 'ef': build the extensive form, i.e. one large deterministic equivalent, and
            solve it directly. Exact, and the right choice for small trees. It runs in a
            single process and is refused under MPI with several processes, where mpi-sppy
            would give each process an extensive form of only its own scenarios.
        (b) 'ph': progressive hedging, which decomposes the program into one problem per
            scenario and iterates. Approximate up to the convergence threshold, but it
            parallelizes across scenarios and scales to trees for which the extensive form
            is too large.

        |br| * the default value is 'ef'
    :type method: string

    :param solver: the solver used for the scenario subproblems or for the extensive form
        |br| * the default value is 'gurobi'
    :type solver: string

    :param solverOptions: solver options, passed on to mpi-sppy
        |br| * the default value is None
    :type solverOptions: dict or None

    :param mpisppyOptions: additional options handed to the mpi-sppy solver object. For
        progressive hedging the defaults are ``PHIterLimit=50``, ``defaultPHrho=1.0`` and
        ``convthresh=1e-4``; anything given here overrides them. ``convthresh`` bounds the
        mean absolute deviation of the non-anticipative variables from their average, in the
        model's own units (capacity units, and 0/1 for is-built decisions), so like
        ``defaultPHrho`` it has to fit the model's scale.
        |br| * the default value is None
    :type mpisppyOptions: dict or None

    :param includeIsBuiltBinaryVariables: whether the binary is-built decisions of
        components with ``hasIsBuiltBinaryVariable=True`` are non-anticipative as well.
        Leave this at True unless you deliberately want those decisions to differ between
        scenarios that cannot yet be told apart.
        |br| * the default value is True
    :type includeIsBuiltBinaryVariables: boolean

    :param timeSeriesAggregation: whether each scenario should be temporally aggregated
        before its optimization problem is declared. The aggregation necessarily happens
        per scenario and after the scenario values are substituted, so scenarios with
        different time series get different typical periods. This does not affect
        non-anticipativity, which only concerns the investment decisions, but it does mean
        the scenarios use slightly different operational approximations.
        |br| * the default value is False
    :type timeSeriesAggregation: boolean

    :param temporalAggregationSpecs: keyword arguments for
        ``EnergySystemModel.aggregateTemporally``, used when ``timeSeriesAggregation`` is
        True
        |br| * the default value is None
    :type temporalAggregationSpecs: dict or None

    :param processResults: whether FINE's regular result processing should run on every
        scenario after the solve, so that ``getOptimizationSummary`` and the plotting
        functions work on the scenario models
        |br| * the default value is True
    :type processResults: boolean

    :param onNonConvergence: what to do if progressive hedging has not converged, i.e. it
        stopped at its iteration or time limit, or a non-anticipative decision still
        deviates from the scenarios' average by more than ``nonanticipativityTolerance``.

        (a) 'raise': raise a ``ProgressiveHedgingNotConvergedError``
        (b) 'warn': issue a warning and return the results; ``converged`` and
            ``convergence`` of the results tell what happened

        Not relevant for the extensive form, which solves non-anticipativity exactly.
        |br| * the default value is 'raise'
    :type onNonConvergence: string

    :param nonanticipativityTolerance: largest deviation of a non-anticipative variable
        from the scenarios' average (xbar) that still counts as converged, absolute, and
        relative to the average for values above 1. Checked in addition to mpi-sppy's
        ``convthresh``, which only bounds the mean deviation.
        |br| * the default value is 1e-3
    :type nonanticipativityTolerance: positive float

    :return: the results of the stochastic optimization
    :rtype: StochasticOptimizationResults instance
    """
    ExtensiveForm, PH, _ = _requireMpisppy()

    if baseModel.stochasticModel:
        raise ValueError(
            "The base model must not be built with 'stochasticModel=True'. That option "
            "selects FINE's own single-stage stochastic formulation, which reinterprets "
            "the investment period axis as a scenario axis. Multi-stage stochastic "
            "programming needs the investment periods to be actual investment periods; "
            "the scenarios are handled by this module instead."
        )

    processCount = _mpiProcessCount()
    if method.lower() == "ef" and processCount > 1:
        # mpi-sppy distributes the scenarios over the processes and ExtensiveForm joins only
        # the local ones, so every process would solve a different, incomplete program:
        # with one scenario per process, the perfect-foresight problem of that scenario.
        raise ValueError(
            f"The extensive form cannot run under MPI with {processCount} processes: "
            "mpi-sppy gives every process only its share of the scenarios, so each would "
            "solve a different, incomplete extensive form without non-anticipativity "
            "between the processes. Run it in a single process (without mpiexec), or use "
            "method='ph' to make use of several processes."
        )

    if onNonConvergence not in _ON_NON_CONVERGENCE_OPTIONS:
        raise ValueError(
            f"onNonConvergence must be one of {_ON_NON_CONVERGENCE_OPTIONS}, got "
            f"{onNonConvergence!r}."
        )

    if not isinstance(tree, ScenarioTree):
        tree = ScenarioTree(tree)

    if stageInvestmentPeriods is None:
        stageInvestmentPeriods = _defaultStageInvestmentPeriods(
            baseModel, tree.stageCount
        )
    else:
        stageInvestmentPeriods = _validateStageInvestmentPeriods(
            baseModel, stageInvestmentPeriods, tree.stageCount
        )

    _validateTreeValues(baseModel, tree, stageInvestmentPeriods)

    # mpi-sppy assigns scenarios to the leaves of the tree by position, in depth-first
    # order, so the order of this list is significant.
    scenarioNames = list(tree.scenarioNames)
    logger.info(
        "Solving a %d-stage stochastic program with %d scenarios using %s.",
        tree.stageCount,
        len(scenarioNames),
        method.upper(),
    )

    scenarioCreatorKwargs = {
        "baseModel": baseModel,
        "tree": tree,
        "stageInvestmentPeriods": stageInvestmentPeriods,
        "includeIsBuiltBinaryVariables": includeIsBuiltBinaryVariables,
        "timeSeriesAggregation": timeSeriesAggregation,
        "temporalAggregationSpecs": temporalAggregationSpecs,
    }

    options = {"solver": solver, "solver_name": solver}
    if solverOptions is not None:
        options["solver_options"] = dict(solverOptions)

    methodKey = method.lower()
    if methodKey == "ef":
        options.update(mpisppyOptions or {})
        solverObject = ExtensiveForm(
            options,
            scenarioNames,
            scenario_creator,
            all_nodenames=tree.mpisppyNodeNames,
            scenario_creator_kwargs=scenarioCreatorKwargs,
        )
    elif methodKey == "ph":
        phDefaults = {
            "PHIterLimit": 50,
            "defaultPHrho": 1.0,
            "convthresh": 1e-4,
            "verbose": False,
            "display_progress": False,
            "display_timing": False,
            "iter0_solver_options": dict(solverOptions or {}),
            "iterk_solver_options": dict(solverOptions or {}),
        }
        phDefaults.update(options)
        phDefaults.update(mpisppyOptions or {})
        solverObject = PH(
            phDefaults,
            scenarioNames,
            scenario_creator,
            all_nodenames=tree.mpisppyNodeNames,
            scenario_creator_kwargs=scenarioCreatorKwargs,
        )
    else:
        raise ValueError(
            f"Unknown method '{method}'. Choose 'ef' for the extensive form or 'ph' for "
            "progressive hedging."
        )

    # The scenarios have been built by now. Check that they really are the same system
    # before solving, so that a structural difference is reported as such instead of
    # surfacing as a silently mismatched non-anticipativity constraint. Under MPI this
    # compares the scenarios held by this process.
    _verifyStructuralConsistency(
        {name: pyM._fineEsM for name, pyM in solverObject.local_scenarios.items()}
    )

    if methodKey == "ef":
        # mpi-sppy's ExtensiveForm does not read options["solver_options"]: it applies only
        # the options passed to solve_extensive_form (copied, since mpi-sppy adds LogFile to
        # them when solver_log_dir is set).
        efSolverOptions = options.get("solver_options")
        solverResults = solverObject.solve_extensive_form(
            solver_options=None if efSolverOptions is None else dict(efSolverOptions)
        )
        convergence = {
            "converged": True,
            "stopReason": "extensiveForm",
            "terminationCondition": _checkSolverStatus(solverResults),
        }
    else:
        convergenceMetric, _, _ = solverObject.ph_main()

    try:
        objectiveValue = (
            pyomo.value(solverObject.ef.EF_Obj)
            if methodKey == "ef"
            else solverObject.Eobjective()
        )
    except ValueError as exc:
        raise RuntimeError(
            "The stochastic program was not solved to a usable solution, so no objective "
            "value is available. The most common cause is that one of the scenarios is "
            "infeasible on its own: check that every scenario's parameter values still "
            "admit a feasible system, for instance that demand can be met in the "
            "scenarios with the highest demand or the tightest capacity limits."
        ) from exc

    # after the objective value, which is read with the xbar PH ended with
    if methodKey == "ph":
        convergence = _progressiveHedgingConvergence(
            solverObject, convergenceMetric, nonanticipativityTolerance
        )
        _reportNonConvergence(convergence, nonanticipativityTolerance, onNonConvergence)

    scenarioModels = {}
    for scenarioName, scenarioPyM in solverObject.local_scenarios.items():
        scenarioEsM = scenarioPyM._fineEsM
        if processResults:
            _processScenarioResults(scenarioEsM)
        scenarioModels[scenarioName] = scenarioEsM

    return StochasticOptimizationResults(
        tree,
        solverObject,
        scenarioModels,
        objectiveValue,
        stageInvestmentPeriods,
        includeIsBuiltBinaryVariables=includeIsBuiltBinaryVariables,
        convergence=convergence,
    )

import time
import warnings
from pathlib import Path
import pandas as pd
import xarray as xr
from netCDF4 import Dataset
import logging

from fine import utils
from fine.enums import Dimension
from fine.IOManagement import dictIO, utilsIO

logger = logging.getLogger(__name__)

# How the optimum variables are named in the exported datasets (issue #751 / PR #785). The
# writer and the reader derive their mappings from these two dicts, so the two directions
# cannot drift apart.
#
# Optima whose values the time-independent summary already carries under the row name on the
# left. The export writes the summary row only; the reader rebuilds the raw results from it.
DUPLICATE_OPTIMUM_SUMMARY_ROWS = {
    "capacity": "capacityVariablesOptimum",
    "commissioning": "commissioningVariablesOptimum",
    "decommissioning": "decommissioningVariablesOptimum",
}
# Optima exported under a name that no longer contains "Optimum".
RENAMED_OPTIMUM_VARIABLES = {"operationVariablesOptimum": "operationTimeSeries"}

# Writer: optima to leave out entirely, because a summary row already holds them.
DUPLICATE_OPTIMUM_VARIABLES = frozenset(DUPLICATE_OPTIMUM_SUMMARY_ROWS.values())
# Reader: exported names that hold optimum values only, although they lack "Optimum", so the
# summary loop must skip them.
OPTIMUM_ONLY_VARIABLES = frozenset(RENAMED_OPTIMUM_VARIABLES.values())


# Name of the variable that holds the shadow prices in the netCDF group "ShadowPrices".
SHADOW_PRICE_VARIABLE = "shadowPrices"


def _warnDeprecatedOptSumOutputLevel(optSumOutputLevel):
    """Warn that the ``optSumOutputLevel`` parameter of the result export has no effect anymore.

    The category is ``FutureWarning``, not ``DeprecationWarning``: this is a behaviour change
    that already happened, and a user who passed 1 or 2 to shrink the netCDF file now silently
    gets the unfiltered one. Python hides DeprecationWarning outside ``__main__``, so that
    category would not reach the people this concerns.
    """
    if optSumOutputLevel is not None:
        warnings.warn(
            "'optSumOutputLevel' is deprecated and has no effect: the result export reads the "
            "raw results dict instead of the optimization summary and therefore cannot apply "
            "the summary's output-level filtering. Every result row is written. The parameter "
            "will be removed in a future release.",
            FutureWarning,
            stacklevel=3,
        )


def convertOptimizationInputToDatasets(esM):
    """Take esM instance input and convert it into xarray datasets.

    :param esM: EnergySystemModel instance in which the model is held
    :type esM: EnergySystemModel instance

    :return: xr_ds - esM instance data in xarray dataset format
    :rtype: xarray.dataset
    """
    # STEP 1. Get the esm and component dicts
    esm_dict, component_dict = dictIO.exportToDict(esM)

    # STEP 2. get _mapC for all transmission components
    _mapC_dict = {}
    for transmission_class in ["LinearOptimalPowerFlow", "Transmission"]:
        for tech in component_dict[transmission_class].keys():
            _mapC_dict[tech] = esM.getComponent(tech)._mapC

    # STEP 3. Convert component_dict into per-component xarray datasets
    xr_dss = utilsIO.convertComponentDictToXarrayDict(
        component_dict, _mapC_dict, sorted(esm_dict["locations"])
    )

    # STEP 4. Add the data present in esm_dict as xarray attributes
    # (These attributes contain esM init info).
    attributes_xr = xr.Dataset()
    attributes_xr.attrs = esm_dict

    return {"Input": xr_dss, "Parameters": attributes_xr}


def convertPerformanceSummaryToDatasets(esM):  # noqa D103
    df = esM.performanceSummary.squeeze()
    df = df.droplevel("Category")
    df = df.apply(lambda x: pd.to_numeric(x, errors="ignore"))
    # convert datetime to string
    for idx, value in df.items():
        if isinstance(value, pd.Timestamp):
            logger.debug("Converting timestamp: %s", value)
            df.loc[idx] = value.strftime("%Y-%m-%d %H:%M:%S")
    summary_dict = df.to_dict()
    summary_xr = xr.Dataset()
    summary_xr.attrs = summary_dict

    return {"PerformanceSummary": summary_xr}


def _hasResults(esM):
    """Return whether the esM holds optimization results.

    Results exist after ``esM.optimize()`` and after reading a netCDF file with results.
    ``esM.objectiveValue`` is no indicator: files written before the objective value was
    stored restore results without it.
    """
    return any(mdl._rawResults for mdl in esM.componentModelingDict.values())


def convertObjectiveValueToDatasets(esM):
    """Store the objective value of the esM as attribute of an otherwise empty dataset.

    :param esM: EnergySystemModel instance in which the model is held
    :type esM: EnergySystemModel instance

    :return: ``{"Optimization": dataset}``, or an empty dict if the esM has no objective
        value.
    :rtype: dict
    """
    if esM.objectiveValue is None:
        return {}
    optimization_xr = xr.Dataset()
    optimization_xr.attrs = {"objectiveValue": float(esM.objectiveValue)}
    return {"Optimization": optimization_xr}


def convertOptimizationOutputToDatasets(esM, optSumOutputLevel=None):
    """Take esM instance output and convert it into an xarray dataset.

    The results are read from the raw results dict that ``esM.optimize()`` fills. When an esM
    is read from a netCDF file or datasets, :func:`convertDatasetsToEnergySystemModel` rebuilds
    that dict from the stored results, so a loaded esM can be exported again.

    :param esM: EnergySystemModel instance in which the optimized model is held
    :type esM: EnergySystemModel instance

    :param optSumOutputLevel: deprecated and ignored. The export no longer re-parses the
        optimization summary (it reads the raw results dict directly), so it cannot apply the
        summary's output-level filtering, and writes every result row. Passing it emits a
        FutureWarning.
        |br| * the default value is None
    :type optSumOutputLevel: int (0,1,2) or dict, deprecated

    :return: xr_ds - EnergySystemModel instance output data in xarray dataset format
    :rtype: xarray.dataset

    :raises RuntimeError: if the esM holds no raw optimization results, i.e. it was neither
        optimized nor read from a file that contains results.
    """
    _warnDeprecatedOptSumOutputLevel(optSumOutputLevel)
    # Create the netCDF file and the xr.Dataset dict for all ips and components
    xr_dss = dict.fromkeys(esM.investmentPeriodNames)
    for ip in esM.investmentPeriodNames:
        xr_dss[ip] = dict.fromkeys(esM.componentModelingDict.keys())
        for model_dict in esM.componentModelingDict.keys():
            xr_dss[ip][model_dict] = {
                key: xr.Dataset()
                for key in esM.componentModelingDict[model_dict].componentsDict.keys()
            }
    for ip in esM.investmentPeriodNames:
        # Write the results to datasets. Both the time-independent summary rows and the
        # design/operation optima are read directly from the raw results dict (the single source
        # of truth) and returned per component as to_xarray-ready (values, unit) entries, so each
        # variable is just merged into its component's dataset. The summary rows carry a unit;
        # the optima do not (unit is None).
        for name in esM.componentModelingDict.keys():
            utils.output("\tProcessing " + name + " ...", esM.verboseLogLevel, 0)
            modelingClass = esM.componentModelingDict[name]
            summaryDict = modelingClass.getResultSummaryDict(esM, ip)
            optimaDict = modelingClass.getResultOptimalValues(
                ip, exclude=DUPLICATE_OPTIMUM_VARIABLES
            )
            for component in modelingClass.componentsDict.keys():
                variables = {
                    **summaryDict.get(component, {}),
                    **optimaDict.get(component, {}),
                }
                for variable, (values, unit) in variables.items():
                    exportVariable = RENAMED_OPTIMUM_VARIABLES.get(variable, variable)
                    xr_da = values.to_xarray()
                    if exportVariable != variable:
                        xr_da = xr_da.rename(exportVariable)
                    if unit is not None:
                        # add variable [e.g. 'TAC'] and unit to the variable's attributes
                        xr_da.attrs[exportVariable] = unit
                    # merge to overall xr_ds
                    xr_dss[ip][name][component] = xr.merge(
                        [xr_dss[ip][name][component], xr_da],
                        combine_attrs="drop_conflicts",
                        join="outer",
                    )

        for name in esM.componentModelingDict.keys():
            for component in esM.componentModelingDict[name].componentsDict.keys():
                if list(xr_dss[ip][name][component].data_vars) == []:
                    # Delete components that have not been built.
                    del xr_dss[ip][name][component]
                elif esM.componentModelingDict[name].dimension == Dimension.TWO:
                    xr_dss[ip][name][component].coords["locationOut"] = (
                        xr_dss[ip][name][component].coords["locationOut"].astype(str)
                    )

                    xr_dss[ip][name][component].coords["locationIn"] = (
                        xr_dss[ip][name][component].coords["locationIn"].astype(str)
                    )
                else:
                    xr_dss[ip][name][component].coords["location"] = (
                        xr_dss[ip][name][component].coords["location"].astype(str)
                    )

    return {"Results": xr_dss}


def writeDatasetsToNetCDF(
    datasets,
    outputFilePath="my_esm.nc",
    removeExisting=False,
    mode="a",
    groupPrefix=None,
):
    """Save dictionary of xarray datasets (with esM instance data) to a netCDF
    file.

    **Required arguments:**

    :param datasets: The xarray datasets holding all data required to set up an esM instance.
    :type datasets: Dict[xr.Dataset]

    **Default arguments:**

    :param outputFilePath: output file name of the netCDF file (can include full path)
        |br| * the default value is "my_esm.nc"
    :type outputFilePath: string

    :param removeExisting: indicates if an existing netCDF file should be removed
        |br| * the default value is False
    :type removeExisting: boolean

    :param mode: Write (‘w’) or append (‘a’) mode.

        * If mode=’w’, any existing file at this location will be overwritten.
        * If mode=’a’, existing variables will be overwritten.

        |br| * the default value is 'a'
    :type mode: string

    :param groupPrefix: if specified, multiple xarray datasets (with esM
        instance data) are saved to the same netcdf file. The dictionary
        structure is then {group_prefix}/{group}/{...} instead of {group}/{...}
        |br| * the default value is None
    :type groupPrefix: string

    """
    # Create netCDF file, remove existant
    if removeExisting:
        if Path(outputFilePath).is_file():
            Path(outputFilePath).unlink()

    if not Path(outputFilePath).is_file():
        with Dataset(outputFilePath, "w", format="NETCDF4") as _:
            pass

    for group in datasets.keys():
        if group in ("Parameters", "PerformanceSummary", "Optimization"):
            xarray_dataset = datasets[group]
            _xarray_dataset = (
                xarray_dataset.copy()
            )  # Copying to avoid errors due to change of size during iteration

            for attr_name, attr_value in _xarray_dataset.attrs.items():
                # balance limits are stored as one JSON attribute each
                if (
                    group == "Parameters"
                    and attr_name in utilsIO.BALANCE_LIMIT_ATTRIBUTES
                ):
                    xarray_dataset.attrs[attr_name] = utilsIO.encodeBalanceLimit(
                        attr_value
                    )

                # if the attribute is set, convert into sorted list
                elif isinstance(attr_value, set):
                    xarray_dataset.attrs[attr_name] = sorted(
                        xarray_dataset.attrs[attr_name]
                    )

                # if the attribute is dict, convert into a "flattened" list
                elif isinstance(attr_value, dict):
                    xarray_dataset.attrs[attr_name] = list(
                        f"{k} : {v}"
                        for (k, v) in xarray_dataset.attrs[attr_name].items()
                    )

                # if the attribute is pandas series, add a new attribute corresponding
                # to each row.
                elif isinstance(attr_value, pd.Series):
                    for idx, value in attr_value.items():
                        xarray_dataset.attrs.update({f"{attr_name}.{idx}": value})

                    # Delete the original attribute
                    del xarray_dataset.attrs[attr_name]

                # if the attribute is pandas df, add a new attribute corresponding
                # to each row by converting the column into a numpy array.
                elif isinstance(attr_value, pd.DataFrame):
                    utilsIO.addDataFrameAttributeToXarray(
                        xarray_dataset, attr_name, attr_value
                    )

                # if the attribute is bool, add a corresponding string
                elif isinstance(attr_value, bool):
                    xarray_dataset.attrs[attr_name] = (
                        "True" if attr_value is True else "False"
                    )

                # if the attribute is None, add a corresponding string
                elif attr_value is None:
                    xarray_dataset.attrs[attr_name] = "None"

            if groupPrefix:
                group_path = f"{groupPrefix}/{group}"
            else:
                group_path = f"{group}"

            xarray_dataset.to_netcdf(
                path=f"{outputFilePath}",
                # Datasets per component will be reflectes as groups in the NetCDF file.
                group=group_path,
                # Use mode='a' to append datasets to existing file. Variables will be overwritten.
                mode=mode,
            )

        elif group == "ShadowPrices":
            # One DataArray (dims component, space, time, ip), written as the variable
            # SHADOW_PRICE_VARIABLE of its own group.
            shadow_prices = datasets[group].to_dataset(name=SHADOW_PRICE_VARIABLE)
            shadow_prices.to_netcdf(
                path=f"{outputFilePath}",
                group=f"{groupPrefix}/{group}" if groupPrefix else group,
                mode=mode,
                encoding={SHADOW_PRICE_VARIABLE: {"zlib": True, "complevel": 5}},
            )

        elif group == "Results":
            for ip in datasets[group].keys():
                for model, comps in datasets[group][ip].items():
                    for component in comps.keys():
                        if component is not None:
                            if groupPrefix:
                                group_path = (
                                    f"{groupPrefix}/{group}/{ip}/{model}/{component}"
                                )
                            else:
                                group_path = f"{group}/{ip}/{model}/{component}"
                            datasets[group][ip][model][component].to_netcdf(
                                path=f"{outputFilePath}",
                                # Datasets per component will be reflectes as groups in the NetCDF file.
                                group=group_path,
                                # Use mode='a' to append datasets to existing file. Variables will be overwritten.
                                mode=mode,
                                # Use zlib variable compression to reduce filesize with little performance loss
                                # for our use-case (level 9 more than doubles the write time
                                # for little gain, see #120).
                                encoding={
                                    var: {"zlib": True, "complevel": 5}
                                    for var in list(
                                        datasets[group][ip][model][component].data_vars
                                    )
                                },
                            )
        else:
            for model, comps in datasets[group].items():
                for component in comps.keys():
                    if component is not None:
                        if groupPrefix:
                            group_path = f"{groupPrefix}/{group}/{model}/{component}"
                        else:
                            group_path = f"{group}/{model}/{component}"
                        datasets[group][model][component].to_netcdf(
                            path=f"{outputFilePath}",
                            # Datasets per component will be reflectes as groups in the NetCDF file.
                            group=group_path,
                            # Use mode='a' to append datasets to existing file. Variables will be overwritten.
                            mode=mode,
                            # Use zlib variable compression to reduce filesize with little performance loss
                            # for our use-case (level 9 more than doubles the write time
                            # for little gain, see #120).
                            encoding={
                                var: {"zlib": True, "complevel": 5}
                                for var in list(
                                    datasets[group][model][component].data_vars
                                )
                            },
                        )


def _registerLoadedExtraSummaryRows(esM, modelingClass, optSum):
    """Register the loaded summary rows that the modeling class does not derive itself.

    ``esM.optimize()`` registers the rows of expansion modules (the ``*_ETL``/``*_EOS`` rows of
    the piecewise linear cost function) with ``registerExtraSummaryRows``; the result export
    only writes rows registered that way. A loaded esM has these rows in its summary only, so
    every 1-dim summary row that :meth:`getResultSummaryDict` does not already report is
    registered here, with the unit stored in the file.

    :param esM: the loaded EnergySystemModel; its raw results must already be rebuilt.
    :param modelingClass: the modeling class whose rows are registered.
    :param optSum: the loaded summary, ``{ip: DataFrame}`` with a
        ``(Component, Property, Unit)`` index.
    """
    if modelingClass.dimension != Dimension.ONE:
        return
    for ip, summary in optSum.items():
        if summary.empty or ip not in modelingClass._rawResults:
            continue
        reported = modelingClass.getResultSummaryDict(esM, ip)
        rows = []
        for prop in summary.index.get_level_values("Property").unique():
            sub = summary.xs(prop, level="Property")
            components = sub.index.get_level_values("Component")
            extra = [prop not in reported.get(comp, {}) for comp in components]
            if not any(extra):
                continue
            sub = sub[extra]
            units = dict(
                zip(
                    sub.index.get_level_values("Component"),
                    sub.index.get_level_values("Unit"),
                )
            )
            frame = sub.droplevel("Unit").apply(pd.to_numeric)
            rows.append((prop, frame, lambda comp, units=units: units[comp]))
        modelingClass.registerExtraSummaryRows(ip, rows)


def convertDatasetsToEnergySystemModel(datasets):
    """Take dictionary of xarray datasets (with esM instance data) and convert
    it to an esM instance.

    Input variables that contain only NaN are skipped. Entries of nested
    parameters are kept, e.g. the entry of an investment period in
    ``capacityFix``, because these dicts need an entry for every investment
    period. Such entries become None if dimensionless and a series of NaN if
    regional.

    :param datasets: The xarray datasets holding all data required to set up an esM instance.
    :type datasets: Dict[xr.Dataset]

    :return: esM - EnergySystemModel instance
    :rtype: EnergySystemModel instance
    """
    # Read parameters
    xarray_dataset = utilsIO.processXarrayAttributes(datasets["Parameters"])
    esm_dict = xarray_dataset.attrs

    # Read input
    # Iterate through each component-variable pair, depending on the variable's
    # prefix restructure the data and add it to component_dict
    component_dict = utilsIO.PowerDict()

    for model, comps in datasets["Input"].items():
        for component_name, comp_xr in comps.items():
            for variable, comp_var_xr in comp_xr.data_vars.items():
                # Skip variables that contain only NaN, except entries of nested
                # parameters (e.g. "1d_capacityFix.2028" for investment period
                # 2028): FINE expects these dicts to contain every investment period
                if not pd.isnull(comp_var_xr.values).all() or "." in variable:
                    component = f"{model}; {component_name}"

                    # STEP 4 (i). Set regional time series (region, time)
                    if variable[:3] == "ts_":
                        component_dict = utilsIO.addTimeSeriesVariableToDict(
                            component_dict,
                            comp_var_xr,
                            component,
                            variable,
                            drop_component=False,
                        )

                    # STEP 4 (ii). Set 2d data (region, region)
                    elif variable[:3] == "2d_":
                        component_dict = utilsIO.add2dVariableToDict(
                            component_dict,
                            comp_var_xr,
                            component,
                            variable,
                            drop_component=False,
                        )

                    # STEP 4 (iii). Set 1d data (region)
                    elif variable[:3] == "1d_":
                        component_dict = utilsIO.add1dVariableToDict(
                            component_dict,
                            comp_var_xr,
                            component,
                            variable,
                            drop_component=False,
                            locations=esm_dict["locations"],
                        )

                    # STEP 4 (iv). Set 0d data
                    elif variable[:3] == "0d_":
                        component_dict = utilsIO.add0dVariableToDict(
                            component_dict, comp_var_xr, component, variable
                        )

    # Create esm from esm_dict and component_dict
    esM = dictIO.importFromDict(esm_dict, component_dict)

    # Read output
    if "Results" in datasets:
        # get startyear to find model classes
        startyear = list(datasets["Results"].keys())[0]
        for model, comps in datasets["Results"][startyear].items():
            componentModel = esM.componentModelingDict[model]
            optSum = {}
            # Reconstruct the raw results dict (single source of truth for the summary and
            # the export), driven generically by the modeling class' own
            # _exportOptimumVarMap() instead of a hardcoded variable list, so a class adding
            # its own variables there (e.g. LOPF's phaseAngle) is restored automatically.
            exportMap = componentModel._exportOptimumVarMap()
            timeDependentRawKeys = {
                rawKey: (optName, dimension)
                for rawKey, optName, timeDependent, dimension in exportMap
                if timeDependent
            }
            # Design rows also have a 1-dim companion in _rawResults1dim.
            designProps = {*DUPLICATE_OPTIMUM_SUMMARY_ROWS, "isBuilt"}
            rawResultsDict = {}
            rawResults1dimDict = {}

            for ip in datasets["Results"].keys():
                # read opt Summary
                optSum_df = pd.DataFrame([])
                for component in datasets["Results"][ip][model]:
                    optSum_df_comp = pd.DataFrame([])
                    for variable in datasets["Results"][ip][model][component]:
                        if "Optimum" in variable or variable in OPTIMUM_ONLY_VARIABLES:
                            continue
                        if "locationOut" in list(
                            datasets["Results"][ip][model][component].coords
                        ):
                            _optSum_df = (
                                datasets["Results"][ip][model][component][variable]
                                .to_dataframe()
                                .unstack()
                            )
                            iterables = [
                                [component, variable, unit]
                                for variable, unit in datasets["Results"][ip][model][
                                    component
                                ][variable].attrs.items()
                            ]
                            iterables2 = [
                                [iterables[0] + [location]][0]
                                for location in datasets["Results"][ip][model][
                                    component
                                ][variable]["locationIn"].values
                            ]
                            idx = pd.MultiIndex.from_tuples(tuple(iterables2))
                            _optSum_df.index = idx
                            _optSum_df.index = _optSum_df.index.set_names(
                                names=[
                                    "Component",
                                    "Property",
                                    "Unit",
                                    "locationIn",
                                ],
                            )
                            _optSum_df = _optSum_df.droplevel(0, axis=1)
                            if isinstance(_optSum_df, pd.Series):
                                _optSum_df = _optSum_df.to_frame().T
                            optSum_df_comp = pd.concat(
                                [optSum_df_comp, _optSum_df],
                                axis=0,
                            )

                        else:
                            _optSum_df = (
                                datasets["Results"][ip][model][component][variable]
                                .to_dataframe()
                                .T
                            )
                            iterables = [
                                [component, variable, unit]
                                for variable, unit in datasets["Results"][ip][model][
                                    component
                                ][variable].attrs.items()
                            ]
                            _optSum_df.index = pd.MultiIndex.from_tuples(
                                iterables, names=["Component", "Property", "Unit"]
                            )

                            if isinstance(_optSum_df, pd.Series):
                                _optSum_df = _optSum_df.to_frame().T
                            optSum_df_comp = pd.concat(
                                [optSum_df_comp, _optSum_df],
                                axis=0,
                            )

                    if isinstance(optSum_df_comp, pd.Series):
                        optSum_df_comp = optSum_df_comp.to_frame().T
                    optSum_df = pd.concat(
                        [optSum_df, optSum_df_comp],
                        axis=0,
                    )
                optSum[int(ip)] = optSum_df

                componentModel._optSummary = optSum

                # Reconstruct _rawResults / _rawResults1dim for this investment period.
                # Design rows and derived economics rows are always present in the summary
                # (not skipped as "duplicate"); time-dependent variables (operation,
                # charge/discharge, phaseAngle, part-load discretization, ...) are read
                # from their own dedicated netCDF variable instead.
                ipInt = int(ip)
                rawResultsDict[ipInt] = {}
                rawResults1dimDict[ipInt] = {}
                isTwoDim = componentModel.dimension == Dimension.TWO
                for prop in optSum_df.index.get_level_values("Property").unique():
                    sub = optSum_df.xs(prop, level="Property")
                    if "Unit" in sub.index.names:
                        sub = sub.droplevel("Unit")
                    sub = sub.dropna(axis=0, how="all").dropna(axis=1, how="all")
                    if sub.empty:
                        continue
                    melted = utilsIO.meltConnectionColumns(sub) if isTwoDim else sub
                    # The summary names the level "Component", optimize() names it
                    # "component"; the public *VariablesOptimum frames must not differ
                    # between an optimized and a loaded model.
                    sub = sub.rename_axis(index={"Component": "component"})
                    melted = melted.rename_axis(index={"Component": "component"})
                    if prop in designProps:
                        rawResultsDict[ipInt][prop] = sub
                        rawResults1dimDict[ipInt][prop] = melted
                    elif prop not in timeDependentRawKeys:
                        rawResultsDict[ipInt][prop] = melted

                for rawKey, (optName, dimension) in timeDependentRawKeys.items():
                    datasetVarName = RENAMED_OPTIMUM_VARIABLES.get(optName, optName)
                    subs = {}
                    for component, comp_ds in datasets["Results"][ip][model].items():
                        if datasetVarName not in comp_ds.data_vars:
                            continue
                        series = comp_ds[datasetVarName].to_dataframe()[datasetVarName]
                        # The dataset spans every location (pair) of the component class;
                        # an all-NaN row is a location (pair) the component does not
                        # exist at. The raw frame has no row there, and keeping one would
                        # turn the summed operation rows into 0 instead of NaN.
                        subs[component] = series.unstack("time").dropna(how="all")
                    if not subs:
                        continue
                    frame = pd.concat(subs, names=["component"])
                    rawResultsDict[ipInt][rawKey] = frame
                    if dimension == Dimension.TWO:
                        rawResults1dimDict[ipInt][rawKey] = (
                            utilsIO.mergeConnectionIndexLevels(frame)
                        )

                # optimize() stores None for an optimum variable without values (e.g.
                # isBuilt without binary variables); the export skips those, so restore
                # them as None. A variable that optimize() leaves out when the Pyomo model
                # does not declare it (e.g. maintenance without maintenance windows) stays
                # out, as in the optimized model.
                for rawKey, _, _, _ in exportMap:
                    if rawKey not in componentModel._conditionalOptimumRawKeys:
                        rawResultsDict[ipInt].setdefault(rawKey, None)

            componentModel._rawResults = rawResultsDict
            componentModel._rawResults1dim = rawResults1dimDict
            _registerLoadedExtraSummaryRows(esM, componentModel, optSum)

            # The *VariablesOptimum names are properties that read the rebuilt raw results;
            # only the summary is published here. With one investment period the frame
            # itself is published, as optimize() does.
            if len(esM.investmentPeriodNames) == 1:
                componentModel.optSummary = optSum[int(startyear)]
            else:
                componentModel.optSummary = optSum

    # Files written before the objective value was stored have no "Optimization" group;
    # their esM keeps objectiveValue = None.
    if "Optimization" in datasets:
        esM.objectiveValue = float(datasets["Optimization"].attrs["objectiveValue"])

    return esM


def writeEnergySystemModelToNetCDF(
    esM,
    outputFilePath="my_esm.nc",
    overwriteExisting=False,
    optSumOutputLevel=None,
    groupPrefix=None,
    includeShadowPrices=False,
    shadowPriceConstraintStr="commodityBalanceConstraint",
):
    """Write energySystemModel (input and if exists, output) to netCDF file.

    Results are written if the esM has any, i.e. after ``esM.optimize()`` or after reading
    a netCDF file with results. The objective value is written with them if it is set; an
    esM read from a file written by an older FINE version has results but no objective
    value.

    :param esM: EnergySystemModel instance in which the model is held
    :type esM: EnergySystemModel instance

    :param outputFilePath: output file name (can include full path)
        |br| * the default value is "my_esm.nc"
    :type file_path: string

    :param overwriteExisting: Overwrite existing netCDF file
        |br| * the default value is False
    :type outputFileName: boolean

    :param optSumOutputLevel: deprecated and ignored, see
        :func:`convertOptimizationOutputToDatasets`.
        |br| * the default value is None
    :type optSumOutputLevel: int (0,1,2) or dict, deprecated

    :param groupPrefix: if specified, multiple xarray datasets (with esM
        instance data) are saved to the same netcdf file. The dictionary
        structure is then {group_prefix}/{group}/{...} instead of {group}/{...}
        |br| * the default value is None
    :type group_prefix: string

    :param includeShadowPrices: Whether to include shadow prices in the output netCDF file.
        |br| * the default value is False
    :type includeShadowPrices: boolean

    :param shadowPriceConstraintStr: The string to identify the constraints for which shadow prices should be included.
        |br| * the default value is "commodityBalanceConstraint"
    :type shadowPriceConstraintStr: string

    :return: Nested dictionary containing xr.Dataset with all result values
        for each component.
    :rtype: Dict[str, Dict[str, xr.Dataset]]
    """
    _warnDeprecatedOptSumOutputLevel(optSumOutputLevel)

    if overwriteExisting:
        if Path(outputFilePath).is_file():
            Path(outputFilePath).unlink()

    utils.output("\nWriting output to netCDF... ", esM.verboseLogLevel, 0)
    _t = time.time()

    xr_dss_input = convertOptimizationInputToDatasets(esM)
    writeDatasetsToNetCDF(xr_dss_input, outputFilePath, groupPrefix=groupPrefix)
    if _hasResults(esM):
        xr_dss_output = convertOptimizationOutputToDatasets(esM)
        xr_dss_output.update(convertObjectiveValueToDatasets(esM))
        if "performanceSummary" in vars(esM):
            xr_dss_performance = convertPerformanceSummaryToDatasets(esM)
            xr_dss_output["PerformanceSummary"] = xr_dss_performance[
                "PerformanceSummary"
            ]
        if includeShadowPrices:
            xr_dss_shadowPrices = utilsIO.getShadowPriceXarray(
                esM, constraint_str=shadowPriceConstraintStr
            )
            xr_dss_output["ShadowPrices"] = xr_dss_shadowPrices
        logger.debug("Output datasets keys: %s", list(xr_dss_output.keys()))
        writeDatasetsToNetCDF(xr_dss_output, outputFilePath, groupPrefix=groupPrefix)

    utils.output("Done. (%.4f" % (time.time() - _t) + " sec)", esM.verboseLogLevel, 0)


def writeEnergySystemModelToDatasets(
    esM,
    includeShadowPrices=False,
    shadowPriceConstraintStr="commodityBalanceConstraint",
):
    """Convert esM instance (input and output) into a xarray dataset.

    Results are written if the esM has any, i.e. after ``esM.optimize()`` or after reading
    a netCDF file with results. The objective value is written with them if it is set; an
    esM read from a file written by an older FINE version has results but no objective
    value.

    :param esM: EnergySystemModel instance in which the optimized model is held
    :type esM: EnergySystemModel instance

    :param includeShadowPrices: Whether to include shadow prices in the output xarray dataset.
        |br| * the default value is False
    :type includeShadowPrices: boolean

    :param shadowPriceConstraintStr: The string to identify the constraints for which shadow prices should be included.
        |br| * the default value is "commodityBalanceConstraint"
    :type shadowPriceConstraintStr: string

    :return: xr_dss_results - esM instance (input and output) data in xarray
        dataset format
    :rtype: xr.DataSet
    """
    if _hasResults(esM):
        xr_dss_output = convertOptimizationOutputToDatasets(esM)
        xr_dss_input = convertOptimizationInputToDatasets(esM)

        xr_dss_results = {
            "Results": xr_dss_output["Results"],
            "Input": xr_dss_input["Input"],
            "Parameters": xr_dss_input["Parameters"],
            **convertObjectiveValueToDatasets(esM),
        }
        if "performanceSummary" in vars(esM):
            xr_dss_performance = convertPerformanceSummaryToDatasets(esM)
            xr_dss_results["PerformanceSummary"] = xr_dss_performance[
                "PerformanceSummary"
            ]

        if includeShadowPrices:
            xr_dss_shadowPrices = utilsIO.getShadowPriceXarray(
                esM, constraint_str=shadowPriceConstraintStr
            )
            xr_dss_results["ShadowPrices"] = xr_dss_shadowPrices
    else:
        xr_dss_input = convertOptimizationInputToDatasets(esM)
        xr_dss_results = {
            "Input": xr_dss_input["Input"],
            "Parameters": xr_dss_input["Parameters"],
        }

    return xr_dss_results


def readNetCDFToDatasets(filePath="my_esm.nc", groupPrefix=None, lazy_load=False):
    """Read optimization results from grouped netCDF file to dictionary of
    xr.Datasets.

    :param filePath: output file name of netCDF file (can include full path)
        |br| * the default value is "my_esm.nc"
    :type filePath: string

    :param groupPrefix: if specified, multiple xarray datasets (with esM
        instance data) are saved to the same netcdf file. The dictionary
        structure is then {group_prefix}/{group}/{...} instead of {group}/{...}
        |br| * the default value is None
    :type groupPrefix: string

    :param lazy_load: If True, the data is not loaded into memory until it is
        accessed. This can be useful for large datasets. Refer to xarray documentation for more information
        |br| * the default value is False
    :type lazy_load: boolean

    :return: Nested dictionary containing an xr.Dataset with all result values
        for each component.
    :rtype: Nested dict
    """
    with Dataset(filePath, "r", format="NETCDF4") as rootgrp:
        if groupPrefix:
            group_keys = rootgrp[groupPrefix].groups
        else:
            group_keys = rootgrp.groups

    if lazy_load:
        loader = xr.open_dataset
    else:
        loader = xr.load_dataset

    if not groupPrefix:
        xr_dss = {}
        # read input from netcdf
        xr_dss["Input"] = {
            model_key: {
                comp_key: loader(filePath, group=f"Input/{model_key}/{comp_key}")
                for comp_key in group_keys["Input"][model_key].groups
            }
            for model_key in group_keys["Input"].groups
        }
        # read results from netcdf
        if "Results" in group_keys:
            xr_dss["Results"] = {
                ip_key: {
                    model_key: {
                        comp_key: loader(
                            filePath, group=f"Results/{ip_key}/{model_key}/{comp_key}"
                        )
                        for comp_key in group_keys["Results"][ip_key][model_key].groups
                    }
                    for model_key in group_keys["Results"][ip_key].groups
                }
                for ip_key in group_keys["Results"].groups
            }
        # read parameters from netcdf
        xr_dss["Parameters"] = xr.load_dataset(filePath, group="Parameters")
        # read performance summary from netcdf (if exists)
        if "PerformanceSummary" in group_keys:
            xr_dss["PerformanceSummary"] = xr.load_dataset(
                filePath, group="PerformanceSummary"
            )
        # read the objective value (missing in files written by older FINE versions)
        if "Optimization" in group_keys:
            xr_dss["Optimization"] = xr.load_dataset(filePath, group="Optimization")
    else:
        xr_dss = {}
        # read input from netcdf
        xr_dss["Input"] = {
            model_key: {
                comp_key: loader(
                    filePath,
                    group=f"{groupPrefix}/Input/{model_key}/{comp_key}",
                )
                for comp_key in group_keys["Input"][model_key].groups
            }
            for model_key in group_keys["Input"].groups
        }
        # read results from netcdf
        if "Results" in group_keys:
            xr_dss["Results"] = {
                ip_key: {
                    model_key: {
                        comp_key: loader(
                            filePath,
                            group=f"{groupPrefix}/Results/{ip_key}/{model_key}/{comp_key}",
                        )
                        for comp_key in group_keys["Results"][ip_key][model_key].groups
                    }
                    for model_key in group_keys["Results"][ip_key].groups
                }
                for ip_key in group_keys["Results"].groups
            }
        # read parameters from netcdf
        xr_dss["Parameters"] = xr.load_dataset(
            filePath, group=f"{groupPrefix}/Parameters"
        )
        # read performance summary from netcdf (if exists)
        if "PerformanceSummary" in group_keys:
            xr_dss["PerformanceSummary"] = xr.load_dataset(
                filePath, group=f"{groupPrefix}/PerformanceSummary"
            )
        # read the objective value (missing in files written by older FINE versions)
        if "Optimization" in group_keys:
            xr_dss["Optimization"] = xr.load_dataset(
                filePath, group=f"{groupPrefix}/Optimization"
            )

    # read shadow prices from netcdf (if exists), as the DataArray that
    # writeEnergySystemModelToDatasets returns
    if "ShadowPrices" in group_keys:
        xr_dss["ShadowPrices"] = loader(
            filePath,
            group=f"{groupPrefix}/ShadowPrices" if groupPrefix else "ShadowPrices",
        )[SHADOW_PRICE_VARIABLE]

    return xr_dss


def readNetCDFtoEnergySystemModel(filePath, groupPrefix=None):
    """Convert netCDF file into an EnergySystemModel instance.

    :param filePath: file name of netCDF file (can include full path) in which
        the esM data is stored
        |br| * the default value is "my_esm.nc"
    :type filePath: string

    :return: EnergySystemModel instance
    :rtype: EnergySystemModel instance
    """
    # netcdf to xarray dataset
    xr_dss = readNetCDFToDatasets(filePath, groupPrefix)

    # xarray dataset to esm
    return convertDatasetsToEnergySystemModel(xr_dss)

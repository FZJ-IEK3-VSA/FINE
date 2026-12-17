import inspect
import logging

import fine as fn
from fine.IOManagement import utilsIO
from fine.utils import buildFullTimeSeries
import pandas as pd
from fine import utils

logger = logging.getLogger(__name__)


def reconstruct_full_timeseries(esM, timeseries, ip):
    """Reconstruct the full timeseries from the time series aggregation (TSA) results."""
    logger.debug("Reconstructing timeseries from TSA")

    # switch first index level and column level
    df = timeseries.copy()
    df = df.stack(future_stack=True).dropna().unstack(level=1)
    number_of_index_level = df.index.nlevels
    df.index = df.index.set_names(names=[None] * number_of_index_level)
    full_df = (
        buildFullTimeSeries(df, esM.periodsOrder[ip], ip=ip, esM=esM, divide=False)
        .reset_index(level=0, drop=True)
        .T
    )
    full_df.columns = timeseries.columns

    return full_df


def _componentInitArguments(componentClass):
    """Return the arguments that a component class's constructor accepts.

    Subclasses such as ``ConversionDynamic`` pass the arguments they inherit (e.g.
    ``investPerCapacity`` of ``Conversion``) on to their parent class through ``**kwargs``,
    so their own signature does not list them. The parent classes are therefore followed
    for as long as a constructor takes ``**kwargs``. The ``Component`` base class is never
    included: the component classes set its arguments (e.g. ``dimension``) themselves.

    :param componentClass: a component class, e.g. ``fn.ConversionDynamic``.

    :return: argument names, the class's own first, each once.
    :rtype: list
    """
    arguments = []
    for cls in componentClass.__mro__:
        if cls is fn.component.Component:
            break
        if "__init__" not in vars(cls):
            continue
        spec = inspect.getfullargspec(cls.__init__)
        for argument in spec.args:
            if argument not in arguments:
                arguments.append(argument)
        if spec.varkw is None:
            break
    return arguments


def exportToDict(esM, useTSAvalues=False):
    """Write the input arguments of EnergySysteModel and its Components input to a dictionary.

    :param esM: EnergySystemModel instance in which the optimization model is held
    :type esM: EnergySystemModel instance

    :return: esmDict, compDict - dicts containing input arguments of
            EnergySysteModel and its Components input, respectively
    """
    # Get all input properties of the esM
    inputkwargs = inspect.getfullargspec(fn.EnergySystemModel.__init__)

    esmDict = {}
    # Loop over all props
    for arg in inputkwargs.args:
        if arg != "self":
            esmDict[arg] = getattr(esM, arg)

    compDict = utilsIO.PowerDict()
    if esM.isTimeSeriesDataClustered:
        logger.info("Reconstructing timeseries from TSA")
    # Loop over all component models
    for componentModel in esM.componentModelingDict.values():
        # Loop over all components belonging to the model
        for componentname in componentModel.componentsDict:
            # Get class name of component
            classname = type(componentModel.componentsDict[componentname]).__name__

            # Get class
            class_ = getattr(fn, classname)
            # Get input arguments of the class
            prop_list = _componentInitArguments(class_)

            # Get component data
            component = componentModel.componentsDict[componentname]

            # Loop over all input props
            for prop in prop_list:
                if class_ is not fn.Transmission:
                    if prop not in ("self", "esM"):
                        compDict[classname][componentname][prop] = getattr(
                            component, prop
                        )
                elif prop not in ("self", "esM"):
                    _data = getattr(component, prop)
                    if isinstance(_data, pd.DataFrame) and "operationRate" not in prop:
                        _data = utils.preprocess2dimData(_data)
                        compDict[classname][componentname][prop] = _data
                    elif isinstance(_data, dict):
                        for ip, _data in _data.items():
                            if (
                                isinstance(_data, pd.DataFrame)
                                and "operationRate" not in prop
                            ):
                                _data = utils.preprocess2dimData(_data)
                            compDict[classname][componentname][prop][ip] = _data
                    else:
                        compDict[classname][componentname][prop] = _data

            # Add aggregatedRate timeseries from TSA
            if esM.isTimeSeriesDataClustered:
                prop_list_full_set = component.__dict__.keys()
                for prop in prop_list_full_set:
                    if prop not in ("self", "esM"):
                        if ("aggregated" in prop) and ("Rate" in prop):
                            timeseries = getattr(component, prop)
                            # if only one time series was given by user, independent of the number of investment periods, we only save that
                            original_name = prop.replace("aggregated", "")
                            original_name = (
                                f"{original_name[:1].lower()}{original_name[1:]}"
                            )
                            inuptTimeSeries = getattr(component, original_name)

                            if isinstance(inuptTimeSeries, dict):
                                compDict[classname][componentname][prop] = {}
                                for ip in timeseries.keys():
                                    ip_name = esM.investmentPeriodNames[ip]
                                    # get years
                                    if timeseries[ip] is not None:
                                        compDict[classname][componentname][prop][
                                            ip_name
                                        ] = reconstruct_full_timeseries(
                                            esM, timeseries[ip], ip=ip
                                        )
                                    else:
                                        compDict[classname][componentname][prop] = None
                            else:
                                ip = 0
                                if isinstance(timeseries, dict):
                                    if (
                                        timeseries[ip] is not None
                                    ):  # we only save the first time series since they are all the same (becaue only one time series given by user)
                                        compDict[classname][componentname][prop] = (
                                            reconstruct_full_timeseries(
                                                esM, timeseries[ip], ip=ip
                                            )
                                        )
                                    else:
                                        compDict[classname][componentname][prop] = None
                                elif timeseries is not None:
                                    compDict[classname][componentname][prop] = (
                                        reconstruct_full_timeseries(
                                            esM, timeseries, ip=ip
                                        )
                                    )
                                else:
                                    compDict[classname][componentname][prop] = None

    return esmDict, compDict


def importFromDict(esmDict, compDict):
    """Convert the dictionaries created by the exportToDict function to an EnergySystemModel.

    :param esMDict: dictionary created from exportToDict contains all esM information
    :type dict: dictionary instance

    :param compDict: dictionary create from exportToDict containing all component information
    :type dict: dictionary instance

    :return: esM - EnergySystemModel instance in which the optimized model is held
    """
    esM = fn.EnergySystemModel(**esmDict)

    # add components
    for classname in compDict:
        # get class
        class_ = getattr(fn, classname)
        blacklist = [
            "aggregated"
        ]  # variable is only needed to save clusterd timeseries data

        for comp in compDict[classname]:
            # get all vars that start with entries in blacklist
            compBlacklist = [
                var
                for var in compDict[classname][comp]
                if any([var.startswith(bl) for bl in blacklist])
            ]
            # remove all vars in blacklist
            for var in compBlacklist:
                compDict[classname][comp].pop(var)
            esM.add(class_(esM, **compDict[classname][comp]))

    return esM

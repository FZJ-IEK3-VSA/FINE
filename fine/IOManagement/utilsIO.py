import json
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from functools import reduce  # forward compatibility for Python 3
import operator
from fine.IOManagement.standardIO import getShadowPrices


# A netCDF attribute cannot hold a DataFrame, so an EnergySystemModel argument
# that is a DataFrame, or a dict of DataFrames keyed by investment period (as
# balanceLimit can be), is written as one JSON string attribute. The names of
# the attributes written that way are listed in this attribute, so the read side
# does not have to know them in advance.
TABLE_ATTRIBUTE_REGISTRY = "_tableAttributes"

# Files written before the JSON encoding store balanceLimit and
# pathwayBalanceLimit one row per attribute ("balanceLimit.<row>",
# "balanceLimit_columns", "balanceLimit_dtypes"). Those limits cannot be read
# back (#914): their attributes are dropped and the limit is read as None.
_LEGACY_TABLE_ATTRIBUTE_PREFIXES = (
    "balanceLimit.",
    "balanceLimit_",
    "pathwayBalanceLimit.",
)


def isTableAttribute(value):
    """Tell whether an esM attribute is written as a JSON table attribute.

    :param value: value of the attribute

    :return: True for a DataFrame, and for a non-empty dict whose values are
        DataFrames or None, with at least one DataFrame
    :rtype: bool
    """
    if isinstance(value, pd.DataFrame):
        return True
    if isinstance(value, dict) and value:
        frames = [frame for frame in value.values() if frame is not None]
        return bool(frames) and all(isinstance(f, pd.DataFrame) for f in frames)
    return False


def _jsonDefault(value):
    """Convert the values ``json`` cannot write: numpy scalars and timestamps."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    raise TypeError(f"Cannot write a value of type {type(value).__name__} to JSON.")


def _indexToJson(index):
    """Encode a (Multi)Index; a MultiIndex entry becomes a list of its levels."""
    return {
        "values": index.tolist(),
        "names": list(index.names),
        "dtype": str(index.dtype) if index.nlevels == 1 else None,
    }


def _indexFromJson(payload):
    """Rebuild an index written by :func:`_indexToJson`."""
    names = payload["names"]
    if len(names) > 1:
        return pd.MultiIndex.from_tuples(
            [tuple(entry) for entry in payload["values"]], names=names
        )
    index = pd.Index(payload["values"], name=names[0])
    if payload["dtype"] is not None and str(index.dtype) != payload["dtype"]:
        index = index.astype(payload["dtype"])
    return index


def _frameToJson(frame):
    """Encode a DataFrame with its index, columns and column dtypes."""
    return {
        "index": _indexToJson(frame.index),
        "columns": _indexToJson(frame.columns),
        "dtypes": frame.dtypes.astype(str).tolist(),
        # a missing value is written as null, whatever its type
        "data": frame.astype(object).where(frame.notna(), None).values.tolist(),
    }


def _frameFromJson(payload):
    """Rebuild a DataFrame written by :func:`_frameToJson`.

    JSON keeps each cell's number, bool, string or null. The column dtypes are
    set from the written ones: inferring them would e.g. turn an object column
    holding only numbers into int64.
    """
    dtypes = payload["dtypes"]
    # positional column labels, so that duplicate column names cannot clash
    frame = pd.DataFrame(
        payload["data"],
        index=_indexFromJson(payload["index"]),
        columns=range(len(dtypes)),
        dtype=object,
    )
    frame = frame.astype(dict(enumerate(dtypes)))
    frame.columns = _indexFromJson(payload["columns"])
    return frame


def encodeTableAttribute(value):
    """Encode a table esM attribute as a JSON string.

    :param value: a DataFrame, or a dict of DataFrames (or None) keyed by
        investment period
    :type value: pd.DataFrame or dict

    :return: JSON string that :func:`decodeTableAttribute` reads back
    :rtype: string
    """
    if isinstance(value, pd.DataFrame):
        payload = {"frame": _frameToJson(value)}
    else:
        # a list of pairs, not a JSON object, keeps the key types (e.g. int years)
        payload = {
            "perInvestmentPeriod": [
                [ip, None if frame is None else _frameToJson(frame)]
                for ip, frame in value.items()
            ]
        }
    return json.dumps(payload, default=_jsonDefault)


def decodeTableAttribute(value):
    """Read a table esM attribute written by :func:`encodeTableAttribute`.

    :param value: the attribute value. Datasets that were not written to a file
        (e.g. from writeEnergySystemModelToDatasets) still hold the DataFrame or
        dict itself, which is returned unchanged.

    :return: a DataFrame, or a dict of DataFrames (or None) keyed by investment period
    """
    if not isinstance(value, str):
        return value
    payload = json.loads(value)
    if "frame" in payload:
        return _frameFromJson(payload["frame"])
    return {
        ip: None if frame is None else _frameFromJson(frame)
        for ip, frame in payload["perInvestmentPeriod"]
    }


def addTableAttributeToXarray(xarray_dataset, attr_name, value):
    """Replace a table esM attribute of an xarray dataset by its JSON encoding.

    :param xarray_dataset: dataset whose attributes are written to
    :type xarray_dataset: xr.Dataset

    :param attr_name: name of the esM attribute, e.g. "componentLimit"
    :type attr_name: string

    :param value: value of the attribute, see :func:`isTableAttribute`
    :type value: pd.DataFrame or dict
    """
    xarray_dataset.attrs[attr_name] = encodeTableAttribute(value)
    registry = xarray_dataset.attrs.get(TABLE_ATTRIBUTE_REGISTRY, [])
    # netCDF reads a one-element list attribute back as a bare string
    registry = [registry] if isinstance(registry, str) else list(registry)
    xarray_dataset.attrs[TABLE_ATTRIBUTE_REGISTRY] = sorted(set(registry) | {attr_name})


def extractTableAttributesFromXarray(attrs):
    """Read every table esM attribute back from the attributes of an xarray dataset.

    This is the inverse of :func:`addTableAttributeToXarray`. Which attributes to
    read is taken from the registry attribute the write side leaves behind, so a
    new DataFrame argument on EnergySystemModel needs no change here.

    :param attrs: attributes of the read dataset
    :type attrs: dict

    :return: the table attributes per name, and the attribute keys that were
        consumed and have to be dropped
    :rtype: tuple of a dict and a list of strings
    """
    registry = attrs.get(TABLE_ATTRIBUTE_REGISTRY, [])
    attributeNames = [registry] if isinstance(registry, str) else list(registry)
    tables = {name: decodeTableAttribute(attrs[name]) for name in attributeNames}
    consumedKeys = [TABLE_ATTRIBUTE_REGISTRY, *attributeNames]

    legacyKeys = [
        key for key in attrs if key.startswith(_LEGACY_TABLE_ATTRIBUTE_PREFIXES)
    ]
    if legacyKeys:
        warnings.warn(
            "The file stores balanceLimit or pathwayBalanceLimit in a format that "
            "cannot be read back (#914). They are read as None.",
            stacklevel=2,
        )
        consumedKeys.extend(legacyKeys)
    return tables, consumedKeys


def getFromDict(dataDict, mapList):
    """Get value from a dict by a list, which contains the dict keys.

    e.g. for dict={'a': {'b': 1}} with mapList ['a','b'] the function returns 1

    :param dataDict: nested dict, e.g. {'a': {'b'}
    :type dataDict: dict

    :param mapList: list with dictionary keys
    :type mapList: list
    """
    return reduce(operator.getitem, mapList, dataDict)


def setInDict(dataDict, mapList, value):
    """Set a value in a nested dict, where mapList contains the dict keys.

    e.g. for dict={'a': {'b': 1}} with mapList ['a','b'] and value 2, the function sets dict={'a': {'b': 2}}

    :param dataDict: nested dict, e.g. {'a': {'b'}
    :type dataDict: dict

    :param mapList: list with dictionary keys
    :type mapList: list
    """
    getFromDict(dataDict, mapList[:-1])[mapList[-1]] = value


def getKeyHierarchyOfNestedDict(
    variable_description,
):
    """Get a list of dictionary keys for a nested dict from the variable description.

    e.g. 'processedCapacityMax.0.1' leads to ['processedCapacityMax', 0, 1]

    :param variable_description: variable description
    :type variable_description: str
    """
    if variable_description.count(".") == 0:
        key_list = [variable_description]
    elif variable_description.count(".") >= 1:
        key_list = variable_description.split(".")

    # for (commis, ip) dependency: string to tuple
    key_list = [eval(x) if x.startswith("(") else x for x in key_list]

    # for ip: string of digits to ints
    key_list = [
        int(x) if (not isinstance(x, tuple) and x.isdigit()) else x for x in key_list
    ]

    return key_list  # noqa: RET504


def getListsOfKeyPathsInNestedDict(data_dict, variable_name):
    """Get a list of all paths in a nested dict, starting after the variable_name,
    until the next value is not a dict anymore.

    e.g. variable_name='a' and data_dict ={
        'a': {
            'b':{'c':1},
            'f':{'g':1}
        }
        returns: [['b','c'],['f','g']]

    :param data_dict: dict with data
    :type data_dict: dict

    :param variable_name: name of variable, as key in the dict
    :type variable_name: string or int
    """
    if isinstance(data_dict[variable_name], dict):
        key_lists_in_nested_dict = []
        # either for ip dependency or for commodity conversion factors
        for key1, data1 in data_dict[variable_name].items():
            if isinstance(data1, dict):
                # for commodity conversion factors which are ip depending -> 3 levels
                # {"commodityConversionFactors":{ip:{"electricity":1,"hydrogen":1}}}}}
                for key2, data2 in data1.items():
                    if isinstance(data2, dict):
                        # for commodity conversion factors of flexible conversion components
                        # which are ip depending -> 4 levels
                        # {"commodityConversionFactors":{ip:{"group1":{"electricity":1,"hydrogen":1}}}}}}
                        for key3, data3 in data2.items():
                            key_lists_in_nested_dict.append(
                                [variable_name, key1, key2, key3]
                            )
                    else:
                        key_lists_in_nested_dict.append([variable_name, key1, key2])
            else:
                key_lists_in_nested_dict.append([variable_name, key1])
        return key_lists_in_nested_dict
    return [[variable_name]]


def transform1dSeriesto2dDataFrame(series, locations):
    """Expand pandas Series into a pandas DataFrame.

    :param series: the series that need to be converted
    :type series: pd.Series

    :param locations: sorted esM locations
    :type locations: list

    :return: df - converted pandas DataFrame

    """
    values = np.zeros((len(locations), len(locations)))

    df = pd.DataFrame(values, columns=locations, index=locations)

    for row in series.items():
        # Separate loc1_loc2
        loc = ""

        for n in range(len(row[0])):
            loc += row[0][n]
            if (loc in locations) & (row[0][n + 1] == "_"):
                id_1, id_2 = row[0][: n + 1], row[0][n + 2 :]
                break
        df.loc[id_1, id_2] = row[1]

    return df


class PowerDict(dict):
    """Dictionary with additional functions.
    Helps in creating nested dictionaries on the fly.
    """

    def __init__(self, parent=None, key=None):
        self.parent = parent
        self.key = key

    def __missing__(self, key):
        """Creation of subdictionaries on fly."""
        self[key] = PowerDict(self, key)
        return self[key]

    def append(self, item):
        """Additional append function for lists in dict."""
        self.parent[self.key] = [item]

    def __setitem__(self, key, val):
        dict.__setitem__(self, key, val)
        if isinstance(val, PowerDict):
            val.parent = self
            val.key = key


def _leafToIndexedData(data, classname, component, _mapC_dict, locations):
    """Convert a single component_dict leaf into a prefix and a pandas object
    (or constant) indexed with named dimensions, ready for ``.to_xarray()``.

    The prefix encodes the target xarray layout and mirrors the dispatch on the
    read side (see ``convertDatasetsToEnergySystemModel``):

        - "0d_": dimensionless constant
        - "1d_": one spatial dimension (space)
        - "2d_": two spatial dimensions (space, space_2) - Transmission
        - "ts_": regional time series (time, space[, space_2])

    :param data: the leaf value (pd.DataFrame, pd.Series or a constant)

    :param classname: component class name
    :type classname: str

    :param component: component name
    :type component: str

    :param _mapC_dict: mapping of Transmission component -> location tuple lookup
    :type _mapC_dict: dict

    :param locations: sorted esM locations
    :type locations: list

    :return: (prefix, indexed_data), where indexed_data is a pd.Series for the
        1d/2d/ts cases or the raw constant for the 0d case
    """
    isTransmission = classname in ["Transmission", "LinearOptimalPowerFlow"]

    # regional time series (time, space) - or (time, space, space_2) for Transmission
    if isinstance(data, pd.DataFrame):
        multi_index_dataframe = data.stack(future_stack=True).dropna()
        if "Period" in multi_index_dataframe.index.names:
            multi_index_dataframe = multi_index_dataframe.droplevel(0)

        multi_index_dataframe.index = multi_index_dataframe.index.set_names(
            "time", level=0
        )
        multi_index_dataframe.index = multi_index_dataframe.index.set_names(
            "space", level=1
        )

        if isTransmission:
            # use _mapC to split the packed loc1_loc2 index into two dimensions
            space_index = multi_index_dataframe.index.get_level_values("space")
            time_index = multi_index_dataframe.index.get_level_values("time")
            space_index_split = [_mapC_dict[component][idx] for idx in space_index]
            multi_index_dataframe.index = pd.MultiIndex.from_tuples(
                [
                    (
                        time_index[i],
                        space_index_split[i][0],
                        space_index_split[i][1],
                    )
                    for i in range(len(space_index_split))
                ],
                names=["time", "space", "space_2"],
            )
        return "ts_", multi_index_dataframe

    if isinstance(data, pd.Series):
        if isTransmission:
            # 2d (space, space_2): series indices are packed like loc1_loc2
            df = transform1dSeriesto2dDataFrame(data, locations)
            multi_index_dataframe = df.stack(future_stack=True).dropna()
            multi_index_dataframe.index = multi_index_dataframe.index.set_names(
                ["space", "space_2"]
            )
            return "2d_", multi_index_dataframe

        if set(data.index.values).issubset(set(locations)):
            # 1d (space)
            return "1d_", data.rename_axis("space")

        # time series (time) - unique to single node esM models, expand to (time, space)
        series = data.rename_axis("time")
        series = pd.concat({locations[0]: series}, names=["space"])
        series = series.reorder_levels(["time", "space"])
        return "ts_", series

    # dimensionless constant
    return "0d_", data


def convertComponentDictToXarrayDict(component_dict, _mapC_dict, locations):
    """Convert component_dict into a nested dict of per-component xarray datasets.

    For every (class, component) the leaves of the nested component_dict are
    converted - each into a single named xarray variable - and merged into one
    xr.Dataset. This is the inverse of ``convertDatasetsToEnergySystemModel``.

    :param component_dict: dictionary containing information about the esM instance's components
    :type component_dict: dict

    :param _mapC_dict: mapping of Transmission component -> location tuple lookup
    :type _mapC_dict: dict

    :param locations: sorted esM locations
    :type locations: list

    :return: {classname: {component: xr.Dataset}}
    :rtype: dict
    """
    xr_dss = {}
    for classname in component_dict:
        xr_dss[classname] = {}
        for component in component_dict[classname]:
            data_arrays = []
            for variable_description in component_dict[classname][component].keys():
                # a single variable may expand into several leaves (e.g. ip- or
                # commodity-dependent commodityConversionFactors)
                key_lists = getListsOfKeyPathsInNestedDict(
                    component_dict[classname][component],
                    variable_name=variable_description,
                )
                for key_list in key_lists:
                    variable_name = ".".join(map(str, key_list))
                    data = getFromDict(component_dict[classname][component], key_list)

                    prefix, indexed_data = _leafToIndexedData(
                        data, classname, component, _mapC_dict, locations
                    )

                    if isinstance(indexed_data, pd.Series):
                        data_array = indexed_data.sort_index().to_xarray()
                    else:
                        data_array = xr.DataArray(indexed_data)
                    # collapse length-1 dimensions (e.g. space for single-location
                    # components) into scalar coordinates, as the read side expects
                    data_array = data_array.squeeze()
                    data_array.name = f"{prefix}{variable_name}"
                    data_arrays.append(data_array)

            # outer-join all per-variable DataArrays into the component dataset
            xr_dss[classname][component] = xr.merge(data_arrays, compat="no_conflicts")

    return xr_dss


def processXarrayAttributes(xarray_dataset):
    """Convert non-serializable data types such as sets, dicts, bools, pandas DataFrames/Series, and NoneType to lists
    or strings when saving, and convert them back to their original formats when setting up the esM instance.

    :param xarray_dataset: The xarray datasets holding all data required to set up an esM instance.
    :type xarray_dataset: Dict[xr.Dataset]

    :return: xarray_dataset
    """
    _xarray_dataset = (
        xarray_dataset.copy()
    )  # Copying to avoid errors due to change of size during iteration

    dot_attrs_dict = PowerDict()
    keys_to_delete = []

    # STEP 1. Rebuild the table attributes, which were written as JSON strings,
    # and take them out of the way
    table_attrs, table_keys = extractTableAttributesFromXarray(_xarray_dataset.attrs)
    keys_to_delete.extend(table_keys)
    consumed_keys = set(table_keys)

    # STEP 2. Loop through the remaining attributes and convert datatypes,
    # or append to dot_attrs_dict for conversion in a later step
    for attr_name, attr_value in _xarray_dataset.attrs.items():
        if attr_name in consumed_keys:
            continue
        if attr_name in ["locations", "commodities"] and isinstance(attr_value, str):
            xarray_dataset.attrs[attr_name] = set([attr_value])
        if attr_name in ["commodityUnitsDict"] and isinstance(attr_value, str):
            [k, v] = attr_value.split(" : ")
            _dict = {k: v}
            xarray_dataset.attrs[attr_name] = _dict

        elif isinstance(attr_value, list):
            # If its a "flattened" list, convert it to dict
            if all(":" in v for v in attr_value):
                _dict = {}
                for item in attr_value:
                    [k, v] = item.split(" : ")
                    _dict.update({k: v})

                xarray_dataset.attrs[attr_name] = _dict

            # Otherwise, convert it to set
            else:
                xarray_dataset.attrs[attr_name] = set(attr_value)

        # netCDF returns numbers as numpy scalars. Convert them to Python numbers, keeping
        # floats as floats (e.g. hoursPerTimeStep=0.25).
        elif isinstance(attr_value, np.integer):
            xarray_dataset.attrs[attr_name] = int(attr_value)
        elif isinstance(attr_value, np.floating):
            xarray_dataset.attrs[attr_name] = float(attr_value)

        # convert string values
        elif isinstance(attr_value, str):
            if attr_value == "None":
                xarray_dataset.attrs[attr_name] = None

            elif attr_value == "True":
                xarray_dataset.attrs[attr_name] = True

            elif attr_value == "False":
                xarray_dataset.attrs[attr_name] = False

        # if there is a . in attr_name, collect the values in dot_attrs_dict
        # to reconstruct pandas series or df later
        if "." in attr_name:
            [new_attr_name, sub_attr_name] = attr_name.split(".")
            dot_attrs_dict[new_attr_name][sub_attr_name] = attr_value

            keys_to_delete.append(attr_name)

    # STEP 3. Reconstruct pandas series or df for each item in dot_attrs_dict
    if len(dot_attrs_dict) > 0:
        for new_attr_name, new_attr_dict in dot_attrs_dict.items():
            if all(
                [
                    isinstance(value, np.ndarray)
                    for value in list(new_attr_dict.values())
                ]
            ):
                data = np.stack(new_attr_dict.values())
                columns = sorted(xarray_dataset.attrs["locations"])
                index = new_attr_dict.keys()

                df = pd.DataFrame(data, columns=columns, index=index)

                xarray_dataset.attrs.update({new_attr_name: df})

            else:
                series = pd.Series(new_attr_dict)
                xarray_dataset.attrs.update({new_attr_name: series})

        # cleaning up the many keys
    for key in keys_to_delete:
        xarray_dataset.attrs.pop(key, None)

    xarray_dataset.attrs.update(table_attrs)

    return xarray_dataset


def addTimeSeriesVariableToDict(
    component_dict, comp_var_xr, component, variable, drop_component=True
):
    """Convert the time series variable data to required format and add it to component_dict.

    :param component_dict: The dict to which the variable data needs to be added
    :type component_dict: dict

    :param comp_var_xr: The xarray DataArray that holds the data
    :type comp_var_xr: xr.DataArray

    :param component: The component name corresponding to the variable
    :type component: string

    :param variable: The variable name
    :type variable: string

    :return: component_dict
    """
    if "time" not in comp_var_xr.dims:
        # The writer squeezes dimensions of length 1, so in a model with one time step
        # "time" is only a scalar coordinate. Restore it as a dimension.
        comp_var_xr = comp_var_xr.expand_dims("time")
    if len(comp_var_xr.space.dims) == 0:
        # to_series names the series after the netCDF variable (e.g. ts_operationRateFix);
        # the series the user passed has no name.
        df = comp_var_xr.to_series().rename(None)
    elif drop_component:
        df = comp_var_xr.drop("component").to_dataframe().unstack(level=1)
    elif "space_2" in comp_var_xr.dims:
        df = comp_var_xr.to_dataframe().squeeze()
        # merge space and space_2 levels
        space_index = df.index.get_level_values("space")
        space_2_index = df.index.get_level_values("space_2")
        new_space_index = [
            f"{space_index[i]}_{space_2_index[i]}" for i in range(len(space_index))
        ]
        df.index = pd.MultiIndex.from_tuples(
            [
                (df.index.get_level_values("time")[i], new_space_index[i])
                for i in range(len(new_space_index))
            ],
            names=["time", "space"],
        )
        df = df.unstack()
        df = df.dropna(axis=1, how="all")
    else:
        df = comp_var_xr.to_dataframe().unstack(level=1)

    if isinstance(df, pd.DataFrame) and "space_2" not in comp_var_xr.dims:
        if len(df.columns) > 1:
            df.columns = df.columns.droplevel(0)

    class_name = component.split("; ")[0]
    comp_name = component.split("; ")[1]

    key_list = getKeyHierarchyOfNestedDict(variable)

    key_list[0] = key_list[0][3:]

    # update the dict value
    setInDict(component_dict[class_name][comp_name], key_list, df.sort_index())

    # NOTE: Thanks to PowerDict(), the nested dictionaries need not be created before adding the data.

    return component_dict


def add2dVariableToDict(
    component_dict, comp_var_xr, component, variable, drop_component=True
):
    """Convert the 2d variable data to required format and add it to component_dict.

    :param component_dict: The dict to which the variable data needs to be added
    :type component_dict: dict

    :param comp_var_xr: The xarray DataArray that holds the data
    :type comp_var_xr: xr.DataArray

    :param component: The component name corresponding to the variable
    :type component: string

    :param variable: The variable name
    :type variable: string

    :return: component_dict
    """
    if drop_component:
        series = (
            comp_var_xr.drop("component")
            .to_dataframe()
            .stack(level=0, future_stack=True)
        )
    else:
        series = comp_var_xr.to_dataframe().stack(level=0, future_stack=True)
    series.index = series.index.droplevel(level=2).map("_".join)

    # NOTE: In FINE, a check is made to make sure that locationalEligibility indices matches indices of other
    # attributes. Removing 0 values ensures the match. If all are 0s, empty series is fed in, leading to error.
    # Therefore, if series is empty, the variable is not added.
    # NaN values are kept: the writer fills location pairs without a connection with 0, so NaN only
    # appears for a connection with a NaN value, e.g. in an investment period without capacityFix.
    series = series[(series > 0) | series.isna()]

    if not len(series.index) == 0:
        class_name = component.split("; ")[0]
        comp_name = component.split("; ")[1]

        key_list = getKeyHierarchyOfNestedDict(variable)
        key_list[0] = key_list[0][3:]

        setInDict(component_dict[class_name][comp_name], key_list, series.sort_index())

    return component_dict


def add1dVariableToDict(
    component_dict,
    comp_var_xr,
    component,
    variable,
    drop_component=True,
    locations=None,
):
    """Convert the 1d variable data to required format and add it to component_dict.

    :param component_dict: The dict to which the variable data needs to be added
    :type component_dict: dict

    :param comp_var_xr: The xarray DataArray that holds the data
    :type comp_var_xr: xr.DataArray

    :param component: The component name corresponding to the variable
    :type component: string

    :param variable: The variable name
    :type variable: string

    :param locations: locations of the model. Needed for a single-location model whose
        value has lost its ``space`` coordinate (see below).
        |br| * the default value is None
    :type locations: set of strings

    :return: component_dict
    """
    if len(comp_var_xr.dims) == 0:
        # Single-location models store the values as scalars, with the location as a scalar
        # "space" coordinate. xarray drops that coordinate when the component's dataset holds
        # a variable with other "space" values (the x/y columns of a part-load curve), so
        # the value then belongs to the model's only location.
        if "space" in comp_var_xr.coords:
            location = comp_var_xr.space.item()
        elif locations is not None and len(locations) == 1:
            location = next(iter(locations))
        else:
            raise ValueError(
                f"Cannot tell the location of '{variable}' of '{component}': the value "
                "has no 'space' coordinate."
            )
        series = pd.Series([comp_var_xr.item()], index=[location])
    elif drop_component:
        series = comp_var_xr.drop("component").to_dataframe().unstack(level=0)
        series.index = series.index.droplevel(level=0)
    else:
        # Drop scalar coordinates (e.g. "time" in a model with one time step), which
        # to_dataframe would add as columns.
        series = comp_var_xr.reset_coords(drop=True).to_dataframe().unstack(level=0)
        series.index = series.index.droplevel(level=0)

    class_name = component.split("; ")[0]
    comp_name = component.split("; ")[1]

    key_list = getKeyHierarchyOfNestedDict(variable)
    key_list[0] = key_list[0][3:]

    setInDict(component_dict[class_name][comp_name], key_list, series.sort_index())

    return component_dict


def add0dVariableToDict(component_dict, comp_var_xr, component, variable):
    """Convert the dimensionless variable data to required format and add it to component_dict.

    :param component_dict: The dict to which the variable data needs to be added
    :type component_dict: dict

    :param comp_var_xr: The xarray DataArray that holds the data
    :type comp_var_xr: xr.DataArray

    :param component: The component name corresponding to the variable
    :type component: string

    :param variable: The variable name
    :type variable: string

    :return: component_dict
    """
    var_value = comp_var_xr.values

    if (
        var_value.dtype == "int8"
    ):  # NOTE: when saving to netcdf, the bool values are changed to int8 sometimes
        var_value = var_value.astype("bool")

    # a dimensionless attribute whose value is a list, such as componentLimitID,
    # is stored as a one-dimensional array. It has no scalar to unwrap and no
    # empty-string case to skip.
    if var_value.ndim > 0:
        class_name, comp_name = component.split("; ")
        key_list = getKeyHierarchyOfNestedDict(variable)
        key_list[0] = key_list[0][3:]
        setInDict(component_dict[class_name][comp_name], key_list, var_value.tolist())
        return component_dict

    if (
        not var_value == ""
    ):  # NOTE: when saving to netcdf, the nans in string arrays are converted
        # to empty string (''). These need to be skipped.

        class_name = component.split("; ")[0]
        comp_name = component.split("; ")[1]

        key_list = getKeyHierarchyOfNestedDict(variable)
        key_list[0] = key_list[0][3:]

        # NaN is restored as None: the writer writes unset entries of nested
        # parameters as None, which NetCDF stores as NaN
        value = None if pd.isnull(var_value) else var_value.item()

        setInDict(component_dict[class_name][comp_name], key_list, value)

    return component_dict


def meltConnectionColumns(sub):
    """Turn a 2-dim ``(Component, locationIn) x locationOut`` frame (no time axis) into the
    1-dim companion shape ``Component x "locationIn_locationOut"`` used e.g. by
    ``ComponentModel._rawResults1dim`` (connection strings following
    ``ComponentModel._connectionLocationMap``'s ``"locIn_locOut"`` convention).

    :param sub: frame with a ``(Component, locationIn)`` index and ``locationOut`` columns.
    :type sub: pandas.DataFrame

    :return: frame indexed by ``Component`` with one column per connection string that
        holds a value (column axis named ``location``, as in the frames ``optimize()``
        builds).
    :rtype: pandas.DataFrame
    """
    # dropna: pandas 3 keeps NaN cells when stacking, which would add a column for every
    # location pair, including (loc, loc), that has no connection.
    stacked = sub.stack().dropna()
    locIn = stacked.index.get_level_values("locationIn").astype(str)
    locOut = stacked.index.get_level_values("locationOut").astype(str)
    connection = locIn + "_" + locOut
    component = stacked.index.get_level_values("Component")
    return pd.Series(
        stacked.values,
        index=pd.MultiIndex.from_arrays(
            [component, connection], names=["Component", "location"]
        ),
    ).unstack("location")


def mergeConnectionIndexLevels(frame):
    """Merge a time-dependent frame's ``locationIn``/``locationOut`` index levels into a
    single ``"locationIn_locationOut"`` connection-string level, keeping any other levels
    (e.g. ``component``) and the ``time`` columns untouched. Used to derive the 1-dim
    companion of a 2-dim time-dependent raw result (e.g. transmission's ``operation``).

    :param frame: frame with ``locationIn``/``locationOut`` among its index levels.
    :type frame: pandas.DataFrame

    :return: frame with ``locationIn``/``locationOut`` replaced by a single ``connection``
        level, in the position ``locationIn`` used to occupy.
    :rtype: pandas.DataFrame
    """
    names = list(frame.index.names)
    pos = names.index("locationIn")
    locIn = frame.index.get_level_values("locationIn").astype(str)
    locOut = frame.index.get_level_values("locationOut").astype(str)
    connection = locIn + "_" + locOut
    keepNames = [n for n in names if n not in ("locationIn", "locationOut")]
    arrays = [frame.index.get_level_values(n) for n in keepNames]
    arrays.insert(pos, connection)
    newNames = keepNames.copy()
    newNames.insert(pos, "connection")
    return frame.set_axis(pd.MultiIndex.from_arrays(arrays, names=newNames), axis=0)


def getShadowPriceXarray(esM, constraint_str="commodityBalanceConstraint"):
    """Retrieve shadow prices (dual values) for a specified constraint from the energy system model
    and return them as an xarray DataArray.

    The function handles fetching dual values for each investment period, processing them
    (including expanding time series if aggregated), and combining them into a single
    DataArray with dimensions for component, space, time, and investment period.

    :param esM: considered energy system model
    :type esM: EnergySystemModel class instance

    :param constraint_str: The name of the constraint in the Pyomo model (esM.pyM) to retrieve.
                           Defaults to "commodityBalanceConstraint".
    :type constraint_str: str, optional

    :return: An xarray DataArray containing the shadow prices, or None if retrieval fails.
             Typical dimensions: (component, space, time, ip).

    :rtype: xarray.DataArray or None
    :raises ValueError: If the constraint_str does not exist in the model.
    """

    def get_sp_xr(esM, ip=0, constraint_str="commodityBalanceConstraint"):
        # Helper function to process a single investment period

        # Verify constraint existence in the Pyomo model
        if not hasattr(esM.pyM, constraint_str):
            raise ValueError(f"Constraint '{constraint_str}' not found in model.")

        sp = getShadowPrices(
            esM,
            getattr(esM.pyM, constraint_str),
            ip=ip,
            dualValues=None,
            hasTimeSeries=True,
            periodOccurrences=esM.periodOccurrences,
            periodsOrder=esM.periodsOrder,
        )
        sp_xr = sp.to_xarray()

        # Rename dimensions from pandas default (level_0, ...) to meaningful names.
        # This mapping assumes the constraint index structure is (Component, Location, Time).
        rename_dict = {"level_0": "component", "level_1": "space", "level_2": "time"}
        # Only rename dimensions that actually exist in the result to avoid KeyErrors
        rename_dict = {k: v for k, v in rename_dict.items() if k in sp_xr.dims}

        sp_xr = sp_xr.rename(rename_dict)

        # Expand with investment period dimension. Here we use the investmentPeriodNames instead of the internal ip index.
        sp_xr = sp_xr.expand_dims(ip=[esM.investmentPeriodNames[ip]])
        return sp_xr

    sp_xr = None
    # Loop over investment periods to gather data for all periods
    for ip in range(len(esM.investmentPeriods)):
        sp_xr_ip = get_sp_xr(esM, ip=ip, constraint_str=constraint_str)

        if sp_xr_ip is not None:
            if sp_xr is None:
                # Initialize result with the first period found
                sp_xr = sp_xr_ip
            else:
                # Concatenate subsequent periods
                sp_xr = xr.concat([sp_xr, sp_xr_ip], dim="ip")
    # add constraint_str as attribute
    if sp_xr is not None:
        sp_xr.attrs["constraint"] = constraint_str

    return sp_xr

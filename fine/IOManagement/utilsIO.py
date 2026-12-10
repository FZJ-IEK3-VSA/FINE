import json

import numpy as np
import pandas as pd
import xarray as xr
from functools import reduce  # forward compatibility for Python 3
import operator
from fine.IOManagement.standardIO import getShadowPrices


# A netCDF attribute cannot hold a DataFrame, so an EnergySystemModel argument
# that is one is written as a string attribute per index entry plus the column
# names, the column dtypes and the index. On read it is rebuilt from exactly
# those parts. The names of the attributes written that way are listed in this
# attribute, so the read side does not have to know them in advance.
DATAFRAME_ATTRIBUTE_REGISTRY = "_dataframeAttributes"

# fallback registry for files written before DATAFRAME_ATTRIBUTE_REGISTRY existed
DATAFRAME_ESM_ATTRIBUTES = ("balanceLimit",)

# separator between the levels of a MultiIndex entry in an attribute name.
# componentLimitEligibility2dim is indexed by (locFrom, locTo) connections.
_INDEX_LEVEL_SEPARATOR = " -> "

# values a None or a NaN turns into once the row is stringified for netCDF
_MISSING_VALUE_STRINGS = ("None", "nan", "NaN", "NaT", "<NA>", "")


def _asList(value):
    """Read a netCDF attribute back as a list.

    netCDF collapses a one-element array attribute to a scalar on read, so a
    one-column DataFrame would come back as a bare string. Wrap such a value
    instead of letting ``list()`` split it into characters.

    :param value: attribute value as read from the file
    :type value: string, numpy array or list

    :return: the value as a list
    :rtype: list
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [] if value == "" else [value]
    return list(value)


def encodeDataFrameAttributeIndex(index):
    """Encode the index of a DataFrame esM attribute as a list of strings.

    :param index: index of the DataFrame
    :type index: pd.Index or pd.MultiIndex

    :return: one string per index entry, in the order of the index
    :rtype: list of strings
    """
    if isinstance(index, pd.MultiIndex):
        return [
            _INDEX_LEVEL_SEPARATOR.join(str(level) for level in entry)
            for entry in index
        ]
    return [str(entry) for entry in index]


def decodeDataFrameAttributeIndex(encodedIndex, nlevels):
    """Rebuild the index of a DataFrame esM attribute from its encoded form.

    :param encodedIndex: index entries as written by encodeDataFrameAttributeIndex
    :type encodedIndex: list of strings

    :param nlevels: number of index levels, 1 for a flat index
    :type nlevels: int

    :return: the rebuilt index
    :rtype: pd.Index or pd.MultiIndex
    """
    if nlevels > 1:
        return pd.MultiIndex.from_tuples(
            [tuple(entry.split(_INDEX_LEVEL_SEPARATOR)) for entry in encodedIndex]
        )
    return pd.Index(list(encodedIndex))


def addDataFrameAttributeToXarray(xarray_dataset, attr_name, dataframe):
    """Write one DataFrame esM attribute into the attributes of an xarray dataset.

    The DataFrame is split into one attribute per index entry, holding that row as
    an array of strings, plus the column names, the column dtypes and the encoded
    index. The original attribute is removed.

    :param xarray_dataset: dataset whose attributes are written to
    :type xarray_dataset: xr.Dataset

    :param attr_name: name of the esM attribute, e.g. "balanceLimit"
    :type attr_name: string

    :param dataframe: value of the attribute
    :type dataframe: pd.DataFrame
    """
    # keep the column order: it is written out explicitly, and a DataFrame that
    # comes back with its columns reordered does not compare equal to the original
    _df = dataframe
    encodedIndex = encodeDataFrameAttributeIndex(_df.index)
    for encodedEntry, (_, row) in zip(encodedIndex, _df.iterrows()):
        xarray_dataset.attrs[f"{attr_name}.{encodedEntry}"] = row.to_numpy().astype(str)
    xarray_dataset.attrs[f"{attr_name}_columns"] = _df.columns.tolist()
    xarray_dataset.attrs[f"{attr_name}_dtypes"] = _df.dtypes.astype(str).tolist()
    # an empty list is not a valid netCDF attribute, so an empty DataFrame is
    # written as an empty string and read back as an empty DataFrame
    xarray_dataset.attrs[f"{attr_name}_index"] = encodedIndex or ""
    xarray_dataset.attrs[f"{attr_name}_index_nlevels"] = _df.index.nlevels
    registry = list(xarray_dataset.attrs.get(DATAFRAME_ATTRIBUTE_REGISTRY, []))
    xarray_dataset.attrs[DATAFRAME_ATTRIBUTE_REGISTRY] = sorted(
        set(registry) | {attr_name}
    )
    del xarray_dataset.attrs[attr_name]


def extractDataFrameAttributesFromXarray(attrs):
    """Rebuild every DataFrame esM attribute from the attributes of an xarray dataset.

    This is the inverse of :func:`addDataFrameAttributeToXarray`. Which attributes
    to rebuild is read from the registry attribute the write side leaves behind, so
    that a new DataFrame argument on EnergySystemModel needs no change here.

    :param attrs: attributes of the read dataset
    :type attrs: dict

    :return: the rebuilt DataFrames per attribute name, and the attribute keys
        that were consumed and have to be dropped
    :rtype: tuple of a dict and a list of strings
    """
    dataframes = {}
    consumedKeys = [DATAFRAME_ATTRIBUTE_REGISTRY]
    if DATAFRAME_ATTRIBUTE_REGISTRY in attrs:
        attributeNames = _asList(attrs[DATAFRAME_ATTRIBUTE_REGISTRY])
    else:
        attributeNames = DATAFRAME_ESM_ATTRIBUTES
    for attr_name in attributeNames:
        columnsKey = f"{attr_name}_columns"
        if columnsKey not in attrs:
            continue

        columns = _asList(attrs[columnsKey])
        dtypes = _asList(attrs.get(f"{attr_name}_dtypes"))
        nlevels = int(attrs.get(f"{attr_name}_index_nlevels", 1))
        rowPrefix = f"{attr_name}."

        # older files carry no _index attribute; fall back to the row keys
        if f"{attr_name}_index" in attrs:
            encodedIndex = _asList(attrs[f"{attr_name}_index"])
        else:
            encodedIndex = sorted(
                key[len(rowPrefix) :] for key in attrs if key.startswith(rowPrefix)
            )

        consumedKeys.extend(
            [
                columnsKey,
                f"{attr_name}_dtypes",
                f"{attr_name}_index",
                f"{attr_name}_index_nlevels",
            ]
        )
        consumedKeys.extend(rowPrefix + entry for entry in encodedIndex)

        data = [_asList(attrs[rowPrefix + entry]) for entry in encodedIndex]
        df = pd.DataFrame(
            data=data,
            index=decodeDataFrameAttributeIndex(encodedIndex, nlevels),
            columns=columns,
        )
        for column, dtype in zip(df.columns, dtypes):
            if dtype == "bool":
                # astype(bool) on a string is True for every non-empty string,
                # so "False" would come back as True
                df[column] = df[column] == "True"
            elif dtype == "object":
                # a None or a NaN became a string on the way out; turn it back,
                # otherwise "None" would read as a set value. The column is
                # cast to object first: pandas 3 reads strings into its "str"
                # dtype, which would store the None as NaN.
                column_values = df[column].astype(object)
                df[column] = column_values.where(
                    ~column_values.isin(_MISSING_VALUE_STRINGS), None
                )
            else:
                df[column] = df[column].astype(dtype)
        dataframes[attr_name] = df
    return dataframes, consumedKeys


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


# Model arguments holding balance limits: a DataFrame, or (balanceLimit only) a dict of
# DataFrames keyed by investment period. They are stored as one JSON attribute each.
BALANCE_LIMIT_ATTRIBUTES = ("balanceLimit", "pathwayBalanceLimit")


def _frameToJson(frame):
    return {
        "index": frame.index.tolist(),
        "columns": frame.columns.tolist(),
        "data": frame.astype(object).where(frame.notna(), None).values.tolist(),
    }


def _frameFromJson(payload):
    frame = pd.DataFrame(
        payload["data"], index=payload["index"], columns=payload["columns"]
    )
    return frame.infer_objects()


def encodeBalanceLimit(value):
    """Encode a balance limit as a netCDF attribute value.

    :param value: ``None``, a DataFrame, or a dict of DataFrames (or ``None``) keyed by
        investment period name.

    :return: ``"None"``, or a JSON string that :func:`decodeBalanceLimit` reads back.
    :rtype: str
    """
    if value is None:
        return "None"
    if isinstance(value, pd.DataFrame):
        return json.dumps({"frame": _frameToJson(value)})
    if isinstance(value, dict):
        return json.dumps(
            {
                "perInvestmentPeriod": [
                    [ip, None if frame is None else _frameToJson(frame)]
                    for ip, frame in value.items()
                ]
            }
        )
    raise TypeError(f"Cannot store a balance limit of type {type(value).__name__}.")


def decodeBalanceLimit(value):
    """Read a balance limit written by :func:`encodeBalanceLimit`.

    Files written before this encoding store a balanceLimit DataFrame row by row;
    :func:`extractDataFrameAttributesFromXarray` rebuilds it, and this function returns
    ``None`` for it. A pathwayBalanceLimit of such a file cannot be read back (#914) and
    is read as ``None``, as before.

    :param value: the attribute value. Datasets that were not written to a file (e.g. from
        ``writeEnergySystemModelToDatasets``) still hold the DataFrame or dict itself.

    :return: ``None``, a DataFrame, or a dict of DataFrames keyed by investment period.
    """
    if isinstance(value, (pd.DataFrame, dict)):
        return value
    if not isinstance(value, str) or not value.startswith("{"):
        return None
    payload = json.loads(value)
    if "frame" in payload:
        return _frameFromJson(payload["frame"])
    return {
        ip: None if frame is None else _frameFromJson(frame)
        for ip, frame in payload["perInvestmentPeriod"]
    }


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

    # STEP 1. Rebuild the DataFrame attributes, which were written as one string
    # attribute per index entry, and take their parts out of the way
    dataframe_attrs, dataframe_keys = extractDataFrameAttributesFromXarray(
        _xarray_dataset.attrs
    )
    keys_to_delete.extend(dataframe_keys)
    consumed_keys = set(dataframe_keys)

    # STEP 2. Loop through the remaining attributes and convert datatypes,
    # or append to dot_attrs_dict for conversion in a later step
    # Balance limits are stored as one JSON attribute each (encodeBalanceLimit).
    # Files written before that store a balanceLimit DataFrame row by row, with its
    # column names and dtypes, which STEP 1 has rebuilt; a pathwayBalanceLimit was
    # written as a Series row by row, which cannot be read back, and is dropped.
    balanceLimits = {
        name: decodeBalanceLimit(_xarray_dataset.attrs.get(name))
        for name in BALANCE_LIMIT_ATTRIBUTES
    }
    for name in BALANCE_LIMIT_ATTRIBUTES:
        if balanceLimits[name] is None and name in dataframe_attrs:
            balanceLimits[name] = dataframe_attrs.pop(name)
    for attr_name in _xarray_dataset.attrs:
        if attr_name.startswith(("balanceLimit.", "balanceLimit_")) or (
            attr_name.startswith("pathwayBalanceLimit.")
        ):
            keys_to_delete.append(attr_name)
    skipped_keys = consumed_keys | set(keys_to_delete) | set(BALANCE_LIMIT_ATTRIBUTES)

    for attr_name, attr_value in _xarray_dataset.attrs.items():
        if attr_name in skipped_keys:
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

    xarray_dataset.attrs.update(dataframe_attrs)
    xarray_dataset.attrs.update(balanceLimits)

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
        df = comp_var_xr.to_series()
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

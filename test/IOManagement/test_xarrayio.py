import inspect
import io
import os
from pathlib import Path

import pytest

import numpy as np
import pandas as pd
from pandas import DataFrame, Series
from pandas.testing import assert_frame_equal, assert_series_equal

from fine.utils import ImplementedSolvers
import fine as fn
import fine.IOManagement.xarrayIO as xrIO
from fine.IOManagement import utilsIO
from fine.IOManagement.dictIO import exportToDict
import xarray as xr


GOLDEN_DIR = Path(__file__).resolve().parents[1] / "data" / "golden"
UPDATE_GOLDEN = os.environ.get("UPDATE_GOLDEN", "").lower() in {"1", "true", "yes"}


def _assert_same_keys(actual, expected, path):
    actual_keys = set(actual.keys())
    expected_keys = set(expected.keys())
    assert actual_keys == expected_keys, (
        f"{path}: different keys\n"
        f"Only in actual: {sorted(actual_keys - expected_keys)}\n"
        f"Only in expected: {sorted(expected_keys - actual_keys)}"
    )


def _assert_attrs_equal(actual_attrs, expected_attrs, path):
    assert dict(actual_attrs) == dict(expected_attrs), (
        f"{path}: different attrs\n"
        f"Actual attrs: {dict(actual_attrs)}\n"
        f"Expected attrs: {dict(expected_attrs)}"
    )


def _assert_data_array_matches(actual, expected, path):
    assert actual.dims == expected.dims, (
        f"{path}: different dimensions\n"
        f"Actual dims: {actual.dims}\n"
        f"Expected dims: {expected.dims}"
    )

    assert actual.dtype == expected.dtype, (
        f"{path}: different dtype\n"
        f"Actual dtype: {actual.dtype}\n"
        f"Expected dtype: {expected.dtype}"
    )

    _assert_attrs_equal(actual.attrs, expected.attrs, f"{path}.attrs")

    if np.issubdtype(actual.dtype, np.number):
        if "StorageModel/Salt caverns (hydrogen)" in path and path.endswith(
            ".data_vars[stateOfChargeOperationVariablesOptimum]"
        ):
            # A lossless cyclic storage can have a free absolute state-of-charge
            # offset. Its trajectory, rather than that solver-dependent offset,
            # is the invariant result.
            actual = actual - actual.isel(time=0)
            expected = expected - expected.isel(time=0)
        xr.testing.assert_allclose(actual, expected, rtol=2e-2, atol=1e-8)
    else:
        xr.testing.assert_identical(actual, expected)


def assert_xarray_dataset_matches(actual, expected, path):
    """Compare two xarray datasets including structure, attrs, dtypes, coords, and values."""
    assert isinstance(actual, xr.Dataset)
    assert isinstance(expected, xr.Dataset)

    assert dict(actual.sizes) == dict(expected.sizes), (
        f"{path}: different sizes\n"
        f"Actual sizes: {dict(actual.sizes)}\n"
        f"Expected sizes: {dict(expected.sizes)}"
    )

    _assert_attrs_equal(actual.attrs, expected.attrs, f"{path}.attrs")

    assert set(actual.coords) == set(expected.coords), (
        f"{path}: different coordinates\n"
        f"Actual coords: {set(actual.coords)}\n"
        f"Expected coords: {set(expected.coords)}"
    )

    for coord in actual.coords:
        _assert_data_array_matches(
            actual.coords[coord],
            expected.coords[coord],
            f"{path}.coords[{coord}]",
        )

    assert set(actual.data_vars) == set(expected.data_vars), (
        f"{path}: different data variables\n"
        f"Actual data variables: {set(actual.data_vars)}\n"
        f"Expected data variables: {set(expected.data_vars)}"
    )

    for variable in actual.data_vars:
        _assert_data_array_matches(
            actual[variable],
            expected[variable],
            f"{path}.data_vars[{variable}]",
        )


def assert_nested_xarray_dict_matches(actual, expected, path="Results"):
    """Recursively compare the nested xarray dictionary returned by readNetCDFToDatasets()."""
    _assert_same_keys(actual, expected, path)

    for key in actual:
        key_path = f"{path}/{key}"
        actual_value = actual[key]
        expected_value = expected[key]

        if isinstance(actual_value, dict):
            assert isinstance(expected_value, dict), f"{key_path}: expected a dict"
            assert_nested_xarray_dict_matches(actual_value, expected_value, key_path)
        else:
            assert_xarray_dataset_matches(actual_value, expected_value, key_path)


# Numeric tolerance for the golden value comparison, per leaf kind.
GOLDEN_TOLERANCE = {
    "frame": {"rtol": 2e-2, "atol": 1e-8},
    "series": {"rtol": 1e-7, "atol": 1e-9},
    "scalar": {"rtol": 0.0, "atol": 0.0},
}

# Columns that describe the leaf itself instead of its position.
GOLDEN_METADATA_COLUMNS = ["kind", "dtype", "index_names", "col_name"]


def _format_label(value):
    """Convert an index or column label into a stable string."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else repr(float(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def _join_names(names):
    """Join index or column level names into one string."""
    return "|".join(_format_label(name) for name in names)


def _index_level_labels(index):
    """Return one formatted label array for every level of an index."""
    if isinstance(index, pd.MultiIndex):
        levels = [index.get_level_values(level) for level in range(index.nlevels)]
    else:
        levels = [index]
    return [
        np.array([_format_label(label) for label in level], dtype=object)
        for level in levels
    ]


def _frame_to_long_table(frame, path):
    """Convert a DataFrame into one row per cell, keeping dtype and level names."""
    values = frame.to_numpy()
    number_of_rows, number_of_columns = values.shape

    table = {}
    for number, level in enumerate(_index_level_labels(frame.index)):
        table[f"index{number}"] = np.repeat(level, number_of_columns)

    column_labels = np.array(
        [_format_label(column) for column in frame.columns], dtype=object
    )
    column_dtypes = np.array([str(dtype) for dtype in frame.dtypes], dtype=object)

    table["col"] = np.tile(column_labels, number_of_rows)
    table["kind"] = "frame"
    table["dtype"] = np.tile(column_dtypes, number_of_rows)
    table["index_names"] = _join_names(frame.index.names)
    table["col_name"] = _join_names(frame.columns.names)
    table["value"] = values.ravel(order="C")

    long_table = pd.DataFrame(table)
    _add_path_columns(long_table, path)
    return long_table


def _series_to_long_table(series, path):
    """Convert a Series into one row per element."""
    table = {}
    for number, level in enumerate(_index_level_labels(series.index)):
        table[f"index{number}"] = level

    table["col"] = ""
    table["kind"] = "series"
    table["dtype"] = str(series.dtype)
    table["index_names"] = _join_names(series.index.names)
    table["col_name"] = ""
    table["value"] = series.to_numpy()

    long_table = pd.DataFrame(table)
    _add_path_columns(long_table, path)
    return long_table


def _scalar_to_long_table(value, path):
    """Convert a scalar leaf into a single row."""
    long_table = pd.DataFrame(
        {
            "col": [""],
            "kind": ["scalar"],
            "dtype": [type(value).__name__],
            "index_names": [""],
            "col_name": [""],
            "value": pd.Series([value], dtype=object),
        }
    )
    _add_path_columns(long_table, path)
    return long_table


def _add_path_columns(long_table, path):
    """Add one column for every key of the dict path that leads to the leaf."""
    for number, key in enumerate(path):
        long_table.insert(number, f"path{number}", key)


def _numbered_columns(long_table, prefix):
    """Return the columns named ``<prefix><number>``, in numeric order."""
    names = [
        name
        for name in long_table.columns
        if name.startswith(prefix) and name[len(prefix) :].isdigit()
    ]
    return sorted(names, key=lambda name: int(name[len(prefix) :]))


def _flatten_golden(obj):
    """Convert a nested dict of pandas objects and scalars into one long table.

    Every cell becomes one row. The dict path becomes ``path*`` columns, the
    index levels become ``index*`` columns. The ``dtype``, ``index_names`` and
    ``col_name`` columns keep the metadata that a plain CSV would lose.
    """
    tables = []

    def walk(node, path):
        if isinstance(node, dict):
            for key in node:
                walk(node[key], path + [_format_label(key)])
        elif isinstance(node, pd.DataFrame):
            tables.append(_frame_to_long_table(node, path))
        elif isinstance(node, pd.Series):
            tables.append(_series_to_long_table(node, path))
        else:
            tables.append(_scalar_to_long_table(node, path))

    walk(obj, [])
    assert tables, "The golden object holds no leaves."

    long_table = pd.concat(tables, ignore_index=True, sort=False)

    path_columns = _numbered_columns(long_table, "path")
    index_columns = _numbered_columns(long_table, "index")
    ordered = path_columns + index_columns + GOLDEN_METADATA_COLUMNS + ["col", "value"]
    long_table = long_table[ordered]

    key_columns = path_columns + index_columns + ["col"]
    long_table[key_columns] = long_table[key_columns].fillna("")
    return long_table.sort_values(key_columns, kind="stable").reset_index(drop=True)


def _normalize_values(long_table):
    """Return the long table with the value column as golden CSV strings.

    The values keep their original Python types until here. Send them through
    the same CSV writer that makes the golden file. Both sides of the
    comparison then hold identical strings. All other columns are strings
    already, because the flatten step formats them.
    """
    buffer = io.StringIO()
    long_table[["value"]].to_csv(buffer, index=False)
    buffer.seek(0)
    values = pd.read_csv(buffer, dtype=str, keep_default_na=False)["value"]

    normalized = long_table.copy()
    normalized["value"] = values.to_numpy()
    return normalized


def _drop_one_sided_zero_cells(actual, expected, key_columns):
    """Remove frame cells that exist in only one table and are zero or empty."""
    actual_keys = pd.MultiIndex.from_frame(actual[key_columns])
    expected_keys = pd.MultiIndex.from_frame(expected[key_columns])
    atol = GOLDEN_TOLERANCE["frame"]["atol"]

    def keep(table, keys, other_keys):
        numbers = pd.to_numeric(table["value"], errors="coerce").to_numpy()
        zero_or_empty = (table["value"].to_numpy() == "") | (np.abs(numbers) <= atol)
        one_sided = ~keys.isin(other_keys)
        drop = one_sided & (table["kind"].to_numpy() == "frame") & zero_or_empty
        return table[~drop].reset_index(drop=True)

    return (
        keep(actual, actual_keys, expected_keys),
        keep(expected, expected_keys, actual_keys),
    )


def _assert_long_tables_match(actual, expected, golden_file_name):
    """Compare two golden long tables, with numeric tolerance on the values."""
    assert list(actual.columns) == list(expected.columns), (
        f"{golden_file_name}: different columns\n"
        f"Actual columns: {list(actual.columns)}\n"
        f"Expected columns: {list(expected.columns)}"
    )

    key_columns = [
        name
        for name in actual.columns
        if name not in GOLDEN_METADATA_COLUMNS + ["value"]
    ]

    # getOptimizationSummary(outputLevel=2) drops only rows that are exactly
    # zero. Solvers such as GLPK leave round-off values (about 1e-14) instead of
    # zero, which keeps such rows. Ignore frame cells that exist on one side only
    # if they are zero within the frame tolerance.
    actual, expected = _drop_one_sided_zero_cells(actual, expected, key_columns)

    actual_keys = pd.MultiIndex.from_frame(actual[key_columns])
    expected_keys = pd.MultiIndex.from_frame(expected[key_columns])

    assert not actual_keys.has_duplicates, (
        f"{golden_file_name}: the actual result holds duplicate keys."
    )

    missing = expected_keys.difference(actual_keys)
    extra = actual_keys.difference(expected_keys)
    assert missing.empty and extra.empty, (
        f"{golden_file_name}: different rows\n"
        f"Missing in actual ({len(missing)}): {missing[:5].tolist()}\n"
        f"Only in actual ({len(extra)}): {extra[:5].tolist()}"
    )

    for column in GOLDEN_METADATA_COLUMNS:
        different = actual[column].to_numpy() != expected[column].to_numpy()
        assert not different.any(), (
            f"{golden_file_name}: different {column} on {int(different.sum())} rows\n"
            f"First difference at key {actual_keys[different][0]}: "
            f"actual {actual[column][different].iloc[0]!r}, "
            f"expected {expected[column][different].iloc[0]!r}"
        )

    actual_numbers = pd.to_numeric(actual["value"], errors="coerce").to_numpy()
    expected_numbers = pd.to_numeric(expected["value"], errors="coerce").to_numpy()
    numeric = ~np.isnan(actual_numbers) & ~np.isnan(expected_numbers)

    rtol = actual["kind"].map(lambda kind: GOLDEN_TOLERANCE[kind]["rtol"]).to_numpy()
    atol = actual["kind"].map(lambda kind: GOLDEN_TOLERANCE[kind]["atol"]).to_numpy()

    close = np.abs(actual_numbers - expected_numbers) <= (
        atol + rtol * np.abs(expected_numbers)
    )
    identical = actual["value"].to_numpy() == expected["value"].to_numpy()
    bad = np.where(numeric, ~close, ~identical)

    assert not bad.any(), (
        f"{golden_file_name}: {int(bad.sum())} values differ\n"
        f"First difference at key {actual_keys[bad][0]}:\n"
        f"Actual: {actual['value'][bad].iloc[0]!r}\n"
        f"Expected: {expected['value'][bad].iloc[0]!r}"
    )


def assert_csv_golden(actual, golden_file_name):
    """Compare a nested dict of pandas objects with a committed golden CSV file.

    The golden file holds one row per cell, gzip compressed. Set UPDATE_GOLDEN=1
    to intentionally regenerate the golden reference.
    """
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    golden_path = GOLDEN_DIR / golden_file_name
    long_table = _flatten_golden(actual)

    if UPDATE_GOLDEN:
        # Keep the file uncompressed. Git delta-compresses text between
        # commits, but cannot delta a compressed blob. Plain CSV therefore
        # grows the repository more slowly, and it gives a readable diff
        # when somebody regenerates a golden file.
        long_table.to_csv(golden_path, index=False)
        return

    assert golden_path.exists(), (
        f"Missing golden file: {golden_path}\n"
        "Generate it intentionally with:\n"
        f"UPDATE_GOLDEN=1 pytest {Path(__file__).as_posix()} "
        "-k <matching_golden_test_name>"
    )

    expected = pd.read_csv(golden_path, dtype=str, keep_default_na=False)
    _assert_long_tables_match(_normalize_values(long_table), expected, golden_file_name)


def collect_optimization_summaries(esM):
    """Collect getOptimizationSummary() for every model, investment period, and output level."""
    summaries = {}
    for ip in esM.investmentPeriodNames:
        summaries[ip] = {}
        for model in esM.componentModelingDict:
            summaries[ip][model] = {}
            for output_level in (0, 1, 2):
                summaries[ip][model][output_level] = esM.getOptimizationSummary(
                    model, outputLevel=output_level, ip=ip
                )
    return summaries


def _summarize_time_dependent_values(variable):
    """Replace a time-dependent frame with its shape, dtypes and level names.

    The netCDF goldens already hold every cell of these time series. Do not
    duplicate them here. Keep only the frame structure, because the netCDF
    export flattens the index into variable names and attrs, and loses it.
    """
    values = variable.get("values")
    if not variable.get("timeDependent") or not isinstance(values, pd.DataFrame):
        return variable

    summarized = {key: variable[key] for key in variable if key != "values"}
    summarized["valuesSummary"] = (
        f"shape={values.shape[0]}x{values.shape[1]} "
        f"index={_join_names(values.index.names)} "
        f"columns={_join_names(values.columns.names)} "
        f"dtypes={'|'.join(sorted({str(dtype) for dtype in values.dtypes}))}"
    )
    return summarized


def collect_optimal_values(esM):
    """Collect getOptimalValues() for every model and investment period.

    Time-dependent values become a shape summary. See
    _summarize_time_dependent_values() for the reason.
    """
    optimal_values = {}
    for ip in esM.investmentPeriodNames:
        optimal_values[ip] = {}
        for model in esM.componentModelingDict:
            values = esM.componentModelingDict[model].getOptimalValues(ip=ip)
            optimal_values[ip][model] = {
                name: _summarize_time_dependent_values(variable)
                for name, variable in values.items()
            }
    return optimal_values


def assert_pandas_optimization_results_match_golden(esM, golden_prefix):
    """Compare OptimizationSummary and OptimalValues against committed golden files."""
    assert_csv_golden(
        collect_optimization_summaries(esM),
        f"{golden_prefix}_optimization_summaries.csv",
    )
    assert_csv_golden(
        collect_optimal_values(esM),
        f"{golden_prefix}_optimal_values.csv",
    )


def assert_optimization_results_match_golden(esM, golden_file_name, tmp_path):
    """Write optimized esM results to netCDF and compare them with a committed golden file.

    Set UPDATE_GOLDEN=1 to regenerate the committed golden file intentionally.
    """
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    golden_path = GOLDEN_DIR / golden_file_name

    if UPDATE_GOLDEN:
        xrIO.writeEnergySystemModelToNetCDF(
            esM,
            outputFilePath=str(golden_path),
            overwriteExisting=True,
        )
        return

    assert golden_path.exists(), (
        f"Missing golden file: {golden_path}\n"
        "Generate it intentionally with:\n"
        f"UPDATE_GOLDEN=1 pytest {Path(__file__).as_posix()} "
        "-k <matching_golden_test_name>"
    )

    actual_path = tmp_path / golden_file_name
    xrIO.writeEnergySystemModelToNetCDF(
        esM,
        outputFilePath=str(actual_path),
        overwriteExisting=True,
    )

    actual = xrIO.readNetCDFToDatasets(str(actual_path))
    expected = xrIO.readNetCDFToDatasets(str(golden_path))

    assert "Results" in actual
    assert "Results" in expected
    assert_nested_xarray_dict_matches(actual["Results"], expected["Results"])


def compare_values(value_1, value_2):
    """Apply assert functions from pandas if values are pandas.DataFrame or
    pandas.Series, else compare with `==` operator.
    """
    # Dataframes and Series need a special treatment.
    if isinstance(value_1, DataFrame) and isinstance(value_2, DataFrame):
        # Reset index names
        number_of_index_level_value_1 = value_1.index.nlevels
        value_1.index = value_1.index.set_names(
            names=[None] * number_of_index_level_value_1
        )

        number_of_index_level_value_2 = value_2.index.nlevels
        value_2.index = value_2.index.set_names(
            names=[None] * number_of_index_level_value_2
        )

        value_1.columns = value_1.columns.set_names(names=[None])
        value_2.columns = value_2.columns.set_names(names=[None])

        assert_frame_equal(
            value_1.sort_index(), value_2.sort_index(), check_dtype=False
        )

    elif isinstance(value_1, Series) and isinstance(value_2, Series):
        value_1.index = value_1.index.set_names(names=[None])
        value_2.index = value_2.index.set_names(names=[None])

        # The reader names a series after its netCDF variable (e.g. ts_operationRateFix).
        assert_series_equal(
            value_1.sort_index(),
            value_2.sort_index(),
            check_dtype=False,
            check_names=False,
        )

    else:
        assert value_1 == value_2


def compare_dicts(dict_1: dict, dict_2: dict):
    """Iterate over the dict key-value pairs and compare those with
    `compare_values().
    """
    for (key_1, value_1), (key_2, value_2) in zip(dict_1.items(), dict_2.items()):
        if isinstance(value_1, dict):
            compare_dicts(value_1, value_2)
        else:
            assert key_1 == key_2
            compare_values(value_1, value_2)


def compare_esm_inputs(esm_1: fn.EnergySystemModel, esm_2: fn.EnergySystemModel):
    """Assert if two esM instances have equal input parameters. It
    uses exportToDict() and compares all attributes.

    :param esm1:
    :type esm1: FINE.EnergySystemModel
    :param esm2:
    :type esm2: FINE.EnergySystemModel
    """
    # Create (esm_dict, comp_dict) tuples
    esm_tuple_1 = exportToDict(esm_1)
    esm_tuple_2 = exportToDict(esm_2)

    for dict_1, dict_2 in zip(esm_tuple_1, esm_tuple_2):
        compare_dicts(dict_1, dict_2)


def compare_esm_outputs(esm_1: fn.EnergySystemModel, esm_2: fn.energySystemModel):
    """Compare `optimizationSummary` of two instances of fn.EnergySystemModel."""
    for ip in esm_1.investmentPeriodNames:
        results_1 = {}
        results_2 = {}
        for model in esm_1.componentModelingDict.keys():
            results_1[model] = esm_1.getOptimizationSummary(model, outputLevel=0, ip=ip)
        for model in esm_2.componentModelingDict.keys():
            results_2[model] = esm_2.getOptimizationSummary(model, outputLevel=0, ip=ip)

        assert results_1.keys() == results_2.keys()

        for model_key, model_results_1 in results_1.items():
            model_results_2 = results_2[model_key]

            model_results_1_sorted = model_results_1.sort_index()
            model_results_2_sorted = model_results_2.sort_index()

            assert_frame_equal(
                model_results_1_sorted, model_results_2_sorted, check_dtype=False
            )


def test_golden_minimal_optimization_results(minimal_test_esM, tmp_path):
    """Regression test for committed golden optimization output of the minimal esM."""
    esM = minimal_test_esM
    esM.optimize(solver=ImplementedSolvers.STANDARD_SOLVER.value)

    assert_optimization_results_match_golden(
        esM,
        "minimal_test_esM.nc",
        tmp_path,
    )


def test_golden_multi_node_optimization_results(
    multi_node_test_esM_optimized, tmp_path
):
    """Regression test for committed golden optimization output of the multi-node esM."""
    assert_optimization_results_match_golden(
        multi_node_test_esM_optimized,
        "multi_node_test_esM_optimized.nc",
        tmp_path,
    )


def test_golden_perfect_foresight_optimization_results(
    perfectForesight_test_esM, tmp_path
):
    """Regression test for committed golden optimization output of the perfect-foresight esM."""
    esM = perfectForesight_test_esM
    esM.optimize(solver=ImplementedSolvers.STANDARD_SOLVER.value)

    assert_optimization_results_match_golden(
        esM,
        "perfectForesight_test_esM.nc",
        tmp_path,
    )


def test_golden_minimal_pandas_optimization_results(minimal_test_esM):
    """Regression test for getOptimizationSummary() and getOptimalValues()."""
    esM = minimal_test_esM
    esM.optimize(solver=ImplementedSolvers.STANDARD_SOLVER.value)

    assert_pandas_optimization_results_match_golden(esM, "minimal_test_esM")


def test_golden_multi_node_pandas_optimization_results(multi_node_test_esM_optimized):
    """Regression test for multi-node getOptimizationSummary() and getOptimalValues()."""
    assert_pandas_optimization_results_match_golden(
        multi_node_test_esM_optimized, "multi_node_test_esM_optimized"
    )


def test_golden_perfect_foresight_pandas_optimization_results(
    perfectForesight_test_esM,
):
    """Regression test for perfect-foresight getOptimizationSummary() and getOptimalValues()."""
    esM = perfectForesight_test_esM
    esM.optimize(solver=ImplementedSolvers.STANDARD_SOLVER.value)

    assert_pandas_optimization_results_match_golden(esM, "perfectForesight_test_esM")


def test_esm_input_to_dataset_and_back(minimal_test_esM):
    esm_original = minimal_test_esM

    esm_datasets = xrIO.writeEnergySystemModelToDatasets(esm_original)
    esm_from_datasets = xrIO.convertDatasetsToEnergySystemModel(esm_datasets)

    compare_esm_inputs(esm_original, esm_from_datasets)


def test_esm_output_to_dataset_and_back(minimal_test_esM):
    esm_original = minimal_test_esM
    esm_original.optimize()
    esm_datasets = xrIO.writeEnergySystemModelToDatasets(esm_original)
    esm_from_datasets = xrIO.convertDatasetsToEnergySystemModel(esm_datasets)

    compare_esm_inputs(esm_original, esm_from_datasets)
    compare_esm_outputs(esm_original, esm_from_datasets)

    removed_xarray_duplicates = {
        "capacityVariablesOptimum",
        "commissioningVariablesOptimum",
        "decommissioningVariablesOptimum",
    }

    for mdl in esm_original.componentModelingDict.keys():
        original_opt_values = esm_original.componentModelingDict[mdl].getOptimalValues()
        roundtrip_opt_values = esm_from_datasets.componentModelingDict[
            mdl
        ].getOptimalValues()

        original_opt_values = {
            key: value
            for key, value in original_opt_values.items()
            if key not in removed_xarray_duplicates
        }
        roundtrip_opt_values = {
            key: value
            for key, value in roundtrip_opt_values.items()
            if key not in removed_xarray_duplicates
        }

        compare_dicts(original_opt_values, roundtrip_opt_values)


def test_input_esm_to_netcdf_and_back(minimal_test_esM, tmp_path):
    """Write an esM to netCDF, then load the esM from this file. Compare if both
    esMs are identical.
    """
    test_esM = str(tmp_path / "test_esM.nc")

    esm_original = minimal_test_esM
    xrIO.writeEnergySystemModelToNetCDF(
        esm_original, outputFilePath=test_esM, overwriteExisting=True
    )
    esm_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(filePath=test_esM)

    compare_esm_inputs(esm_original, esm_from_netcdf)


def test_output_esm_to_netcdf_and_back(minimal_test_esM, tmp_path):
    """Optimize an esM, write it to  netCDF, then load the esM from this file.
    Compare if both esMs are identical. Inputs are compared with exportToDict,
    outputs are compared with optimizationSummary and with the result export, which
    reads the raw results dict that the reader rebuilds.
    """
    test_esM = str(tmp_path / "test_esM.nc")

    esm_original = minimal_test_esM
    esm_original.optimize()
    xrIO.writeEnergySystemModelToNetCDF(
        esm_original, outputFilePath=test_esM, overwriteExisting=True
    )
    esm_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(filePath=test_esM)

    compare_esm_inputs(esm_original, esm_from_netcdf)
    compare_esm_outputs(esm_original, esm_from_netcdf)
    assert_nested_xarray_dict_matches(
        xrIO.convertOptimizationOutputToDatasets(esm_from_netcdf)["Results"],
        xrIO.convertOptimizationOutputToDatasets(esm_original)["Results"],
    )
    assert esm_from_netcdf.objectiveValue == esm_original.objectiveValue


def test_esm_read_from_netcdf_is_written_back_with_its_results(
    minimal_test_esM, tmp_path
):
    """Writing a model read from netCDF writes its results and objective value again."""
    esm_original = minimal_test_esM
    esm_original.optimize()
    esm_from_netcdf = esm_original
    for name in ("first.nc", "second.nc"):
        path = str(tmp_path / name)
        xrIO.writeEnergySystemModelToNetCDF(
            esm_from_netcdf, outputFilePath=path, overwriteExisting=True
        )
        esm_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(filePath=path)

    assert esm_from_netcdf.objectiveValue == esm_original.objectiveValue
    assert_nested_xarray_dict_matches(
        xrIO.convertOptimizationOutputToDatasets(esm_from_netcdf)["Results"],
        xrIO.convertOptimizationOutputToDatasets(esm_original)["Results"],
    )


def test_results_without_objective_value_are_written(minimal_test_esM):
    """A file written before the objective value was stored restores results without it.

    Such a model is still written with its results, but without the objective value.
    """
    minimal_test_esM.optimize()
    datasets = xrIO.writeEnergySystemModelToDatasets(minimal_test_esM)
    del datasets["Optimization"]

    esm_from_datasets = xrIO.convertDatasetsToEnergySystemModel(datasets)
    assert esm_from_datasets.objectiveValue is None

    written = xrIO.writeEnergySystemModelToDatasets(esm_from_datasets)
    assert "Results" in written
    assert "Optimization" not in written


def test_esm_without_results_is_written_without_results(minimal_test_esM):
    written = xrIO.writeEnergySystemModelToDatasets(minimal_test_esM)

    assert set(written) == {"Input", "Parameters"}


def _subclass_test_esM():
    """Model with ConversionDynamic, ConversionPartLoad and Sink, which take inherited
    arguments through **kwargs, and 1.5 h time steps.
    """
    numberOfTimeSteps = 8
    hoursPerTimeStep = 1.5
    esM = fn.EnergySystemModel(
        locations={"region1"},
        numberOfTimeSteps=numberOfTimeSteps,
        hoursPerTimeStep=hoursPerTimeStep,
        commodities={"electricity", "methane", "heat", "hydrogen"},
        commodityUnitsDict={
            "electricity": "kW",
            "methane": "kW",
            "heat": "kW",
            "hydrogen": "kW",
        },
        verboseLogLevel=2,
    )
    esM.add(
        fn.ConversionDynamic(
            esM=esM,
            name="Methane heater",
            physicalUnit="kW",
            commodityConversionFactors={"methane": -1, "heat": 1},
            hasCapacityVariable=True,
            capacityMax=77.0,
            investPerCapacity=123.0,
            opexPerOperation=0.5,
            bigM=1000,
            maintenanceTime=3,
            maintenanceOccurrences=1,
        )
    )
    partLoadData = pd.DataFrame({"x": [0.1, 0.4, 0.7, 1.0], "y": [0.5, 0.6, 0.65, 0.6]})
    esM.add(
        fn.ConversionPartLoad(
            esM=esM,
            name="Electrolyzer",
            physicalUnit="kW",
            commodityConversionFactors={"electricity": -1, "hydrogen": 1},
            commodityConversionFactorsPartLoad={
                "electricity": -1,
                "hydrogen": partLoadData,
            },
            nSegments=2,
            hasCapacityVariable=True,
            hasIsBuiltBinaryVariable=True,
            bigM=999,
            investPerCapacity=900.0,
        )
    )
    for name, commodity, cost in (
        ("Heating grid", "heat", 1.0),
        ("Methane purchase", "methane", 0.05),
        ("Electricity purchase", "electricity", 0.1),
    ):
        esM.add(
            fn.Source(
                esM=esM,
                name=name,
                commodity=commodity,
                hasCapacityVariable=False,
                commodityCost=cost,
            )
        )
    for name, commodity in (("Heat demand", "heat"), ("Hydrogen demand", "hydrogen")):
        esM.add(
            fn.Sink(
                esM=esM,
                name=name,
                commodity=commodity,
                hasCapacityVariable=False,
                operationRateFix=pd.Series(
                    [10.0 * hoursPerTimeStep] * numberOfTimeSteps
                ),
            )
        )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Heat export",
            commodity="heat",
            hasCapacityVariable=True,
            investPerCapacity=0.1,
            commodityRevenue=0.06,
            yearlyFullLoadHoursMax=3.0,
        )
    )
    return esM


def _single_time_step_lopf_esM():
    """Two-node model with one time step and an LOPF connection."""
    locations = ["cluster_1", "cluster_2"]
    esM = fn.EnergySystemModel(
        locations=set(locations),
        commodities={"electricity"},
        numberOfTimeSteps=1,
        commodityUnitsDict={"electricity": "GW"},
        hoursPerTimeStep=1,
        verboseLogLevel=2,
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="Source",
            commodity="electricity",
            hasCapacityVariable=False,
            commodityCost=0.1,
            operationRateMax=pd.DataFrame({"cluster_1": [1000.0], "cluster_2": [0.0]}),
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=pd.DataFrame({"cluster_1": [0.0], "cluster_2": [100.0]}),
        )
    )
    esM.add(
        fn.LinearOptimalPowerFlow(
            esM=esM,
            name="DC cables",
            commodity="electricity",
            distances=pd.DataFrame(
                [[0.0, 100.0], [100.0, 0.0]], index=locations, columns=locations
            ),
            reactances=pd.DataFrame(
                [[0.0, 0.1], [0.1, 0.0]], index=locations, columns=locations
            ),
            hasCapacityVariable=False,
        )
    )
    return esM


@pytest.mark.parametrize(
    "componentClass, parentClass",
    [
        (fn.ConversionDynamic, fn.Conversion),
        (fn.ConversionPartLoad, fn.Conversion),
        (fn.Sink, fn.Source),
    ],
)
def test_export_writes_the_inherited_component_arguments(componentClass, parentClass):
    """These classes take their parent's arguments through **kwargs; all must be exported."""
    _, compDict = exportToDict(_subclass_test_esM())
    expected = set(inspect.getfullargspec(componentClass.__init__).args) | set(
        inspect.getfullargspec(parentClass.__init__).args
    )
    expected -= {"self", "esM"}
    for name, exported in compDict[componentClass.__name__].items():
        missing = expected - set(exported)
        assert not missing, f"{name}: not exported: {sorted(missing)}"


@pytest.mark.parametrize(
    "build",
    [_subclass_test_esM, _single_time_step_lopf_esM],
    ids=["subclass components", "single time step"],
)
def test_optimized_esm_to_netcdf_and_back(build, tmp_path):
    test_esM = str(tmp_path / "test_esM.nc")
    esm_original = build()
    esm_original.optimize(
        timeSeriesAggregation=False,
        solver=ImplementedSolvers.STANDARD_SOLVER.value,
    )
    xrIO.writeEnergySystemModelToNetCDF(
        esm_original, outputFilePath=test_esM, overwriteExisting=True
    )
    esm_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(filePath=test_esM)

    compare_esm_inputs(esm_original, esm_from_netcdf)
    assert_nested_xarray_dict_matches(
        xrIO.convertOptimizationOutputToDatasets(esm_from_netcdf)["Results"],
        xrIO.convertOptimizationOutputToDatasets(esm_original)["Results"],
    )


def _subclass_test_esM():
    """Model with ConversionDynamic, ConversionPartLoad and Sink, which take inherited
    arguments through **kwargs, and 1.5 h time steps.
    """
    numberOfTimeSteps = 8
    hoursPerTimeStep = 1.5
    esM = fn.EnergySystemModel(
        locations={"region1"},
        numberOfTimeSteps=numberOfTimeSteps,
        hoursPerTimeStep=hoursPerTimeStep,
        commodities={"electricity", "methane", "heat", "hydrogen"},
        commodityUnitsDict={
            "electricity": "kW",
            "methane": "kW",
            "heat": "kW",
            "hydrogen": "kW",
        },
        verboseLogLevel=2,
    )
    esM.add(
        fn.ConversionDynamic(
            esM=esM,
            name="Methane heater",
            physicalUnit="kW",
            commodityConversionFactors={"methane": -1, "heat": 1},
            hasCapacityVariable=True,
            capacityMax=77.0,
            investPerCapacity=123.0,
            opexPerOperation=0.5,
            bigM=1000,
            maintenanceTime=3,
            maintenanceOccurrences=1,
        )
    )
    partLoadData = pd.DataFrame({"x": [0.1, 0.4, 0.7, 1.0], "y": [0.5, 0.6, 0.65, 0.6]})
    esM.add(
        fn.ConversionPartLoad(
            esM=esM,
            name="Electrolyzer",
            physicalUnit="kW",
            commodityConversionFactors={"electricity": -1, "hydrogen": 1},
            commodityConversionFactorsPartLoad={
                "electricity": -1,
                "hydrogen": partLoadData,
            },
            nSegments=2,
            hasCapacityVariable=True,
            hasIsBuiltBinaryVariable=True,
            bigM=999,
            investPerCapacity=900.0,
        )
    )
    for name, commodity, cost in (
        ("Heating grid", "heat", 1.0),
        ("Methane purchase", "methane", 0.05),
        ("Electricity purchase", "electricity", 0.1),
    ):
        esM.add(
            fn.Source(
                esM=esM,
                name=name,
                commodity=commodity,
                hasCapacityVariable=False,
                commodityCost=cost,
            )
        )
    for name, commodity in (("Heat demand", "heat"), ("Hydrogen demand", "hydrogen")):
        esM.add(
            fn.Sink(
                esM=esM,
                name=name,
                commodity=commodity,
                hasCapacityVariable=False,
                operationRateFix=pd.Series(
                    [10.0 * hoursPerTimeStep] * numberOfTimeSteps
                ),
            )
        )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Heat export",
            commodity="heat",
            hasCapacityVariable=True,
            investPerCapacity=0.1,
            commodityRevenue=0.06,
            yearlyFullLoadHoursMax=3.0,
        )
    )
    return esM


def _single_time_step_lopf_esM():
    """Two-node model with one time step and an LOPF connection."""
    locations = ["cluster_1", "cluster_2"]
    esM = fn.EnergySystemModel(
        locations=set(locations),
        commodities={"electricity"},
        numberOfTimeSteps=1,
        commodityUnitsDict={"electricity": "GW"},
        hoursPerTimeStep=1,
        verboseLogLevel=2,
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="Source",
            commodity="electricity",
            hasCapacityVariable=False,
            commodityCost=0.1,
            operationRateMax=pd.DataFrame({"cluster_1": [1000.0], "cluster_2": [0.0]}),
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=pd.DataFrame({"cluster_1": [0.0], "cluster_2": [100.0]}),
        )
    )
    esM.add(
        fn.LinearOptimalPowerFlow(
            esM=esM,
            name="DC cables",
            commodity="electricity",
            distances=pd.DataFrame(
                [[0.0, 100.0], [100.0, 0.0]], index=locations, columns=locations
            ),
            reactances=pd.DataFrame(
                [[0.0, 0.1], [0.1, 0.0]], index=locations, columns=locations
            ),
            hasCapacityVariable=False,
        )
    )
    return esM


@pytest.mark.parametrize(
    "componentClass, parentClass",
    [
        (fn.ConversionDynamic, fn.Conversion),
        (fn.ConversionPartLoad, fn.Conversion),
        (fn.Sink, fn.Source),
    ],
)
def test_export_writes_the_inherited_component_arguments(componentClass, parentClass):
    """These classes take their parent's arguments through **kwargs; all must be exported."""
    _, compDict = exportToDict(_subclass_test_esM())
    expected = set(inspect.getfullargspec(componentClass.__init__).args) | set(
        inspect.getfullargspec(parentClass.__init__).args
    )
    expected -= {"self", "esM"}
    for name, exported in compDict[componentClass.__name__].items():
        missing = expected - set(exported)
        assert not missing, f"{name}: not exported: {sorted(missing)}"


@pytest.mark.parametrize(
    "build",
    [_subclass_test_esM, _single_time_step_lopf_esM],
    ids=["subclass components", "single time step"],
)
def test_optimized_esm_to_netcdf_and_back(build, tmp_path):
    test_esM = str(tmp_path / "test_esM.nc")
    esm_original = build()
    esm_original.optimize(
        timeSeriesAggregation=False,
        solver=ImplementedSolvers.STANDARD_SOLVER.value,
    )
    xrIO.writeEnergySystemModelToNetCDF(
        esm_original, outputFilePath=test_esM, overwriteExisting=True
    )
    esm_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(filePath=test_esM)

    compare_esm_inputs(esm_original, esm_from_netcdf)
    assert_nested_xarray_dict_matches(
        xrIO.convertOptimizationOutputToDatasets(esm_from_netcdf)["Results"],
        xrIO.convertOptimizationOutputToDatasets(esm_original)["Results"],
    )


def test_raw_results_survive_netcdf_round_trip_multi_node(
    multi_node_test_esM_optimized, tmp_path
):
    """The reader must rebuild the raw results of a model with 1-dim and 2-dim classes.

    The multi-node model has transmission, LOPF and storage components, which the minimal
    model lacks. The export of the loaded model must equal the original export, and the
    rebuilt optimum frames must equal the ones optimize() built, including the index names.
    """
    test_esM = str(tmp_path / "test_esM.nc")
    esm_original = multi_node_test_esM_optimized
    xrIO.writeEnergySystemModelToNetCDF(
        esm_original, outputFilePath=test_esM, overwriteExisting=True
    )
    esm_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(filePath=test_esM)

    assert_nested_xarray_dict_matches(
        xrIO.convertOptimizationOutputToDatasets(esm_from_netcdf)["Results"],
        xrIO.convertOptimizationOutputToDatasets(esm_original)["Results"],
    )

    for name, original in esm_original.componentModelingDict.items():
        loaded = esm_from_netcdf.componentModelingDict[name]
        for ip, results in original._rawResults.items():
            for rawKey, optName, _, _ in original._exportOptimumVarMap():
                expected = results.get(rawKey)
                if expected is None:
                    continue
                actual = loaded._rawResults[ip][rawKey]
                assert list(actual.index.names) == list(expected.index.names), (
                    f"{name}/{optName}: index names"
                )
                pd.testing.assert_frame_equal(
                    actual,
                    expected,
                    check_like=True,
                    check_dtype=False,
                    obj=f"{name}/{optName}",
                )


def test_optSumOutputLevel_is_deprecated(minimal_test_esM):
    """The export cannot apply the summary's output-level filtering anymore, but the parameter
    is still accepted (as a no-op) so existing calls do not break.
    """
    esM = minimal_test_esM
    esM.optimize()

    with pytest.warns(FutureWarning, match="optSumOutputLevel"):
        withParam = xrIO.convertOptimizationOutputToDatasets(esM, optSumOutputLevel=2)

    without = xrIO.convertOptimizationOutputToDatasets(esM)

    assert withParam["Results"].keys() == without["Results"].keys()
    for ip, models in without["Results"].items():
        assert withParam["Results"][ip].keys() == models.keys()
        for model, components in models.items():
            assert withParam["Results"][ip][model].keys() == components.keys()
            for component, dataset in components.items():
                # identical() also compares the unit attributes, not only the values
                assert withParam["Results"][ip][model][component].identical(dataset), (
                    f"optSumOutputLevel changed the export of {model}/{component}"
                )


def test_output_esm_to_netcdf_and_back_perfectForesight(
    perfectForesight_test_esM, tmp_path
):
    """Optimize an esM, write it to  netCDF, then load the esM from this file.
    Compare if both esMs are identical. Inputs are compared with exportToDict,
    outputs are compared with optimizationSummary.
    """
    test_esM = str(tmp_path / "test_esM_pf.nc")

    esm_original_pf = perfectForesight_test_esM
    esm_original_pf.optimize()

    xrIO.writeEnergySystemModelToNetCDF(esm_original_pf, outputFilePath=test_esM)
    esm_pf_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(filePath=test_esM)
    compare_esm_inputs(esm_original_pf, esm_pf_from_netcdf)
    compare_esm_outputs(esm_original_pf, esm_pf_from_netcdf)


def test_capacityFix_subset(multi_node_test_esM_init, tmp_path):
    """Optimize esM, set optimal capacity values for every component as capacity Fix.
    Then, save the esM to netCDF and read out the same netCDF to esM.
    Assert that capacityFix values do not have to be provided for every location when saving to NetCDF.
    Assert that capacityFix index can be a subset of locationalEligibility when reading in NetCDF.
    """
    esM = multi_node_test_esM_init

    capacityFix = Series(0, index=esM.locations)
    capacityFix["cluster_1"] = 3
    with pytest.warns(
        UserWarning,
        match="Component identifier New CCGT plants \\(biogas\\) already exists",
    ):
        multi_node_test_esM_init.updateComponent(
            componentName="New CCGT plants (biogas)",
            updateAttrs={
                "opexPerOperation": 0.01,
                "locationalEligibility": Series(1, index=esM.locations),
                "capacityFix": capacityFix,
                "capacityMax": Series(3, index=esM.locations),
            },
        )

    test_esM = str(tmp_path / "test_cdf_error.nc")

    xrIO.writeEnergySystemModelToNetCDF(esM, outputFilePath=test_esM)
    _ = xrIO.readNetCDFtoEnergySystemModel(filePath=test_esM)


_IP_YEARS = [2023, 2028, 2033]


def _set_in_first_period_only(value, index):
    """Series per investment period that is NaN in every period but the first."""
    return {
        year: Series(value if year == _IP_YEARS[0] else np.nan, index=index)
        for year in _IP_YEARS
    }


@pytest.mark.parametrize("route", ["datasets", "netcdf"])
@pytest.mark.parametrize(
    "componentClass, locations, parameters",
    [
        # the example from issue #838; with a single region, the series are
        # written as scalars
        pytest.param(
            fn.Source,
            ["R1"],
            {"capacityFix": _set_in_first_period_only(0.0, ["R1"])},
            id="single-region-series-nan",
        ),
        pytest.param(
            fn.Source,
            ["R1", "R2"],
            {"capacityMax": _set_in_first_period_only(5.0, ["R1", "R2"])},
            id="series-nan",
        ),
        pytest.param(
            fn.Source,
            ["R1", "R2"],
            {
                "capacityMax": {2023: 5.0, 2028: None, 2033: None},
                "operationRateMax": {
                    2023: DataFrame(0.5, index=range(4), columns=["R1", "R2"]),
                    2028: None,
                    2033: None,
                },
            },
            id="scalar-and-time-series-none",
        ),
        pytest.param(
            fn.Transmission,
            ["R1", "R2"],
            {"capacityFix": _set_in_first_period_only(1.0, ["R1_R2", "R2_R1"])},
            id="transmission-series-nan",
        ),
    ],
)
def test_ip_parameters_with_empty_periods_to_dataset_and_back(
    componentClass, locations, parameters, route, tmp_path
):
    """Investment-period-dependent parameters that are not set (None or NaN) for
    some investment periods keep an entry for every investment period when the
    esM is converted to datasets (or NetCDF) and back (issue #838).
    """
    esM = fn.EnergySystemModel(
        locations=set(locations),
        commodities={"electricity"},
        numberOfTimeSteps=4,
        commodityUnitsDict={"electricity": "GW"},
        hoursPerTimeStep=1,
        costUnit="1e9 Euro",
        lengthUnit="km",
        verboseLogLevel=2,
        startYear=_IP_YEARS[0],
        numberOfInvestmentPeriods=len(_IP_YEARS),
        investmentPeriodInterval=_IP_YEARS[1] - _IP_YEARS[0],
    )
    esM.add(
        componentClass(
            esM=esM,
            name="Component",
            commodity="electricity",
            hasCapacityVariable=True,
            **parameters,
        )
    )

    if route == "datasets":
        esM_new = xrIO.convertDatasetsToEnergySystemModel(
            xrIO.writeEnergySystemModelToDatasets(esM)
        )
    else:
        filePath = str(tmp_path / "esM.nc")
        xrIO.writeEnergySystemModelToNetCDF(esM, outputFilePath=filePath)
        esM_new = xrIO.readNetCDFtoEnergySystemModel(filePath=filePath)

    # compare_esm_inputs() only compares the keys both dicts have, so check
    # that no investment period is missing first
    className = componentClass.__name__
    _, compDict = exportToDict(esM)
    _, compDict_new = exportToDict(esM_new)
    for parameter in parameters:
        assert (
            compDict_new[className]["Component"][parameter].keys()
            == compDict[className]["Component"][parameter].keys()
        )
    compare_esm_inputs(esM, esM_new)


def test_transmission_dims(minimal_test_esM):
    esM = minimal_test_esM
    capacityMin = pd.DataFrame(
        [[0, 1], [1, 0]], index=list(esM.locations), columns=list(esM.locations)
    )

    # update Pipeline component
    with pytest.warns(
        UserWarning, match="Component identifier Pipelines already exists"
    ):
        esM.updateComponent(
            componentName="Pipelines",
            updateAttrs={"capacityMin": capacityMin},
        )

    time_index = pd.date_range(start="2020-01-01", periods=4, freq="h")
    _locs = pd.MultiIndex.from_product([["ElectrolyzerLocation"], ["IndustryLocation"]])
    columns = [f"{idx0}_{idx1}" for idx0, idx1 in _locs]
    column2 = [f"{idx1}_{idx0}" for idx0, idx1 in _locs]
    columns = columns + column2
    operationRateMax = pd.DataFrame(1, index=time_index, columns=columns).reset_index(
        drop=True
    )
    with pytest.warns(
        UserWarning, match="Component identifier Pipelines already exists"
    ):
        esM.updateComponent(
            componentName="Pipelines",
            updateAttrs={"operationRateMax": operationRateMax},
        )

    esM.optimize()
    xr_dss = xrIO.convertOptimizationInputToDatasets(esM)
    assert esM.totalTimeSteps == list(
        xr_dss["Input"]["Transmission"]["Pipelines"].time.to_numpy()
    )

    esM2 = xrIO.convertDatasetsToEnergySystemModel(xr_dss)

    operationRateMax = esM2.getComponentAttribute("Pipelines", "operationRateMax")
    assert operationRateMax.index.name == "time"

    esM2.optimize()


def test_saving_clustered_timeseries_to_xarray(perfectForesight_test_esM, tmp_path):
    """Optimize an esM, write it to  netCDF, then load the esM from this file.
    Compare if both esMs are identical. Inputs are compared with exportToDict,
    outputs are compared with optimizationSummary.
    """
    esm_original_pf = perfectForesight_test_esM
    esm_original_pf.aggregateTemporally(
        numberOfTypicalPeriods=1, numberOfTimeStepsPerPeriod=2
    )
    esm_original_pf.optimize()
    path_to_output_file_str = str(tmp_path / "test_esM_pf.nc")
    xrIO.writeEnergySystemModelToNetCDF(
        esm_original_pf, outputFilePath=path_to_output_file_str
    )
    esm_datasets = xrIO.writeEnergySystemModelToDatasets(esm_original_pf)
    assert "ts_aggregatedOperationRateMax" in esm_datasets["Input"]["Source"]["PV"]

    esm_pf_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(
        filePath=path_to_output_file_str
    )

    compare_esm_inputs(esm_original_pf, esm_pf_from_netcdf)


def test_operation_export_to_xarray(multi_node_test_esM_optimized):
    """Optimize an esM, write it to  xarray datasets, then load the esM from this file.
    Check that the results of the transmission model are identical to the initial ones.

    Info: This test will fail as soon the annual operation will not be part of the
    optimization summary anymore. In that case convertOptimizationOutputToDatasets()
    in xarrayIO.py needs to be adapted.
    """
    esM = multi_node_test_esM_optimized

    xrds = xrIO.writeEnergySystemModelToDatasets(esM)
    optSum = (
        esM.getOptimizationSummary("TransmissionModel")
        .loc["DC cables", "operation", "[GW$_{el}$*h]"]
        .dropna(how="all")
    )
    xrRes = (
        xrds["Results"][0]["TransmissionModel"]["DC cables"]
        .operation.to_series()
        .unstack()
        .dropna(how="all")
    )
    xrRes.columns.name = None

    assert_frame_equal(optSum, xrRes, check_dtype=False)


def test_coordinates(multi_node_test_esM_optimized):
    """Optimize an esM, write it to  xarray datasets, then load the esM from this file.
    Check that the coordinates of the results of the ESM model are as expected.
    """
    esM = multi_node_test_esM_optimized

    xrds = xrIO.writeEnergySystemModelToDatasets(esM)

    required_coord_1dim = {"location", "time"}
    xrRes = xrds["Results"][0]["SourceSinkModel"]["Wind (onshore)"]
    assert set(xrRes.coords) == required_coord_1dim, (
        f"Expected {required_coord_1dim}; got {set(xrRes.coords)}."
    )

    required_coord_2dim = {"locationIn", "locationOut", "time"}
    xrRes = xrds["Results"][0]["TransmissionModel"]["Pipelines (biogas)"]
    assert set(xrRes.coords) == required_coord_2dim, (
        f"Expected {required_coord_2dim}; got {set(xrRes.coords)}"
    )


def test_shadow_price_data_exists_in_xarray(multi_node_test_esM_optimized):
    """Optimize an esM, write it to  xarray datasets, then load the esM from this file.
    Check that the shadow price data is part of the xarray datasets.
    """
    esM = multi_node_test_esM_optimized

    xrds = xrIO.writeEnergySystemModelToDatasets(esM, includeShadowPrices=True)
    assert "ShadowPrices" in xrds.keys()
    assert isinstance(xrds["ShadowPrices"], xr.DataArray)
    # assert that "ip", "component", "space" and "time" are dimensions of the ShadowPrices DataArray
    assert set(["ip", "component", "space", "time"]).issubset(
        set(xrds["ShadowPrices"].dims)
    )

    # Test fail behaviour if nonexistent constraint is given: msg = f"Constraint '{constraint_str}' not found in model."
    with pytest.raises(
        ValueError, match="Constraint 'non_existent_constraint' not found in model."
    ):
        xrIO.writeEnergySystemModelToDatasets(
            esM,
            includeShadowPrices=True,
            shadowPriceConstraintStr="non_existent_constraint",
        )


def test_shadow_price_with_multiple_ip(perfectForesight_test_esM):
    """Test that shadow prices are written correctly for a model with multiple investment periods.
    Specifically exercises the xr.concat path in getShadowPriceXarray (hit from ip=1 onward).
    """
    esM = perfectForesight_test_esM

    esM.optimize(solver=ImplementedSolvers.STANDARD_SOLVER.value)

    xrds = xrIO.writeEnergySystemModelToDatasets(esM, includeShadowPrices=True)

    assert "ShadowPrices" in xrds.keys()
    sp = xrds["ShadowPrices"]
    assert isinstance(sp, xr.DataArray)
    assert set(["ip", "component", "space", "time"]).issubset(set(sp.dims))
    assert list(sp.coords["ip"].values) == esM.investmentPeriodNames


@pytest.mark.parametrize("groupPrefix", [None, "run1"])
def test_shadow_prices_survive_writing_to_netcdf(
    perfectForesight_test_esM, tmp_path, groupPrefix
):
    """Shadow prices written to a netCDF file are read back unchanged (#922)."""
    esM = perfectForesight_test_esM
    esM.optimize(solver=ImplementedSolvers.STANDARD_SOLVER.value)
    path = str(tmp_path / "shadow_prices.nc")

    xrIO.writeEnergySystemModelToNetCDF(
        esM,
        outputFilePath=path,
        overwriteExisting=True,
        groupPrefix=groupPrefix,
        includeShadowPrices=True,
    )

    expected = xrIO.writeEnergySystemModelToDatasets(esM, includeShadowPrices=True)[
        "ShadowPrices"
    ]
    actual = xrIO.readNetCDFToDatasets(path, groupPrefix=groupPrefix)["ShadowPrices"]
    xr.testing.assert_allclose(actual, expected)
    assert actual.attrs == expected.attrs
    # the model is still read from the file; the shadow prices are not part of it
    esm_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(path, groupPrefix=groupPrefix)
    # a read model has no Pyomo model, so it is written without shadow prices
    written = xrIO.writeEnergySystemModelToDatasets(
        esm_from_netcdf, includeShadowPrices=True
    )
    assert "Results" in written
    assert "ShadowPrices" not in written


def _esM_with_component_limit():
    """Build a small two-region esM that uses every componentLimit argument."""
    locations = {"R1", "R2"}
    esM = fn.EnergySystemModel(
        locations=locations,
        commodities={"electricity"},
        numberOfTimeSteps=4,
        commodityUnitsDict={"electricity": r"kW$_{el}$"},
        hoursPerTimeStep=2190,
        costUnit="1 Euro",
        lengthUnit="km",
        verboseLogLevel=2,
        componentLimit=pd.DataFrame(
            index=["capLimit", "opLimit"],
            columns=["value", "bound", "type", "commodity", "ip", "ipEnd"],
            data=[
                [100.0, "upper", "capacity", None, 0, None],
                [5000.0, "upper", "operation", None, 0, None],
            ],
        ),
        componentLimitEligibility=pd.DataFrame(
            index=sorted(locations),
            columns=["capLimit", "opLimit"],
            data=[[1, 1], [1, 0]],
        ),
        componentLimitEligibility2dim=pd.DataFrame(
            index=pd.MultiIndex.from_tuples([("R1", "R2"), ("R2", "R1")]),
            columns=["gridLimit"],
            data=[[1], [1]],
        ),
    )
    esM.add(
        fn.Source(
            esM=esM,
            name="PV",
            commodity="electricity",
            hasCapacityVariable=True,
            # a multi-entry componentLimitID has to survive the round trip too
            componentLimitID=["capLimit", "opLimit"],
        )
    )
    esM.add(
        fn.Sink(
            esM=esM,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=pd.DataFrame([[1.0, 1.0]] * 4, columns=sorted(locations)),
        )
    )
    return esM


def test_componentLimit_netcdf_roundtrip(tmp_path):
    """Write an esM that uses componentLimit to netCDF and read it back.

    The three esM level componentLimit arguments and the per component
    componentLimitID all have to come back unchanged.
    """
    test_esM = str(tmp_path / "test_esM.nc")

    esm_original = _esM_with_component_limit()
    xrIO.writeEnergySystemModelToNetCDF(
        esm_original, outputFilePath=test_esM, overwriteExisting=True
    )
    esm_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(filePath=test_esM)

    compare_esm_inputs(esm_original, esm_from_netcdf)

    assert_frame_equal(esm_original.componentLimit, esm_from_netcdf.componentLimit)
    assert_frame_equal(
        esm_original.componentLimitEligibility,
        esm_from_netcdf.componentLimitEligibility,
    )
    assert_frame_equal(
        esm_original.componentLimitEligibility2dim,
        esm_from_netcdf.componentLimitEligibility2dim,
    )
    assert esm_from_netcdf.getComponent("PV").componentLimitID == [
        "capLimit",
        "opLimit",
    ]


def test_componentLimit_netcdf_roundtrip_object_ip(tmp_path):
    """An object column comes back from netCDF as strings; its ip names still have to work."""
    test_esM = str(tmp_path / "test_esM.nc")

    esm_original = _esM_with_component_limit()
    # a DataFrame built row by row holds its ip names in an object column
    esm_original.componentLimit = esm_original.componentLimit.astype({"ip": object})
    xrIO.writeEnergySystemModelToNetCDF(
        esm_original, outputFilePath=test_esM, overwriteExisting=True
    )
    esm_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(filePath=test_esM)

    assert_frame_equal(
        esm_original.processedComponentLimit, esm_from_netcdf.processedComponentLimit
    )


def test_balanceLimit_netcdf_roundtrip(tmp_path):
    """Write an esM that uses balanceLimit to netCDF and read it back.

    balanceLimit used to come back as None, because it was only rebuilt when the
    file held no balanceLimit at all.
    """
    test_esM = str(tmp_path / "test_esM.nc")
    locations = {"R1", "R2"}

    esm_original = fn.EnergySystemModel(
        locations=locations,
        commodities={"electricity"},
        numberOfTimeSteps=4,
        commodityUnitsDict={"electricity": r"kW$_{el}$"},
        hoursPerTimeStep=2190,
        costUnit="1 Euro",
        lengthUnit="km",
        verboseLogLevel=2,
        balanceLimit=pd.DataFrame(
            index=["CO2"],
            columns=["R1", "R2", "lowerBound"],
            data=[[100.0, 200.0, False]],
        ),
    )
    esm_original.add(
        fn.Source(
            esM=esm_original,
            name="PV",
            commodity="electricity",
            hasCapacityVariable=True,
            balanceLimitID="CO2",
        )
    )
    esm_original.add(
        fn.Sink(
            esM=esm_original,
            name="Demand",
            commodity="electricity",
            hasCapacityVariable=False,
            operationRateFix=pd.DataFrame([[1.0, 1.0]] * 4, columns=sorted(locations)),
        )
    )

    xrIO.writeEnergySystemModelToNetCDF(
        esm_original, outputFilePath=test_esM, overwriteExisting=True
    )
    esm_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(filePath=test_esM)

    assert esm_from_netcdf.balanceLimit is not None
    assert_frame_equal(esm_original.balanceLimit, esm_from_netcdf.balanceLimit)


def test_balanceLimit_per_investment_period_netcdf_roundtrip(tmp_path):
    """A balanceLimit per investment period and a pathwayBalanceLimit survive the round trip.

    The dict of DataFrames used to be written as "key : value" strings and lost.
    """
    test_esM = str(tmp_path / "test_esM.nc")
    locations = {"R1", "R2"}
    esm_original = fn.EnergySystemModel(
        locations=locations,
        commodities={"electricity", "CO2"},
        commodityUnitsDict={"electricity": "kW", "CO2": "t/h"},
        numberOfTimeSteps=2,
        hoursPerTimeStep=4380,
        numberOfInvestmentPeriods=2,
        investmentPeriodInterval=5,
        startYear=2020,
        verboseLogLevel=2,
        balanceLimit={
            2020: pd.DataFrame(
                index=["CO2 limit"],
                columns=["R1", "Total", "lowerBound"],
                data=[[-500.0, -800.0, 0]],
            ),
            2025: pd.DataFrame(
                index=["CO2 limit"],
                columns=["R2", "lowerBound"],
                data=[[-300.0, 0]],
            ),
        },
        pathwayBalanceLimit=pd.DataFrame(
            index=["CO2 budget"],
            columns=["R1", "lowerBound"],
            data=[[-1000.0, True]],
        ),
    )
    esm_original.add(
        fn.Source(
            esM=esm_original,
            name="Emissions",
            commodity="CO2",
            hasCapacityVariable=False,
            balanceLimitID="CO2 limit",
            pathwayBalanceLimitID="CO2 budget",
        )
    )

    xrIO.writeEnergySystemModelToNetCDF(
        esm_original, outputFilePath=test_esM, overwriteExisting=True
    )
    esm_from_netcdf = xrIO.readNetCDFtoEnergySystemModel(filePath=test_esM)

    assert list(esm_from_netcdf.balanceLimit) == [2020, 2025]
    for ip, frame in esm_original.balanceLimit.items():
        assert_frame_equal(frame, esm_from_netcdf.balanceLimit[ip])
    assert_frame_equal(
        esm_original.pathwayBalanceLimit, esm_from_netcdf.pathwayBalanceLimit
    )


def test_table_attribute_json_roundtrip():
    """The JSON encoding of a table attribute keeps cell types, dtypes and the index."""
    index = pd.MultiIndex.from_tuples([("R1", "R2"), ("R2", "R1")])
    frame = pd.DataFrame(
        {
            "number": [1.5, np.nan],
            "integer": [1, 2],
            "flag": [True, False],
            # an object column keeps a number as a number and a None as None
            "mixed": pd.Series([3, None], index=index, dtype=object),
            "text": pd.Series(["a", ""], index=index, dtype=object),
        },
        index=index,
    )
    perInvestmentPeriod = {2020: frame, 2025: None}

    assert_frame_equal(
        utilsIO.decodeTableAttribute(utilsIO.encodeTableAttribute(frame)), frame
    )
    decoded = utilsIO.decodeTableAttribute(
        utilsIO.encodeTableAttribute(perInvestmentPeriod)
    )
    assert list(decoded) == [2020, 2025]
    assert_frame_equal(decoded[2020], frame)
    assert decoded[2025] is None


def test_legacy_balanceLimit_attributes_are_read_as_none():
    """A file written before the JSON encoding holds balanceLimit row by row.

    Those attributes are dropped with a warning, instead of being rebuilt as a
    table with the locations as columns.
    """
    attrs = {
        "balanceLimit.CO2": np.array(["100.0", "False"]),
        "balanceLimit_columns": ["R1", "lowerBound"],
        "balanceLimit_dtypes": ["float64", "bool"],
        "locations": ["R1"],
    }
    with pytest.warns(UserWarning, match="#914"):
        tables, consumedKeys = utilsIO.extractTableAttributesFromXarray(attrs)

    assert tables == {}
    assert {
        "balanceLimit.CO2",
        "balanceLimit_columns",
        "balanceLimit_dtypes",
    } <= set(consumedKeys)

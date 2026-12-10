# Input Output Manager

FINE provides additional functionalities for input/output management. These include plotting functions,
saving results in Excel files, storing input and output data in netCDF files, and the exploitation of the
optimized energy system.

## Saving a model to netCDF

`writeEnergySystemModelToNetCDF` writes the input arguments of a model, and its results if the model was
optimized in the same session, to a netCDF file. `readNetCDFtoEnergySystemModel` builds a new
`EnergySystemModel` from that file. The file holds these groups:

- `Parameters`: the arguments of `EnergySystemModel`, stored as attributes,
- `Input`: the arguments of each component,
- `Results` and `PerformanceSummary`: the optimization results, if any.

Reading the file calls `EnergySystemModel(...)` and `esM.add(...)` with the stored arguments. All input checks
therefore run again, and data that FINE derives from the arguments, such as the processed limit tables, is
computed again instead of being stored.

### Table arguments

A netCDF attribute can hold only numbers, strings and arrays of them, not a pandas DataFrame. Every
`EnergySystemModel` argument that is a DataFrame is therefore stored as one attribute holding JSON text. JSON is
a standard text format that marks numbers, strings, `true`/`false` and missing values (`null`) as such, so these
types survive being stored as text. This applies to `balanceLimit`, `pathwayBalanceLimit`, `componentLimit`,
`componentLimitEligibility` and `componentLimitEligibility2dim`. A `balanceLimit` given per investment period
is a dict of DataFrames; it is stored as a list of `[investment period, table]` pairs in one attribute.

Besides the table values, the JSON text holds the index, the column names and the column dtypes, so the table
comes back with the same shape and types. An index with two levels, such as the `(locFrom, locTo)` connections
of `componentLimitEligibility2dim`, is stored with one list per index entry. The attribute
`_tableAttributes` lists the names of all attributes stored this way, so the reader knows which ones to decode.

For example, a `componentLimit` with one row is stored in the `Parameters` group as

```text
componentLimit = '{"frame": {"index":   {"values": ["capLimit"], "names": [null], "dtype": "str"},
                             "columns": {"values": ["value", "bound", "commodity"], "names": [null], "dtype": "str"},
                             "dtypes":  ["float64", "str", "object"],
                             "data":    [[100.0, "upper", null]]}}'
_tableAttributes = ['componentLimit']
```

and is read back as

```text
          value  bound commodity
capLimit  100.0  upper      None
```

The `componentLimitID` of a component is stored in the `Input` group like its other arguments. A list of IDs is
stored as a one-dimensional array and read back as a list.

!!! note "Limitations"
    - JSON has a single missing value, `null`. A NaN in a column of dtype `object` is therefore read back
      as `None`.
    - Files written before this encoding was introduced store `balanceLimit` and `pathwayBalanceLimit` with
      one attribute per table row. These limits cannot be read back (#914): they are read as `None`, and a
      warning says so.

## Standard I/O

::: fine.IOManagement.standardIO
    options:
        show_root_heading: true
        show_source: false

## xarray I/O

::: fine.IOManagement.xarrayIO
    options:
        show_root_heading: true
        show_source: false

## Exploit Output

::: fine.IOManagement.dictIO
    options:
        show_root_heading: true
        show_source: false

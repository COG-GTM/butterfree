"""Pivot Transform for dataframes."""

import warnings
from typing import Callable, List, Optional, Union

from pyspark.sql import DataFrame, functions
from pyspark.sql.types import DataType

from butterfree.extract.pre_processing import forward_fill

ON_UNEXPECTED_VALUES = ["warn", "raise", "ignore"]


MAX_REPORTED_VALUES = 10


def _check_declared_values(
    dataframe: DataFrame,
    group_by_columns: List[str],
    pivot_column: str,
    values: List[Union[bool, float, int, str]],
    on_unexpected_values: str,
) -> None:
    """Validate the declared pivot values and report mismatches with the data.

    Declared values without rows are expected on incremental loads, so they only
    raise a warning. Values found in the data that were not declared would be
    silently dropped by Spark, so they are reported according to
    on_unexpected_values.
    """
    if on_unexpected_values not in ON_UNEXPECTED_VALUES:
        raise ValueError(
            f"on_unexpected_values must be one of {ON_UNEXPECTED_VALUES}, "
            f"got {on_unexpected_values!r}."
        )
    if not values or None in values:
        raise ValueError("values must be a non-empty list of non-null categories.")

    # Spark matches rows with the values cast to the pivot column type, and names
    # the columns with the string representation of the values as declared.
    pivot_type = dataframe.select(pivot_column).schema[0].dataType
    keys = [functions.lit(v).cast(pivot_type) for v in values]
    declared = dataframe.sparkSession.range(1).select(
        functions.array(*[functions.lit(v).cast("string") for v in values]),
        functions.array(*[k.isNull() for k in keys]),
        functions.size(functions.array_distinct(functions.array(*keys))),
    )
    names, null_keys, distinct_keys = declared.first()
    if any(null_keys) or distinct_keys != len(values):
        raise ValueError(
            f"values {values} must be unique, valid categories when cast to the "
            f"type of column '{pivot_column}' ({pivot_type.simpleString()})."
        )
    conflicts = sorted(
        {n for n in names if names.count(n) > 1 or n in group_by_columns}
    )
    if conflicts:
        raise ValueError(
            f"values would create duplicated columns {conflicts}, considering "
            "the names of group_by_columns and of the other values."
        )
    if on_unexpected_values == "ignore":
        return

    # index of the declared value matched by each row, null when not declared
    index = functions.coalesce(
        *[
            functions.when(functions.col(pivot_column) == k, i)
            for i, k in enumerate(keys)
        ]
    )
    # declared values are sorted first, so the collected rows are bounded
    rows = (
        dataframe.select(
            index.alias("index"),
            functions.when(
                index.isNull(), functions.col(pivot_column).cast("string")
            ).alias("category"),
        )
        .distinct()
        .orderBy(functions.asc_nulls_last("index"))
        .limit(len(values) + MAX_REPORTED_VALUES)
        .collect()
    )

    observed = {row["index"] for row in rows}
    missing = [n for i, n in enumerate(names) if i not in observed]
    if missing:
        warnings.warn(
            f"Declared pivot values {missing} have no rows for column "
            f"'{pivot_column}' in this dataframe: their columns will be empty."
        )

    unexpected = sorted(
        (row["category"] for row in rows if row["index"] is None), key=str
    )[:MAX_REPORTED_VALUES]
    if unexpected:
        message = (
            f"Column '{pivot_column}' has values that are not in the declared "
            f"pivot values {names} and are not pivoted (showing up to "
            f"{MAX_REPORTED_VALUES}): {unexpected}."
        )
        if on_unexpected_values == "raise":
            raise ValueError(message)
        warnings.warn(message)


def pivot(
    dataframe: DataFrame,
    group_by_columns: List[str],
    pivot_column: str,
    agg_column: str,
    aggregation: Callable,
    mock_value: Optional[Union[float, str]] = None,
    mock_type: Optional[Union[DataType, str]] = None,
    with_forward_fill: bool = False,
    values: Optional[List[Union[bool, float, int, str]]] = None,
    on_unexpected_values: str = "warn",
) -> DataFrame:
    """Defines a pivot transformation.

    Attributes:
        dataframe: dataframe to be pivoted.
        group_by_columns: list of columns' names to be grouped.
        pivot_column: column to be pivoted.
        agg_column: column to be aggregated by pivoted category.
        aggregation: desired spark aggregation function to be performed.
            An example: spark_agg(col_name). See docs for all spark_agg:
            https://spark.apache.org/docs/2.3.1/api/python/_modules/pyspark/sql/functions.html
        mock_value: value used to make a difference between true nulls resulting from
            the aggregation and empty values from the pivot transformation.
        mock_type: mock_value data type (compatible with spark).
        with_forward_fill: applies a forward fill to null values after the pivot
            operation.
        values: categories of pivot_column to be pivoted. When declared, the
            result always has exactly one column for each value, in this order,
            even if a category has no rows in the dataframe. Such a column holds
            the aggregation over no rows: null for most aggregations, but an
            empty array for collect_list, for example.
            When omitted, the columns are inferred from the data, so they can
            change from one execution to another.
        on_unexpected_values: what to do when the dataframe has categories that
            were not declared in values, since they are not pivoted: "warn"
            (default), "raise" a ValueError or "ignore". With "ignore" the
            dataframe is not checked, so declared values without rows are not
            reported either. Only used with values.

    Example:

        >>> dataframe.orderBy("ts", "id", "amenity").show()
        +---+---+-------+-----+
        | id| ts|amenity|  has|
        +---+---+-------+-----+
        |  1|  1| fridge|false|
        |  1|  1|   oven| true|
        |  1|  1|   pool|false|
        |  2|  2|balcony|false|
        |  1|  3|balcony| null|
        |  1|  4|   oven| null|
        |  1|  4|   pool| true|
        |  1|  5|balcony| true|
        +---+---+-------+-----+

        >>> pivoted = pivot(dataframe, ["id", "ts"], "amenity", "has", functions.first)
        >>> pivoted.orderBy("ts", "id").show()
        +---+---+-------+------+----+-----+
        | id| ts|balcony|fridge|oven| pool|
        +---+---+-------+------+----+-----+
        |  1|  1|   null| false|true|false|
        |  2|  2|  false|  null|null| null|
        |  1|  3|   null|  null|null| null|
        |  1|  4|   null|  null|null| true|
        |  1|  5|   true|  null|null| null|
        +---+---+-------+------+----+-----+

        But, sometimes, you would like to keep the last values that some feature has
        assumed from previous modifications. In this example, amenity "oven" for the
        id=1 was set to null and "pool" was set to true at ts=4. All other amenities
        should then be kept to their actual state at that ts. To do that, we will use
        a technique called forward fill:

        >>> pivoted = pivot(
        ...     dataframe,
        ...     ["id", "ts"],
        ...     "amenity",
        ...     "has",
        ...     functions.first,
        ...     with_forward_fill=True
        ...)
        >>> pivoted.orderBy("ts", "id").show()
        +---+---+-------+------+----+-----+
        | id| ts|balcony|fridge|oven| pool|
        +---+---+-------+------+----+-----+
        |  1|  1|   null| false|true|false|
        |  2|  2|  false|  null|null| null|
        |  1|  3|   null| false|true|false|
        |  1|  4|   null| false|true| true|
        |  1|  5|   true| false|true| true|
        +---+---+-------+------+----+-----+

        Great! Now every amenity that didn't have been changed kept it's state. BUT,
        the force change to null for amenity "oven" on id=1 at ts=4 was ignored during
        forward fill. If the user wants to respect this change, it must provide a mock
        value and type to be used as a signal for "true nulls". In other words, we want
        to forward fill only nulls that were created by the pivot transformation.

        In this example, amenities only assume boolean values. So there is no mock
        values for a boolean. It is only true or false. So users can give a mock value
        of another type (for which the column can be cast to). Check this out:

        >>> pivoted = pivot(
        ...     dataframe,
        ...     ["id", "ts"],
        ...     "amenity",
        ...     "has",
        ...     functions.first,
        ...     with_forward_fill=True,
        ...     mock_value=-1,
        ...     mock_type="int"
        ...)
        >>> pivoted.orderBy("ts", "id").show()
        +---+---+-------+------+----+-----+
        | id| ts|balcony|fridge|oven| pool|
        +---+---+-------+------+----+-----+
        |  1|  1|   null| false|true|false|
        |  2|  2|  false|  null|null| null|
        |  1|  3|   null| false|true|false|
        |  1|  4|   null| false|null| true|
        |  1|  5|   true| false|null| true|
        +---+---+-------+------+----+-----+

        During transformation, this method will cast the agg_column to mock_type
        data type and fill all "true nulls" with the mock_value. After pivot and forward
        fill are applied, all new pivoted columns will then return to the original type
        with all mock values replaced by null.

        The columns above are inferred from the categories found in the dataframe.
        On incremental loads a category may have no rows in the time window, and
        a feature set expecting its column would break. To keep a stable schema,
        declare the expected categories:

        >>> pivoted = pivot(
        ...     dataframe.filter("ts >= 5"),
        ...     ["id", "ts"],
        ...     "amenity",
        ...     "has",
        ...     functions.first,
        ...     values=["balcony", "fridge", "oven", "pool"],
        ...)
        >>> pivoted.orderBy("ts", "id").show()
        +---+---+-------+------+----+----+
        | id| ts|balcony|fridge|oven|pool|
        +---+---+-------+------+----+----+
        |  1|  5|   true|  null|null|null|
        +---+---+-------+------+----+----+

        A warning lists the declared values without rows ("fridge", "oven" and
        "pool" here). Categories found in the dataframe that were not declared are
        not pivoted, and are reported according to on_unexpected_values.
    """
    agg_column_type = None

    if mock_value is not None:
        if mock_type is None:
            raise AttributeError(
                "When proving a mock value, users must inform the data type,"
                " which should be supported by Spark."
            )
        agg_column_type = dict(dataframe.dtypes).get(agg_column)
        dataframe = dataframe.withColumn(
            agg_column, functions.col(agg_column).cast(mock_type)
        ).fillna({agg_column: mock_value})

    if values is not None:
        _check_declared_values(
            dataframe, group_by_columns, pivot_column, values, on_unexpected_values
        )

    pivoted = (
        dataframe.groupBy(*group_by_columns)
        .pivot(pivot_column, values)
        .agg(aggregation(agg_column))
    )

    new_columns = [c for c in pivoted.columns if c not in group_by_columns]

    if with_forward_fill:
        for c in new_columns:
            pivoted = forward_fill(
                dataframe=pivoted,
                partition_by=group_by_columns[:-1],
                order_by=group_by_columns[-1],
                fill_column=c,
            )

    if mock_value is not None:
        for c in new_columns:
            pivoted = pivoted.withColumn(
                c,
                functions.when(functions.col(c) != mock_value, functions.col(c)).cast(
                    agg_column_type  # type: ignore
                ),
            )
    return pivoted

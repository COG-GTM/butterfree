import warnings
from unittest.mock import Mock

import pytest
from pyspark.sql.functions import first, lit

from butterfree.extract.pre_processing import pivot
from butterfree.extract.readers import FileReader

from .conftest import compare_dataframes


class TestPivotTransform:
    def test_pivot_transformation(
        self,
        input_df,
        pivot_df,
    ):
        result_df = pivot(
            dataframe=input_df,
            group_by_columns=["id", "ts"],
            pivot_column="pivot_column",
            agg_column="has_feature",
            aggregation=first,
        )

        # assert
        assert compare_dataframes(
            actual_df=result_df,
            expected_df=pivot_df,
        )

    def test_pivot_transformation_with_forward_fill(
        self,
        input_df,
        pivot_ffill_df,
    ):
        result_df = pivot(
            dataframe=input_df,
            group_by_columns=["id", "ts"],
            pivot_column="pivot_column",
            agg_column="has_feature",
            aggregation=first,
            with_forward_fill=True,
        )

        # assert
        assert compare_dataframes(
            actual_df=result_df,
            expected_df=pivot_ffill_df,
        )

    def test_pivot_transformation_with_forward_fill_and_mock(
        self,
        input_df,
        pivot_ffill_mock_df,
    ):
        result_df = pivot(
            dataframe=input_df,
            group_by_columns=["id", "ts"],
            pivot_column="pivot_column",
            agg_column="has_feature",
            aggregation=first,
            mock_value=-1,
            mock_type="int",
            with_forward_fill=True,
        )

        # assert
        assert compare_dataframes(
            actual_df=result_df,
            expected_df=pivot_ffill_mock_df,
        )

    def test_pivot_transformation_mock_without_type(
        self,
        input_df,
        pivot_ffill_mock_df,
    ):
        with pytest.raises(AttributeError):
            _ = pivot(
                dataframe=input_df,
                group_by_columns=["id", "ts"],
                pivot_column="pivot_column",
                agg_column="has_feature",
                aggregation=first,
                mock_value=-1,
                with_forward_fill=True,
            )

    def test_apply_pivot_transformation(self, input_df, pivot_df):
        # arrange
        file_reader = FileReader("test", "path/to/file", "format")
        file_reader.with_(
            transformer=pivot,
            group_by_columns=["id", "ts"],
            pivot_column="pivot_column",
            agg_column="has_feature",
            aggregation=first,
        )

        # act
        result_df = file_reader._apply_transformations(input_df)

        # assert
        assert compare_dataframes(
            actual_df=result_df,
            expected_df=pivot_df,
        )

    def test_pivot_declared_values_same_as_inferred(self, input_df, pivot_df):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result_df = pivot(
                dataframe=input_df,
                group_by_columns=["id", "ts"],
                pivot_column="pivot_column",
                agg_column="has_feature",
                aggregation=first,
                values=[1, 2, 3, 4],
            )

        # assert
        assert result_df.columns == ["id", "ts", "1", "2", "3", "4"]
        assert compare_dataframes(actual_df=result_df, expected_df=pivot_df)

    def test_pivot_declared_value_without_rows(self, input_df, pivot_df):
        with pytest.warns(UserWarning, match=r"\['5'\] have no rows") as record:
            result_df = pivot(
                dataframe=input_df,
                group_by_columns=["id", "ts"],
                pivot_column="pivot_column",
                agg_column="has_feature",
                aggregation=first,
                values=[1, 2, 3, 4, 5],
            )

        # assert
        assert len([w for w in record if w.category is UserWarning]) == 1
        assert result_df.columns == ["id", "ts", "1", "2", "3", "4", "5"]
        assert dict(result_df.dtypes)["5"] == dict(result_df.dtypes)["1"]
        assert result_df.filter("`5` is not null").count() == 0
        assert compare_dataframes(
            actual_df=result_df.drop("5"),
            expected_df=pivot_df,
        )

    def test_pivot_declared_value_without_rows_forward_fill_and_mock(
        self, input_df, pivot_ffill_mock_df
    ):
        with pytest.warns(UserWarning, match="have no rows"):
            result_df = pivot(
                dataframe=input_df,
                group_by_columns=["id", "ts"],
                pivot_column="pivot_column",
                agg_column="has_feature",
                aggregation=first,
                mock_value=-1,
                mock_type="int",
                with_forward_fill=True,
                values=[1, 2, 3, 4, 5],
            )

        # assert
        assert dict(result_df.dtypes)["5"] == dict(input_df.dtypes)["has_feature"]
        assert result_df.filter("`5` is not null").count() == 0
        assert compare_dataframes(
            actual_df=result_df.drop("5"),
            expected_df=pivot_ffill_mock_df,
        )

    def test_pivot_undeclared_value_warns_by_default(self, input_df, pivot_df):
        with pytest.warns(UserWarning, match=r"not pivoted .*: \['4'\]"):
            result_df = pivot(
                dataframe=input_df,
                group_by_columns=["id", "ts"],
                pivot_column="pivot_column",
                agg_column="has_feature",
                aggregation=first,
                values=[1, 2, 3],
            )

        # assert
        assert compare_dataframes(
            actual_df=result_df,
            expected_df=pivot_df.drop("4"),
        )

    def test_pivot_undeclared_value_raises(self, input_df):
        with pytest.raises(ValueError, match=r"not pivoted .*: \['4'\]"):
            _ = pivot(
                dataframe=input_df,
                group_by_columns=["id", "ts"],
                pivot_column="pivot_column",
                agg_column="has_feature",
                aggregation=first,
                values=[1, 2, 3],
                on_unexpected_values="raise",
            )

    def test_pivot_mismatches_ignored(self, input_df):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result_df = pivot(
                dataframe=input_df,
                group_by_columns=["id", "ts"],
                pivot_column="pivot_column",
                agg_column="has_feature",
                aggregation=first,
                values=[1, 2, 3, 5],
                on_unexpected_values="ignore",
            )

        # assert
        assert result_df.columns == ["id", "ts", "1", "2", "3", "5"]

    @pytest.mark.parametrize(
        "values, on_unexpected_values",
        [([], "warn"), ([1, None], "warn"), ([1, 2], "drop")],
    )
    def test_pivot_invalid_declared_values(self, values, on_unexpected_values):
        dataframe = Mock()

        with pytest.raises(ValueError):
            _ = pivot(
                dataframe=dataframe,
                group_by_columns=["id", "ts"],
                pivot_column="pivot_column",
                agg_column="has_feature",
                aggregation=first,
                values=values,
                on_unexpected_values=on_unexpected_values,
            )

        # assert no Spark job was started
        dataframe.assert_not_called()
        assert dataframe.method_calls == []

    @pytest.mark.parametrize(
        "values", [[1, 1], ["1", "01"], [1, "1"], [1, 1.0], [1, "not a number"]]
    )
    def test_pivot_declared_values_invalid_for_column(self, input_df, values):
        # pivot_column is numeric: the values are duplicated or null after the
        # cast made by Spark
        with pytest.raises(ValueError, match="must be unique, valid categories"):
            _ = pivot(
                dataframe=input_df,
                group_by_columns=["id", "ts"],
                pivot_column="pivot_column",
                agg_column="has_feature",
                aggregation=first,
                values=values,
                on_unexpected_values="ignore",
            )

    def test_pivot_declared_value_named_as_group_by_column(self, input_df):
        with pytest.raises(ValueError, match=r"duplicated columns \['id'\]"):
            _ = pivot(
                dataframe=input_df.withColumn("category", lit("a")),
                group_by_columns=["id", "ts"],
                pivot_column="category",
                agg_column="has_feature",
                aggregation=first,
                values=["a", "id"],
                on_unexpected_values="ignore",
            )

    def test_pivot_declared_values_compared_as_spark_values(self, spark_session):
        input_df = spark_session.createDataFrame(
            [(1, 1e-7, 10), (1, 2.0, 20), (1, -0.0, 40), (1, None, 30)],
            "id long, category double, value long",
        )

        with pytest.raises(ValueError, match=r"not pivoted .*: \[None\]"):
            _ = pivot(
                dataframe=input_df,
                group_by_columns=["id"],
                pivot_column="category",
                agg_column="value",
                aggregation=first,
                values=[1e-7, 2, 0.0],
                on_unexpected_values="raise",
            )

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result_df = pivot(
                dataframe=input_df.dropna(),
                group_by_columns=["id"],
                pivot_column="category",
                agg_column="value",
                aggregation=first,
                values=[1e-7, 2, 0.0],
                on_unexpected_values="raise",
            )

        # assert
        assert result_df.columns == ["id", "1.0E-7", "2", "0.0"]
        assert [tuple(row) for row in result_df.collect()] == [(1, 10, 20, 40)]

    def test_pivot_declared_values_as_spark_resolves_them(self, spark_session):
        # values equal in Python are distinct categories of a string column, and
        # the pivot column is resolved by Spark (case insensitive)
        input_df = spark_session.createDataFrame(
            [(1, "1", 10), (1, "true", 20), (1, "1.0", 30)],
            "id long, category string, value long",
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result_df = pivot(
                dataframe=input_df,
                group_by_columns=["id"],
                pivot_column="Category",
                agg_column="value",
                aggregation=first,
                values=[True, 1, 1.0],
                on_unexpected_values="raise",
            )

        # assert
        assert result_df.columns == ["id", "true", "1", "1.0"]
        assert [tuple(row) for row in result_df.collect()] == [(1, 20, 10, 30)]

    def test_pivot_declared_values_checked_after_mock_cast(self, spark_session):
        input_df = spark_session.createDataFrame(
            [(1, "01"), (1, "2")], "id long, category string"
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result_df = pivot(
                dataframe=input_df,
                group_by_columns=["id"],
                pivot_column="category",
                agg_column="category",
                aggregation=first,
                mock_value=-1,
                mock_type="int",
                values=[1, 2],
                on_unexpected_values="raise",
            )

        # assert
        assert [tuple(row) for row in result_df.collect()] == [(1, "1", "2")]

    def test_pivot_reports_bounded_undeclared_values(self, spark_session):
        input_df = spark_session.range(100).selectExpr(
            "1 as id", "cast(id as string) as category", "id as value"
        )

        with pytest.warns(UserWarning, match="not pivoted") as record:
            _ = pivot(
                dataframe=input_df,
                group_by_columns=["id"],
                pivot_column="category",
                agg_column="value",
                aggregation=first,
                values=["0", "1", "absent"],
            )

        # assert
        messages = [str(w.message) for w in record if w.category is UserWarning]
        assert len(messages) == 2
        assert "['absent'] have no rows" in messages[0]
        assert len(messages[1].split(": ")[-1].split(", ")) == 10

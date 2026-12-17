import warnings
from unittest.mock import Mock

import pytest
from pyspark.sql.functions import first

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
        with pytest.warns(UserWarning, match=r"\['4'\] that are not in the declared"):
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
        with pytest.raises(ValueError, match=r"\['4'\] that are not in the declared"):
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
        [([], "warn"), ([1, 1], "warn"), ([1, None], "warn"), ([1, 2], "drop")],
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

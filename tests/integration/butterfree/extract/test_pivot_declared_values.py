import pytest
from pyspark.errors import AnalysisException
from pyspark.sql import functions

from butterfree.clients import SparkClient
from butterfree.constants import DataType
from butterfree.extract import Source
from butterfree.extract.pre_processing import filter, pivot
from butterfree.extract.readers import TableReader
from butterfree.transform import FeatureSet
from butterfree.transform.aggregated_feature_set import AggregatedFeatureSet
from butterfree.transform.features import Feature, KeyFeature, TimestampFeature
from butterfree.transform.transformations import AggregatedTransform
from butterfree.transform.utils import Function

AMENITIES = ["balcony", "fridge", "oven", "pool"]
FULL_WINDOW = "ts <= '2020-09-05'"
INCREMENTAL_WINDOW = "ts > '2020-09-05'"  # no events for the "pool" amenity


@pytest.fixture()
def amenity_events_view(spark_session):
    data = [
        (1, "2020-09-01", "fridge", False),
        (1, "2020-09-01", "oven", True),
        (1, "2020-09-01", "pool", False),
        (2, "2020-09-02", "balcony", False),
        (1, "2020-09-04", "pool", True),
        (1, "2020-09-05", "balcony", True),
        (1, "2020-09-06", "fridge", False),
        (1, "2020-09-06", "oven", True),
        (2, "2020-09-07", "balcony", False),
        (1, "2020-09-08", "balcony", True),
    ]
    spark_session.createDataFrame(
        data, "id long, ts string, amenity string, has boolean"
    ).withColumn("ts", functions.to_timestamp("ts")).createOrReplaceTempView(
        "amenity_events"
    )
    return "amenity_events"


def construct_source(table, window, values=None):
    reader = (
        TableReader(id="amenities", table=table)
        .with_(filter, condition=window)
        .with_(
            pivot,
            group_by_columns=["id", "ts"],
            pivot_column="amenity",
            agg_column="has",
            aggregation=functions.first,
            values=values,
        )
    )
    return Source(readers=[reader], query="select * from amenities").construct(
        client=SparkClient()
    )


def create_aggregated_feature_set():
    return AggregatedFeatureSet(
        name="house_amenities_agg",
        entity="house",
        description="Amenity events by house.",
        keys=[KeyFeature(name="id", description="House id.", dtype=DataType.BIGINT)],
        timestamp=TimestampFeature(from_column="ts"),
        features=[
            Feature(
                name=f"{amenity}_amenity",
                description=f"Events for the {amenity} amenity.",
                transformation=AggregatedTransform(
                    functions=[Function(functions.count, DataType.INTEGER)]
                ),
                from_column=amenity,
            )
            for amenity in AMENITIES
        ],
    )


def create_feature_set():
    return FeatureSet(
        name="house_amenities",
        entity="house",
        description="Amenities by house.",
        keys=[KeyFeature(name="id", description="House id.", dtype=DataType.BIGINT)],
        timestamp=TimestampFeature(from_column="ts"),
        features=[
            Feature(
                name=f"{amenity}_amenity",
                description=f"House has the {amenity} amenity.",
                dtype=DataType.BOOLEAN,
                from_column=amenity,
            )
            for amenity in AMENITIES
        ],
    )


class TestPivotDeclaredValues:
    @pytest.mark.parametrize(
        "create", [create_aggregated_feature_set, create_feature_set]
    )
    def test_missing_category_breaks_feature_set_without_values(
        self, amenity_events_view, create
    ):
        # the default behavior is unchanged: columns are inferred from the data
        source_df = construct_source(amenity_events_view, INCREMENTAL_WINDOW)

        assert "pool" not in source_df.columns
        with pytest.raises(AnalysisException, match="pool"):
            create().construct(source_df, SparkClient())

    def test_aggregated_feature_set_with_missing_category(self, amenity_events_view):
        with pytest.warns(UserWarning, match=r"\['pool'\] have no rows"):
            source_df = construct_source(
                amenity_events_view, INCREMENTAL_WINDOW, values=AMENITIES
            )

        output_df = create_aggregated_feature_set().construct(source_df, SparkClient())

        assert source_df.columns == ["id", "ts"] + AMENITIES
        assert [
            tuple(row)
            for row in output_df.select(
                "id",
                functions.date_format("timestamp", "yyyy-MM-dd"),
                *[f"{amenity}_amenity__count" for amenity in AMENITIES],
            )
            .orderBy("timestamp")
            .collect()
        ] == [
            (1, "2020-09-06", 0, 1, 1, 0),
            (2, "2020-09-07", 1, 0, 0, 0),
            (1, "2020-09-08", 1, 0, 0, 0),
        ]

    def test_feature_set_with_missing_category(self, amenity_events_view):
        with pytest.warns(UserWarning, match=r"\['pool'\] have no rows"):
            source_df = construct_source(
                amenity_events_view, INCREMENTAL_WINDOW, values=AMENITIES
            )

        output_df = create_feature_set().construct(source_df, SparkClient())

        assert dict(output_df.dtypes)["pool_amenity"] == "boolean"
        assert [
            tuple(row)
            for row in output_df.select(
                "id",
                functions.date_format("timestamp", "yyyy-MM-dd"),
                *[f"{amenity}_amenity" for amenity in AMENITIES],
            )
            .orderBy("timestamp")
            .collect()
        ] == [
            (1, "2020-09-06", None, False, True, None),
            (2, "2020-09-07", False, None, None, None),
            (1, "2020-09-08", True, None, None, None),
        ]

    @pytest.mark.parametrize(
        "create", [create_aggregated_feature_set, create_feature_set]
    )
    def test_declared_values_do_not_change_full_window(
        self, amenity_events_view, create
    ):
        inferred_df = create().construct(
            construct_source(amenity_events_view, FULL_WINDOW), SparkClient()
        )
        declared_df = create().construct(
            construct_source(amenity_events_view, FULL_WINDOW, values=AMENITIES),
            SparkClient(),
        )

        assert declared_df.schema == inferred_df.schema
        assert sorted(declared_df.collect()) == sorted(inferred_df.collect())

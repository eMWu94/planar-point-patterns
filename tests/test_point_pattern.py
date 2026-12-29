"""Tests for PointPattern, input validation and exports."""

from dataclasses import FrozenInstanceError

import geopandas as gpd
import numpy as np
import pointpats
import pytest
from pyproj import CRS
from shapely.geometry import MultiPolygon, Point, Polygon, box, shape

from planar_point_patterns import PointPattern, point_pattern


@pytest.fixture
def projected_data():
    """Provide point coordinates and a 1 km² observation window."""
    coordinates = np.array(
        [
            [500_200.0, 500_300.0],
            [500_700.0, 500_800.0],
        ]
    )

    window = box(
        500_000.0,
        500_000.0,
        501_000.0,
        501_000.0,
    )

    return coordinates, window


@pytest.fixture
def export_pattern(projected_data):
    """Provide a projected point pattern for export tests."""
    coordinates, window = projected_data

    return PointPattern(coordinates, window, crs=2180)


@pytest.fixture
def multipart_window_with_hole():
    """Provide two disjoint components with a hole in the first component."""
    shell = box(500_000, 5_500_000, 504_000, 5_504_000)
    hole = box(501_000, 5_501_000, 503_000, 5_503_000)
    first_component = Polygon(shell.exterior.coords, [hole.exterior.coords])
    second_component = box(506_000, 5_500_000, 508_000, 5_504_000)
    return MultiPolygon([first_component, second_component])


# PointPattern construction and validation


def test_pattern_owns_independent_read_only_coordinates(projected_data):
    """Verify identity-based equality and independent, read-only coordinates."""
    source, window = projected_data
    expected = source.copy()
    pattern = PointPattern(source, window)

    assert pattern != PointPattern(source, window)
    assert pattern.window is window

    source[0] = [500_400.0, 500_500.0]
    writable_copy = pattern.to_numpy(copy=True)
    writable_copy[1] = [500_600.0, 500_900.0]

    assert len(pattern) == pattern.n_points == 2
    assert pattern.coordinates.dtype == np.float64
    np.testing.assert_array_equal(pattern.coordinates, expected)

    with pytest.raises(ValueError, match="WRITEABLE"):
        pattern.coordinates.setflags(write=True)


def test_to_numpy_returns_read_only_view(projected_data):
    """Return a read-only view by default when exporting to NumPy."""
    coordinates, window = projected_data
    pattern = PointPattern(coordinates, window)

    result = pattern.to_numpy()

    np.testing.assert_array_equal(result, coordinates)
    assert np.shares_memory(result, pattern.coordinates)
    assert not result.flags.writeable


def test_window_cannot_be_reassigned(projected_data):
    """Verify that assigning a new window raises FrozenInstanceError."""
    coordinates, window = projected_data
    pattern = PointPattern(coordinates, window)

    with pytest.raises(FrozenInstanceError):
        pattern.window = box(
            500_000.0,
            500_000.0,
            502_000.0,
            502_000.0,
        )


def test_multipart_window_is_supported():
    """Allow a pattern to retain a window with disjoint polygons."""
    window = MultiPolygon(
        [
            box(500_000.0, 500_000.0, 501_000.0, 501_000.0),
            box(502_000.0, 502_000.0, 503_000.0, 503_000.0),
        ]
    )

    coordinates = np.array(
        [
            [500_200.0, 500_300.0],
            [502_700.0, 502_800.0],
        ]
    )

    pattern = PointPattern(coordinates, window)

    assert len(pattern) == 2
    assert pattern.window is window
    np.testing.assert_array_equal(pattern.coordinates, coordinates)


@pytest.mark.parametrize(
    "coordinates",
    [pytest.param(np.empty((0, 2)), id="empty-array"), pytest.param(None, id="none")],
)
def test_empty_pattern(projected_data, coordinates):
    """Allow zero points while preserving the (0, 2) coordinate shape."""
    _, window = projected_data
    pattern = PointPattern(coordinates, window)

    assert len(pattern) == 0
    assert pattern.window is window
    assert pattern.coordinates.shape == (0, 2)
    assert pattern.coordinates.dtype == np.float64


def test_pattern_negative_coordinates():
    """Verify support for large negative and mixed-sign coordinates."""
    coordinates = np.array(
        [
            [-500_800.0, -500_700.0],
            [-500_200.0, 500_300.0],
            [500_200.0, -500_300.0],
            [500_700.0, 500_800.0],
            [0.0, 0.0],
        ]
    )

    window = box(
        -501_000.0,
        -501_000.0,
        501_000.0,
        501_000.0,
    )

    pattern = PointPattern(coordinates, window)

    assert len(pattern) == 5
    assert pattern.window is window
    assert pattern.crs is None
    np.testing.assert_array_equal(pattern.coordinates, coordinates)


def test_constructor_validates_coordinates(projected_data):
    """Reject malformed coordinates through the public constructor."""
    _, window = projected_data

    coordinates = np.array(
        [
            [500_200.0, 500_300.0, 1_000.0],
        ]
    )

    with pytest.raises(ValueError, match="shape"):
        PointPattern(coordinates, window)


def test_constructor_rejects_masked_coordinate_rows(projected_data):
    """Reject a masked row whose underlying point is inside the window."""
    coordinates, window = projected_data
    row = np.ma.array(coordinates[0], mask=[False, True])

    with pytest.raises(ValueError, match="masked"):
        PointPattern([row], window)


def test_constructor_rejects_none_in_coordinate_row(projected_data):
    """Reject None within a point even though it can describe an empty pattern."""
    _, window = projected_data

    with pytest.raises(ValueError, match="missing"):
        PointPattern([(500_200, None)], window)


def test_constructor_validates_window(projected_data):
    """Reject an empty window through the public constructor."""
    coordinates, _ = projected_data

    with pytest.raises(ValueError, match="empty"):
        PointPattern(coordinates, Polygon())


def test_constructor_accepts_window_boundaries(multipart_window_with_hole):
    """Accept points on shell and hole edges and within either component."""
    coordinates = [
        [500_000, 5_502_000],
        [501_000, 5_502_000],
        [500_500, 5_502_000],
        [507_000, 5_502_000],
    ]

    pattern = PointPattern(coordinates, multipart_window_with_hole)

    np.testing.assert_array_equal(pattern.coordinates, coordinates)


@pytest.mark.parametrize(
    "uncovered_point",
    [
        pytest.param([499_000, 5_502_000], id="outside"),
        pytest.param([502_000, 5_502_000], id="hole-interior"),
        pytest.param([505_000, 5_502_000], id="between-components"),
    ],
)
def test_constructor_rejects_points_outside_window(
    multipart_window_with_hole, uncovered_point
):
    """Reject the pattern when any supplied point falls outside its window."""
    coordinates = [[500_500, 5_502_000], uncovered_point]

    with pytest.raises(ValueError, match="within or on the boundary"):
        PointPattern(coordinates, multipart_window_with_hole)


def test_from_validated_skips_input_validation(projected_data, monkeypatch):
    """Store validated coordinates, window, and CRS without validating again."""
    coordinates, window = projected_data
    crs = CRS.from_epsg(2180)

    def repeat_validation(*args, **kwargs):
        pytest.fail("PointPattern inputs have already been validated")

    monkeypatch.setattr(point_pattern, "validate_coordinates", repeat_validation)
    monkeypatch.setattr(
        point_pattern, "validate_coordinates_in_window", repeat_validation
    )
    monkeypatch.setattr(point_pattern, "validate_window", repeat_validation)
    monkeypatch.setattr(point_pattern, "validate_crs", repeat_validation)

    pattern = PointPattern._from_validated(coordinates, window, crs=crs)

    assert pattern.window is window
    assert pattern.crs is crs
    assert not pattern.coordinates.flags.writeable
    np.testing.assert_array_equal(pattern.coordinates, coordinates)


# Coordinate reference system


def test_pattern_without_crs(projected_data):
    """Verify that a point pattern can be created without a CRS."""
    coordinates, window = projected_data
    pattern = PointPattern(coordinates, window)

    assert pattern.crs is None


@pytest.mark.parametrize(
    "crs",
    [
        2180,
        np.int32(2180),
        np.int64(2180),
        "EPSG:2180",
        CRS.from_epsg(2180),
    ],
)
def test_pattern_crs_normalization(projected_data, crs):
    """Normalize supported CRS inputs without modifying spatial data."""
    coordinates, window = projected_data
    pattern = PointPattern(coordinates, window, crs=crs)

    assert isinstance(pattern.crs, CRS)
    assert pattern.crs == CRS.from_epsg(2180)
    assert pattern.window is window
    np.testing.assert_array_equal(pattern.coordinates, coordinates)


def test_pattern_retains_projected_bound_crs(projected_data):
    """Preserve the datum transformation of a projected bound CRS."""
    coordinates, window = projected_data
    definition = (
        "+proj=tmerc +lat_0=0 +lon_0=15 +k=1 +ellps=bessel "
        "+units=m +type=crs +towgs84=100,200,300"
    )
    expected_crs = CRS.from_user_input(definition)

    pattern = PointPattern(coordinates, window, crs=definition)

    assert pattern.crs.is_bound
    assert pattern.crs == expected_crs
    assert pattern.to_geodataframe().crs == expected_crs
    assert pattern.window is window
    np.testing.assert_array_equal(pattern.coordinates, coordinates)


def test_pattern_crs_none(projected_data):
    """Verify that None is accepted as an explicit CRS input."""
    coordinates, window = projected_data
    pattern = PointPattern(coordinates, window, crs=None)

    assert pattern.crs is None


def test_pattern_crs_cannot_be_reassigned(projected_data):
    """Verify that assigning a new CRS raises FrozenInstanceError."""
    coordinates, window = projected_data
    pattern = PointPattern(coordinates, window, crs=2180)

    with pytest.raises(FrozenInstanceError):
        pattern.crs = CRS.from_epsg(3857)


@pytest.mark.parametrize(
    "crs",
    [
        "EPSG:4326",
        "EPSG:4978",
        "EPSG:5703",
        "EPSG:7405",
        "+proj=longlat +ellps=bessel +type=crs +towgs84=100,200,300",
    ],
    ids=[
        "geographic",
        "geocentric",
        "vertical",
        "compound",
        "bound-geographic",
    ],
)
def test_pattern_unsupported_crs(projected_data, crs):
    """Reject coordinate reference systems unsuitable for planar patterns."""
    coordinates, window = projected_data

    with pytest.raises(ValueError):
        PointPattern(coordinates, window, crs=crs)


@pytest.mark.parametrize("crs", ["invalid-crs", "EPSG:999999"])
def test_pattern_invalid_crs(projected_data, crs):
    """Verify that invalid CRS definitions raise ValueError."""
    coordinates, window = projected_data

    with pytest.raises(ValueError):
        PointPattern(coordinates, window, crs=crs)


@pytest.mark.parametrize(
    "crs",
    [
        True,
        False,
        np.bool_(True),
        2180.0,
        np.timedelta64(2180, "ns"),
        [2180],
    ],
)
def test_pattern_invalid_crs_type(projected_data, crs):
    """Verify that unsupported CRS input types raise TypeError."""
    coordinates, window = projected_data

    with pytest.raises(TypeError):
        PointPattern(coordinates, window, crs=crs)


# GeoPandas export


def test_to_geodataframe_type_and_coordinates(export_pattern):
    """Verify the exported type, point count and coordinates."""
    result = export_pattern.to_geodataframe()

    assert isinstance(result, gpd.GeoDataFrame)
    assert len(result) == export_pattern.n_points
    assert result.columns.tolist() == ["geometry"]
    assert result.geom_type.eq("Point").all()

    coordinates = np.column_stack((result.geometry.x, result.geometry.y))

    np.testing.assert_array_equal(coordinates, export_pattern.coordinates)


def test_to_geodataframe_preserves_crs(export_pattern):
    """Verify that the coordinate reference system is preserved."""
    result = export_pattern.to_geodataframe()

    assert result.crs == export_pattern.crs


def test_to_geodataframe_without_crs(projected_data):
    """Allow exporting a point pattern without a defined CRS."""
    coordinates, window = projected_data
    pattern = PointPattern(coordinates, window)

    result = pattern.to_geodataframe()

    assert result.crs is None


def test_to_geodataframe_empty_pattern(export_pattern):
    """Preserve the geometry column and CRS for an empty pattern."""
    pattern = PointPattern(
        np.empty((0, 2)),
        export_pattern.window,
        crs=export_pattern.crs,
    )

    result = pattern.to_geodataframe()

    assert isinstance(result, gpd.GeoDataFrame)
    assert result.empty
    assert result.columns.tolist() == ["geometry"]
    assert result.crs == pattern.crs


def test_to_geodataframe_is_independent(export_pattern):
    """Verify that modifying the export leaves the source unchanged."""
    coordinates = export_pattern.to_numpy(copy=True)

    result = export_pattern.to_geodataframe()
    result.loc[0, "geometry"] = Point(500_400.0, 500_500.0)

    assert result.loc[0, "geometry"] == Point(500_400.0, 500_500.0)
    np.testing.assert_array_equal(export_pattern.coordinates, coordinates)


# PySAL export


def test_to_pointpats_type_and_coordinates(export_pattern):
    """Verify the exported type, point count and coordinates."""
    result = export_pattern.to_pointpats()

    assert isinstance(result, pointpats.PointPattern)
    assert result.n == export_pattern.n_points

    np.testing.assert_array_equal(
        result.points.to_numpy(),
        export_pattern.coordinates,
    )


def test_to_pointpats_preserves_window(export_pattern):
    """Preserve the observation window instead of the point bounding box."""
    result = export_pattern.to_pointpats()

    assert isinstance(result.window, pointpats.Window)
    assert result.window.area == pytest.approx(export_pattern.window.area)

    np.testing.assert_allclose(
        result.window.bbox,
        export_pattern.window.bounds,
    )

    assert result.lambda_window == pytest.approx(
        export_pattern.n_points / export_pattern.window.area
    )


def test_to_pointpats_multipart_window():
    """Preserve disjoint polygon components of the observation window."""
    window = MultiPolygon(
        [
            box(500_000.0, 500_000.0, 501_000.0, 501_000.0),
            box(502_000.0, 502_000.0, 503_000.0, 503_000.0),
        ]
    )

    coordinates = np.array(
        [
            [500_200.0, 500_300.0],
            [502_700.0, 502_800.0],
        ]
    )

    pattern = PointPattern(coordinates, window, crs=2180)

    result = pattern.to_pointpats()

    assert len(result.window.parts) == 2
    assert result.window.area == pytest.approx(window.area)
    assert result.window.contains_point((500_200.0, 500_300.0))
    assert result.window.contains_point((502_700.0, 502_800.0))
    assert not result.window.contains_point((501_500.0, 501_500.0))


def test_to_pointpats_window_with_hole():
    """Preserve an interior hole in the observation window."""
    exterior = box(
        500_000.0,
        500_000.0,
        501_000.0,
        501_000.0,
    )

    hole = box(
        500_400.0,
        500_400.0,
        500_600.0,
        500_600.0,
    )

    window = Polygon(
        exterior.exterior.coords,
        holes=[hole.exterior.coords],
    )

    pattern = PointPattern(
        [[500_200.0, 500_300.0]],
        window,
        crs=2180,
    )

    result = pattern.to_pointpats()

    assert len(result.window.holes) == 1
    assert result.window.area == pytest.approx(window.area)
    assert result.window.contains_point((500_200.0, 500_300.0))
    assert not result.window.contains_point((500_500.0, 500_500.0))


def test_to_pointpats_multipart_window_with_hole():
    """Preserve disjoint polygon components and their excluded areas."""
    exterior = box(
        500_000.0,
        500_000.0,
        501_000.0,
        501_000.0,
    )

    hole = box(
        500_400.0,
        500_400.0,
        500_600.0,
        500_600.0,
    )

    polygon = Polygon(
        exterior.exterior.coords,
        holes=[hole.exterior.coords],
    )

    window = MultiPolygon(
        [
            box(502_000.0, 502_000.0, 503_000.0, 503_000.0),
            polygon,
        ]
    )

    coordinates = np.array(
        [
            [500_200.0, 500_300.0],
            [502_700.0, 502_800.0],
        ]
    )

    pattern = PointPattern(coordinates, window, crs=2180)

    result = pattern.to_pointpats()

    assert len(result.window.parts) == 2
    assert len(result.window.holes) == 1
    assert result.window.area == pytest.approx(window.area)
    assert result.window.contains_point((500_200.0, 500_300.0))
    assert result.window.contains_point((502_700.0, 502_800.0))
    assert not result.window.contains_point((500_500.0, 500_500.0))
    assert not result.window.contains_point((501_500.0, 501_500.0))


def test_to_pointpats_round_trips_multipart_holes(multipart_window_with_hole):
    """Keep holes attached to their own polygon when converting back to Shapely."""
    first_component, second_shell = multipart_window_with_hole.geoms
    second_hole = box(506_500, 5_501_000, 507_500, 5_503_000)
    second_component = Polygon(
        second_shell.exterior.coords, [second_hole.exterior.coords]
    )
    window = MultiPolygon([first_component, second_component])
    pattern = PointPattern([[500_500, 5_502_000]], window)

    exported_window = pattern.to_pointpats().window
    recovered_window = shape(exported_window)

    assert exported_window.area == pytest.approx(window.area)
    assert not exported_window.contains_point((502_000, 5_502_000))
    assert not exported_window.contains_point((507_000, 5_502_000))
    assert recovered_window.is_valid
    assert recovered_window.equals(window)


def test_to_pointpats_rejects_island_inside_hole():
    """Reject windows whose nested components PySAL cannot represent."""
    exterior = box(
        500_000.0,
        500_000.0,
        501_000.0,
        501_000.0,
    )

    hole = box(
        500_200.0,
        500_200.0,
        500_800.0,
        500_800.0,
    )

    island = box(
        500_400.0,
        500_400.0,
        500_600.0,
        500_600.0,
    )

    polygon = Polygon(
        exterior.exterior.coords,
        holes=[hole.exterior.coords],
    )

    window = MultiPolygon([polygon, island])

    pattern = PointPattern(
        [[500_500.0, 500_500.0]],
        window,
        crs=2180,
    )

    with pytest.raises(ValueError, match="within holes"):
        pattern.to_pointpats()


def test_to_pointpats_empty_pattern(export_pattern):
    """Preserve an empty point pattern and its observation window."""
    pattern = PointPattern(
        np.empty((0, 2)),
        export_pattern.window,
        crs=export_pattern.crs,
    )

    result = pattern.to_pointpats()

    assert isinstance(result, pointpats.PointPattern)
    assert result.n == 0
    assert result.points.shape == (0, 2)
    assert result.window.area == pytest.approx(export_pattern.window.area)


def test_to_pointpats_is_independent(export_pattern):
    """Verify that modifying the export leaves the source unchanged."""
    coordinates = export_pattern.to_numpy(copy=True)

    result = export_pattern.to_pointpats()
    result.points.iloc[0, 0] = 500_400.0

    assert result.points.iloc[0, 0] == 500_400.0
    np.testing.assert_array_equal(export_pattern.coordinates, coordinates)

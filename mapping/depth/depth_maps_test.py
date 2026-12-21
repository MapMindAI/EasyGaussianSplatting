import cv2
import numpy as np
import pytest

from mapping.depth.depth_maps import (
    DepthFilter,
    DepthMap,
    depth_map_from_message,
    depth_message,
    depth_path,
    depth_rows,
    holds_depth,
    load_depth_map,
    save_depth_map,
    save_empty_depth_map,
    supervised_depth,
    training_masks,
    upsample,
    without_depth_discontinuities,
)


def test_maps_round_trip_with_confidence_and_scale(tmp_path):
    path = depth_path(tmp_path, "front/frame.jpg")
    depth = np.array([[0.0, 1.5], [80.0, 1000.0]])

    save_depth_map(path, depth, [[0.2, 0.5], [1.0, 50.0]], 3.5)

    loaded = load_depth_map(path)
    assert path.name == "frame.jpg.npz"
    np.testing.assert_allclose(loaded.depth, depth, rtol=1e-3)
    # Stored in steps of 0.05, saturating at 12.75.
    np.testing.assert_allclose(loaded.confidence, [[0.2, 0.5], [1.0, 12.75]], rtol=1e-6)
    assert loaded.scale == 3.5
    assert [entry.name for entry in path.parent.iterdir()] == ["frame.jpg.npz"]


def test_the_header_tells_whether_a_map_holds_depth(tmp_path):
    save_empty_depth_map(tmp_path / "empty.npz")
    save_depth_map(tmp_path / "full.npz", np.ones((2, 3)), np.ones((2, 3)), 1.0)

    assert not holds_depth(tmp_path / "empty.npz")
    assert holds_depth(tmp_path / "full.npz")


def test_an_empty_map_means_no_depth(tmp_path):
    save_empty_depth_map(tmp_path / "empty.npz")

    assert load_depth_map(tmp_path / "empty.npz") is None


def test_depth_beyond_float16_is_refused(tmp_path):
    with pytest.raises(ValueError, match="float16"):
        save_depth_map(tmp_path / "far.npz", [[1e5]], [[1.0]], 1.0)


def test_supervised_depth_filters_confidence_scaled_range_and_mask():
    depth = np.full((4, 4), 2.0, dtype=np.float32)
    depth[0, 0] = 40.0  # 20 model units at scale 2: beyond max_depth.
    confidence = np.full((4, 4), 1.0, dtype=np.float32)
    confidence[1] = 0.4
    mask = np.ones((8, 8), dtype=bool)
    mask[6:] = False  # Covers the map's last row once resized.

    kept = supervised_depth(DepthMap(depth, confidence, 2.0), mask, DepthFilter(0.5, 0.1, 5.0))

    assert kept[0, 0] == 0
    assert (kept[1] == 0).all() and (kept[3] == 0).all()
    assert (kept[2] == 2.0).all() and (kept[0, 1:] == 2.0).all()
    lenient = supervised_depth(DepthMap(depth, confidence, 2.0), None, DepthFilter(0.3, 0.1, 5.0))
    assert (lenient[1:] == 2.0).all()


def test_training_masks_read_listed_masks_only(tmp_path):
    (tmp_path / "front").mkdir()
    cv2.imwrite(str(tmp_path / "front" / "a.jpg.png"), np.array([[0, 255]], dtype=np.uint8))

    mask = training_masks(tmp_path)

    assert mask("front/a.jpg").tolist() == [[False, True]]
    assert mask("front/b.jpg") is None
    assert training_masks(None)("front/a.jpg") is None


def test_depth_discontinuities_are_zeroed_whatever_the_scale():
    depth = np.ones((20, 20), dtype=np.float32)
    depth[10:] = 2.0

    for scale in (0.01, 1.0, 100.0):
        kept = without_depth_discontinuities(depth * scale)
        assert (kept[9:11] == 0).any(axis=0).all()
        assert (kept[:8] == scale).all() and (kept[12:] == 2 * scale).all()


def test_upsample_interpolates_between_valid_pixels_only():
    depth = np.array([[1.0, 3.0, 0.0]], dtype=np.float32).repeat(2, axis=0)

    upsampled = upsample(depth, 6, 4)

    # Inside the valid pair the depth blends; nothing blends toward the hole.
    assert upsampled[:, 0].tolist() == [1.0] * 4
    assert 1.0 < upsampled[0, 2] < 3.0
    assert (upsampled[:, 4:] == 0).all()


def test_depth_rows_put_each_kept_map_pixel_at_its_centre_in_the_image():
    depth = np.array([[4.0, 5.0], [6.0, 0.0]], dtype=np.float32)

    # A 2 x 2 map of a 9 x 5 image: each cell covers 4.5 x 2.5 pixels, centred
    # on pixel x 1.75 and 6.25, y 0.75 and 3.25.
    rows = depth_rows(depth, 9, 5)

    np.testing.assert_allclose(rows, [
        [1.75 / 8, 0.75 / 4, 4.0],
        [6.25 / 8, 0.75 / 4, 5.0],
        [1.75 / 8, 3.25 / 4, 6.0],
    ])


def test_depth_rows_stay_inside_an_image_smaller_than_the_map():
    rows = depth_rows(np.ones((4, 4), dtype=np.float32), 2, 2)

    assert rows[:, :2].min() == 0 and rows[:, :2].max() == 1


def test_depth_message_round_trip_at_stored_precision():
    depth = np.array([[1.0, 2.5, 0.0], [4.0, 0.333, 7.0]], dtype=np.float32)
    confidence = np.array([[0.0, 0.5, 1.0], [3.0, 20.0, 0.12]], dtype=np.float32)
    restored = depth_map_from_message(depth_message(DepthMap(depth, confidence, 0.25)))
    np.testing.assert_array_equal(restored.depth, depth.astype(np.float16).astype(np.float32))
    np.testing.assert_allclose(restored.confidence, [[0, 0.5, 1], [3, 12.75, 0.1]], atol=1e-6)
    assert restored.scale == 0.25

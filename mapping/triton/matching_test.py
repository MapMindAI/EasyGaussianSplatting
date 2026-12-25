from types import SimpleNamespace

import numpy as np
import pycolmap
import pytest

from mapping.triton import matching
from mapping.triton.matching import (
    PairSelection,
    _retrieval_pairs,
    _sequential_pairs,
    match_features,
    most_similar_pairs,
)

# One face, four frames: frames 0-1 from one video, 2-3 from the next.
SEQUENCES = {(1, 0): [10, 11], (1, 1): [12, 13]}


def test_retrieval_exclusion_stops_at_video_boundaries():
    global_features = {
        image_id: np.ones(4, dtype=np.float32)
        for sequence in SEQUENCES.values() for image_id in sequence
    }
    selection = PairSelection(num_retrieval=3, num_retrieval_excluded=5)

    pairs = _retrieval_pairs(SEQUENCES, global_features, selection, {})

    assert pairs == {(10, 12), (10, 13), (11, 12), (11, 13)}


def test_retrieval_skips_images_too_far_apart_by_gps():
    # The most similar image, 11, is too far from 10; 13 has no GPS.
    global_features = {
        10: np.array([1.0, 0.0]), 11: np.array([1.0, 0.0]),
        12: np.array([1.0, 0.5]), 13: np.array([1.0, 1.0]),
    }
    positions = {10: (500000.0, 2500000.0), 11: (500300.0, 2500400.0), 12: (500030.0, 2500040.0)}
    sequences = {(1, video): [image_id] for video, image_id in enumerate(global_features)}

    def pairs(max_retrieval_distance):
        selection = PairSelection(
            num_retrieval=1, max_retrieval_distance=max_retrieval_distance
        )
        return _retrieval_pairs(sequences, global_features, selection, positions)

    assert (10, 11) in pairs(np.inf)
    # The next most similar image within reach takes its place.
    assert pairs(100.0) == {(10, 12), (11, 13), (12, 13)}


def test_most_similar_pairs_match_queries_only_to_candidates():
    # The other query, 12, is the most similar to 11 but no candidate.
    global_features = {
        10: np.array([1.0, 1.0]), 11: np.array([1.0, 0.0]),
        12: np.array([1.0, 0.0]), 13: np.array([1.0, 0.5]),
    }

    assert most_similar_pairs([11, 12], [10, 13], global_features, {}, 1, 100.0) == {
        (11, 13), (12, 13)
    }
    # More neighbours than candidates pairs them all.
    assert most_similar_pairs([11], [10, 13], global_features, {}, 3, 100.0) == {
        (10, 11), (11, 13)
    }


def test_sequential_pairs_stop_at_video_boundaries():
    assert _sequential_pairs(SEQUENCES, 3) == {(10, 11), (12, 13)}


class _FixedMatcher:
    """Matches the first `num_matches` keypoints, each to its true counterpart."""

    def __init__(self, num_matches):
        self.num_matches = num_matches
        self.num_calls = 0

    def match(self, image1, image2):
        self.num_calls += 1
        return np.repeat(np.arange(self.num_matches, dtype=np.uint32)[:, None], 2, axis=1)


@pytest.fixture
def two_image_workspace(tmp_path, monkeypatch):
    """Two views of the same 60 points, selected as the only pair."""
    points = np.random.default_rng(0).uniform([-2, -2, 4], [2, 2, 8], (60, 3))
    with pycolmap.Database.open(tmp_path / "database.db") as database:
        camera = pycolmap.Camera.create_from_model_id(
            1, pycolmap.CameraModelId.PINHOLE, 500, 1000, 1000
        )
        camera_id = database.write_camera(camera)
        for index in range(2):
            image_id = database.write_image(
                pycolmap.Image(name=f"{index}.jpg", camera_id=camera_id)
            )
            in_camera = points - [index, 0, 0]
            keypoints = 500 * in_camera[:, :2] / in_camera[:, 2:] + 500
            database.write_keypoints(image_id, keypoints.astype(np.float32))
            database.write_descriptors(
                image_id,
                pycolmap.FeatureDescriptors.from_float(
                    pycolmap.FeatureDescriptorsFloat(
                        data=np.zeros((60, 256), np.float32),
                        type=pycolmap.FeatureExtractorType.SIFT,
                    )
                ),
            )
    # conftest.py's stubs of these take no arguments.
    monkeypatch.setattr(matching, "LocalFeatures", SimpleNamespace)
    monkeypatch.setattr(
        matching, "MatchImage", lambda name, size, features: SimpleNamespace(features=features)
    )
    monkeypatch.setattr(matching, "select_pairs", lambda *_: [(1, 2)])
    monkeypatch.setattr(matching, "read_global_features", lambda _: {})
    return tmp_path


@pytest.mark.parametrize(
    "num_matches, num_fallback_matches, num_fallback_calls, num_kept",
    [
        (40, 60, 0, 40),  # Enough matches: the fallback is not called.
        (10, 60, 1, 60),
        (0, 60, 1, 60),
        (12, 0, 1, 12),  # The fallback fails too: the matcher's result stays.
    ],
)
def test_fallback_matches_only_failed_pairs(
    two_image_workspace, num_matches, num_fallback_matches, num_fallback_calls, num_kept
):
    fallback_matcher = _FixedMatcher(num_fallback_matches)

    match_features(
        two_image_workspace, _FixedMatcher(num_matches), PairSelection(), [0],
        num_threads=1, fallback_matcher=fallback_matcher,
    )

    assert fallback_matcher.num_calls == num_fallback_calls
    with pycolmap.Database.open(two_image_workspace / "database.db") as database:
        assert len(database.read_matches(1, 2)) == num_kept

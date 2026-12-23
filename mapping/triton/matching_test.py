import numpy as np

from mapping.triton.matching import PairSelection, _retrieval_pairs, _sequential_pairs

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

    def pairs(num_retrieval, max_retrieval_distance):
        selection = PairSelection(
            num_retrieval=num_retrieval, max_retrieval_distance=max_retrieval_distance
        )
        return _retrieval_pairs(sequences, global_features, selection, positions)

    assert (10, 11) in pairs(1, np.inf)
    # The next most similar image within reach takes its place.
    assert (10, 12) in pairs(1, 100.0)
    assert pairs(3, 100.0) == {(10, 12), (10, 13), (11, 13), (12, 13)}


def test_sequential_pairs_stop_at_video_boundaries():
    assert _sequential_pairs(SEQUENCES, 3) == {(10, 11), (12, 13)}

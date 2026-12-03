import numpy as np

from mapping.triton.matching import PairSelection, _retrieval_pairs, _sequential_pairs


def test_retrieval_exclusion_stops_at_video_boundaries():
    # One face, four frames: frames 0-1 from one video, 2-3 from the next.
    sequences = {1: [10, 11, 12, 13]}
    video_of = {10: 0, 11: 0, 12: 1, 13: 1}
    global_features = {image_id: np.ones(4, dtype=np.float32) for image_id in sequences[1]}
    selection = PairSelection(num_retrieval=3, num_retrieval_excluded=5)

    pairs = _retrieval_pairs(sequences, video_of, global_features, selection)

    assert pairs == {(10, 12), (10, 13), (11, 12), (11, 13)}


def test_sequential_pairs_stop_at_video_boundaries():
    sequences = {1: [10, 11, 12, 13]}
    video_of = {10: 0, 11: 0, 12: 1, 13: 1}

    assert _sequential_pairs(sequences, video_of, 3) == {(10, 11), (12, 13)}

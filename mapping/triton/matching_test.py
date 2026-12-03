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

    pairs = _retrieval_pairs(SEQUENCES, global_features, selection)

    assert pairs == {(10, 12), (10, 13), (11, 12), (11, 13)}


def test_sequential_pairs_stop_at_video_boundaries():
    assert _sequential_pairs(SEQUENCES, 3) == {(10, 11), (12, 13)}

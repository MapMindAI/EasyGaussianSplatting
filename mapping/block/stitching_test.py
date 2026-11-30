import logging

from mapping.block.stitching import OverlapStitching


def test_stitch_passes_the_merge_through_with_a_warning(caplog):
    merged = {"means": [1.0]}
    with caplog.at_level(logging.WARNING):
        assert OverlapStitching().stitch([], merged) is merged
    assert "not implemented" in caplog.text

import json

import numpy as np

from mapping.block import merge
from mapping.backend.world_frame import restore_colmap_coordinates

# Two blocks split at x = 10: block 0 owns x < 10, block 1 the rest.
POINTS = np.array([[x, y, 0.0] for x in range(20) for y in range(10)], dtype=float)
OWNERS = (POINTS[:, 0] >= 10).astype(int)


def test_nearest_owners_ignore_height():
    positions = np.array([[2.0, 5.0, 100.0], [17.0, 1.0, -50.0]])
    assert merge.nearest_owners(positions, POINTS, OWNERS).tolist() == [0, 1]


def test_to_colmap_inverts_the_parser_similarity():
    transform = np.diag([2.0, 2.0, 2.0, 1.0])
    transform[:3, 3] = [1.0, 0.0, -1.0]
    colmap = np.array([[1.0, 2.0, 3.0]])
    normalized = colmap @ transform[:3, :3].T + transform[:3, 3]
    assert np.allclose(merge.to_colmap(transform, normalized), colmap)


def test_load_manifest_reads_the_points_beside_it(tmp_path):
    np.savez(tmp_path / "tree_points.npz", points=POINTS, owners=OWNERS)
    manifest = {"points": "tree_points.npz", "blocks": [{"name": "block_00"}, {"name": "block_01"}]}
    (tmp_path / "tree.json").write_text(json.dumps(manifest))
    loaded, points, owners = merge.load_manifest(str(tmp_path / "tree.json"))
    assert loaded == manifest
    assert np.array_equal(points, POINTS) and np.array_equal(owners, OWNERS)


def similarity(scale, angle, translation):
    transform = np.eye(4)
    cosine, sine = np.cos(angle), np.sin(angle)
    transform[:3, :3] = scale * np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    transform[:3, 3] = translation
    return transform


def test_block_to_scene_carries_gaussians_between_normalized_frames():
    block, scene = similarity(2.0, 0.3, [1, 0, 0]), similarity(0.5, -1.0, [0, 2, 3])
    colmap = np.array([[1.0, 2.0, 3.0], [-4.0, 0.5, 2.0]])
    in_block = colmap @ block[:3, :3].T + block[:3, 3]
    means, scales, quats = restore_colmap_coordinates(
        merge.block_to_scene(block, scene), in_block, np.zeros((2, 3)), np.tile([1.0, 0, 0, 0], (2, 1)))
    assert np.allclose(means, colmap @ scene[:3, :3].T + scene[:3, 3])
    # From scale 2 to 0.5: a quarter the size.
    assert np.allclose(scales, np.log(0.25))
    # Rotated by -1.3 about z.
    assert np.allclose(np.abs(quats), np.tile([np.cos(0.65), 0, 0, np.sin(0.65)], (2, 1)))


def test_latest_checkpoint_orders_steps_numerically(tmp_path):
    (tmp_path / "ckpts").mkdir()
    for name in ["ckpt_999_rank0.pt", "ckpt_29999_rank0.pt", "ckpt_29999_rank1.pt"]:
        (tmp_path / "ckpts" / name).touch()
    assert merge.latest_checkpoint(str(tmp_path)).endswith("ckpt_29999_rank0.pt")

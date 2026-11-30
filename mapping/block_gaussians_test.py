import json

import numpy as np

from mapping import block_gaussians

# Two blocks split at x = 10: block 0 owns x < 10, block 1 the rest.
POINTS = np.array([[x, y, 0.0] for x in range(20) for y in range(10)], dtype=float)
OWNERS = (POINTS[:, 0] >= 10).astype(int)


def test_nearest_owners_ignore_height():
    positions = np.array([[2.0, 5.0, 100.0], [17.0, 1.0, -50.0]])
    assert block_gaussians.nearest_owners(positions, POINTS, OWNERS).tolist() == [0, 1]


def test_to_colmap_inverts_the_parser_similarity():
    transform = np.diag([2.0, 2.0, 2.0, 1.0])
    transform[:3, 3] = [1.0, 0.0, -1.0]
    colmap = np.array([[1.0, 2.0, 3.0]])
    normalized = colmap @ transform[:3, :3].T + transform[:3, 3]
    assert np.allclose(block_gaussians.to_colmap(transform, normalized), colmap)


def test_load_block_reads_the_points_beside_the_manifest(tmp_path):
    np.savez(tmp_path / "tree_points.npz", points=POINTS, owners=OWNERS)
    manifest = {"points": "tree_points.npz",
                "blocks": [{"name": "block_00", "training_images": ["a"]},
                           {"name": "block_01", "training_images": ["b"]}]}
    (tmp_path / "tree.json").write_text(json.dumps(manifest))
    block, index, points, owners = block_gaussians.load_block(str(tmp_path / "tree.json"), "block_01")
    assert (block["training_images"], index) == (["b"], 1)
    assert np.array_equal(points, POINTS) and np.array_equal(owners, OWNERS)


def test_latest_checkpoint_orders_steps_numerically(tmp_path):
    (tmp_path / "ckpts").mkdir()
    for name in ["ckpt_999_rank0.pt", "ckpt_29999_rank0.pt", "ckpt_29999_rank1.pt"]:
        (tmp_path / "ckpts" / name).touch()
    assert block_gaussians.latest_checkpoint(str(tmp_path)).endswith("ckpt_29999_rank0.pt")


def test_observed_points_are_the_union_of_the_images_points():
    point_indices = {"a": np.array([3, 1]), "b": np.array([1, 7]), "c": np.array([9])}
    assert block_gaussians.observed_points(point_indices, {"a", "b", "unseen"}).tolist() == [1, 3, 7]
    assert len(block_gaussians.observed_points(point_indices, set())) == 0


def test_thinned_keeps_order_within_budget():
    kept = block_gaussians.thinned(np.arange(10, 20), 4)
    assert len(kept) == 4 and set(kept) <= set(range(10, 20)) and np.all(np.diff(kept) > 0)
    assert block_gaussians.thinned(np.arange(3), 5).tolist() == [0, 1, 2]

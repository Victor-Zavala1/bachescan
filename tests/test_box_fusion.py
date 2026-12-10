from inference.box_fusion import merge_tiled, tile_windows, weighted_box_fusion


def test_tiles_cover_the_image_and_skip_small_images():
    assert tile_windows(600, 400, 640) == []
    wins = tile_windows(1280, 720, 640)
    assert wins[0][:2] == (0, 0)
    assert max(w[2] for w in wins) == 1280 and max(w[3] for w in wins) == 720
    assert all(w[2] - w[0] == 640 and w[3] - w[1] == 640 for w in wins)


def test_merge_tiled_joins_a_pothole_cut_by_a_tile_border():
    dets = [(0.9, (100, 100, 200, 200)), (0.6, (100, 100, 150, 200)), (0.8, (400, 400, 450, 450))]
    out = merge_tiled(dets)
    assert len(out) == 2
    assert out[0] == (0.9, (100.0, 100.0, 200.0, 200.0))


def test_wbf_rewards_agreement_and_averages_boxes():
    a = [(0.8, (0, 0, 100, 100)), (0.9, (300, 300, 340, 340))]
    b = [(0.6, (10, 10, 110, 110))]
    out = weighted_box_fusion([a, b])
    both = [d for d in out if d[1][0] < 50][0]
    alone = [d for d in out if d[1][0] > 200][0]
    assert abs(both[0] - 0.7) < 1e-9 and abs(alone[0] - 0.45) < 1e-9
    assert 0 < both[1][0] < 10 and 100 < both[1][2] < 110

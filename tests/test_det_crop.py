import numpy as np

from inference.det_crop import DetectorCropSegmenter as D, MIN_CROP


def test_crop_window_adds_margin_and_clips_to_image():
    assert D.crop_window((100, 100, 200, 150), 1000, 1000) == (75, 87, 225, 163)
    x1, y1, x2, y2 = D.crop_window((0, 0, 10, 10), 50, 40)          # tiny box near the corner
    assert (x1, y1) == (0, 0) and x2 <= 50 and y2 <= 40 and x2 >= MIN_CROP // 2


def test_best_mask_picks_the_instance_that_matches_the_box():
    rect = np.zeros((100, 100), bool); rect[20:80, 20:80] = True
    inside = np.zeros((100, 100), np.uint8); inside[25:75, 25:75] = 1
    outside = np.zeros((100, 100), np.uint8); outside[0:15, 0:15] = 1
    huge = np.ones((100, 100), np.uint8)
    m = D.best_mask([(0.9, outside, None), (0.3, inside, None), (0.8, huge, None)], rect)
    assert m is not None and m.sum() == inside.sum()


def test_best_mask_returns_none_when_nothing_overlaps():
    rect = np.zeros((100, 100), bool); rect[20:80, 20:80] = True
    far = np.zeros((100, 100), np.uint8); far[90:100, 90:100] = 1
    assert D.best_mask([(0.9, far, None), (0.5, None, None)], rect) is None

"""HiRoom and NRGBD loaders: the depth resize and the axis flip."""

import numpy as np

from src.loaders.hiroom.prepare import nearest_resize
from src.loaders.nrgbd.prepare import GL_TO_CV


def test_nearest_resize_takes_the_source_pixel_under_each_centre() -> None:
    values = np.arange(16.0).reshape(4, 4)
    np.testing.assert_array_equal(nearest_resize(values, (2, 2)), [[5, 7], [13, 15]])
    np.testing.assert_array_equal(nearest_resize(values, (4, 4)), values)


def test_the_axis_flip_turns_an_opengl_camera_into_an_opencv_one() -> None:
    gl = np.eye(4)
    gl[:3, 3] = [1.0, 2.0, 3.0]
    cv = gl @ GL_TO_CV
    np.testing.assert_allclose(cv[:3, 2], [0, 0, -1])  # looks along OpenGL's -z
    np.testing.assert_allclose(cv[:3, 1], [0, -1, 0])  # y down
    np.testing.assert_allclose(cv[:3, 3], gl[:3, 3])  # same centre

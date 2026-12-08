"""Photo admission checks the height and position of opaque facades."""

import numpy as np

from contravia.stream.photography import sight


def test_a_near_wall_blocks_the_subject_and_low_walls_leave_it_visible():
    eye = (0, 1.5, 0)
    corners = np.array([(x, y, z) for x in (20, 28) for z in (-4, 4) for y in (0, 12)])
    facade = ((2, -10), (2, 10))
    assert not sight(eye, corners, [(facade, (0, 6), 1)])
    assert sight(eye, corners, [(facade, (0, 1), 1)])
    assert sight(eye, corners, [(((20, -4), (20, 4)), (0, 12), 1)])

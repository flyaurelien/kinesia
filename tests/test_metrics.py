import numpy as np

from kinesia.scene.metrics import _angle, _dorsiflexion

KNEE, ANKLE, HEEL = np.array([[0, 0, 0.5]]), np.array([[0, 0, 0.1]]), np.array([[-0.05, 0, 0.05]])


def test_ankle_is_zero_standing_and_positive_toes_up():
    assert abs(_dorsiflexion(KNEE, ANKLE, HEEL, np.array([[0.15, 0, 0.05]]))[0]) < 1e-6
    assert _dorsiflexion(KNEE, ANKLE, HEEL, np.array([[0.15, 0, 0.12]]))[0] > 10
    assert _dorsiflexion(KNEE, ANKLE, HEEL, np.array([[0.15, 0, -0.02]]))[0] < -10


def test_shoulder_elevation():
    down = np.array([[0, 0, -1.0]])
    assert abs(_angle(np.array([[0, 0, -0.3]]), down)[0]) < 1e-6
    assert abs(_angle(np.array([[0.3, 0, 0]]), down)[0] - 90) < 1e-6

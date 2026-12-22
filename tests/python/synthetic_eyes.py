"""Two made-up eyes with an exact, known link between the pupil and the screen."""
from eyetrack_sdk.live_gaze import EyeObservation

RIGHT, LEFT = (0.4, 0.2), (0.3, 0.3)  # Where the pupil is for screen position 0, and how far it moves to reach 1.


def eyes_looking_at(point, seen, sequence, source_kind, *, left_point=None, slip=0):
    """One image from each eye. left_point makes the eyes disagree, slip shifts both pupils sideways."""
    return tuple(
        EyeObservation(sequence, seen, source_kind, (base + scale * x + slip, base + scale * y), 0.8)
        for (base, scale), (x, y) in ((RIGHT, point), (LEFT, left_point or point)))

"""A change already delivered is not delivered again, and a superseded RBF prewarm does not solve."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
from nornir_imageregistration.transforms.meshwithrbffallback import MeshWithRBFFallback

import pyre.controllers.transformcontroller as transformcontroller
from pyre.controllers.transformcontroller import TransformController
from pyre.observable import ObservableSet


def _mesh() -> MeshWithRBFFallback:
    points = np.array([[float(y), float(x), float(y) + 1.0, float(x) + 2.0]
                       for y in (0, 50, 100) for x in (0, 50, 100)])
    return MeshWithRBFFallback(points)


class _CapturePool:
    """Stands in for the prewarm pool: keeps the queued tasks so the test runs them in order."""

    def __init__(self) -> None:
        self.tasks: list = []

    def add_task(self, _name: str, fn, *args) -> None:
        self.tasks.append((fn, args))


class TestRedundantRefresh(unittest.TestCase):

    def test_a_change_delivered_by_notify_views_now_is_not_delivered_again(self) -> None:
        controller = TransformController(_mesh(), selected_points=ObservableSet(initial_set=None))
        changed: list[object] = []
        controller.AddOnChangeEventListener(lambda c: changed.append(c))
        controller._change_event_pending = True  # FireOnChangeEvent armed its timer
        controller.notify_views_now()
        controller._fire_pending_change_event()  # the timer fires afterwards
        self.assertEqual(1, len(changed))

    def test_a_pending_change_is_delivered_once(self) -> None:
        controller = TransformController(_mesh(), selected_points=ObservableSet(initial_set=None))
        changed: list[object] = []
        controller.AddOnChangeEventListener(lambda c: changed.append(c))
        controller._change_event_pending = True
        controller._fire_pending_change_event()
        controller._fire_pending_change_event()
        self.assertEqual(1, len(changed))

    def test_only_the_newest_queued_prewarm_solves(self) -> None:
        pool = _CapturePool()
        with mock.patch.object(transformcontroller, 'GetTransformPrewarmPool', return_value=pool), \
                mock.patch.object(transformcontroller, 'qt_post_to_main', side_effect=lambda fn, *a: fn(*a)):
            controller = TransformController(_mesh(), selected_points=ObservableSet(initial_set=None))
            builds: list[int] = []
            model = controller.TransformModel
            model.build_refreshed_continuous = lambda: builds.append(1)  # type: ignore[method-assign]
            pool.tasks.clear()
            for _ in range(3):
                controller._queue_rbf_prewarm()
            for fn, args in pool.tasks:
                fn(*args)
        self.assertEqual(1, len(builds))


if __name__ == '__main__':
    unittest.main()

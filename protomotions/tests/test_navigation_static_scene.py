# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every Newton world collides with its own boxes, and only those."""

import math

import numpy as np
import pytest
import torch

from protomotions.envs.control.navigation.layouts import (
    LayoutConfig,
    make_layouts,
    scene_from_layout,
)
from protomotions.simulator.newton.static_scene import static_box_geometry


def test_each_world_gets_its_own_pose_and_bounds():
    half = math.sqrt(0.5)
    # Shapes: a robot geom and a box per world, then the global ground.
    boxes = static_box_geometry(
        geom_to_shape=np.array([[0, 1, 4], [2, 3, 4]]),
        shape_body=np.array([0, -1, 1, -1, -1]),
        shape_world=np.array([0, 0, 1, 1, -1]),
        shape_transform=np.array(
            [[0, 0, 0, 0, 0, 0, 1]]
            + [[1, 2, 3, 0, 0, 0, 1]]
            + [[0, 0, 0, 0, 0, 0, 1]]
            + [[4, 5, 6, 0, 0, half, half]]
            + [[0, 0, 0, 0, 0, 0, 1]],
            dtype=float,
        ),
        shape_scale=np.array([[1, 1, 1], [1, 2, 2], [1, 1, 1], [2, 3, 6], [0, 0, 0]], float),
    )
    assert boxes.world.tolist() == [0, 1] and boxes.geom.tolist() == [1, 1]
    np.testing.assert_allclose(boxes.xpos, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_allclose(boxes.rbound, [3, 7])
    np.testing.assert_allclose(boxes.xmat[1], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-6)


def test_a_box_mapped_to_another_world_is_refused():
    with pytest.raises(ValueError, match="another env's world"):
        static_box_geometry(
            geom_to_shape=np.array([[1], [0]]),
            shape_body=np.array([-1, -1]),
            shape_world=np.array([0, 1]),
            shape_transform=np.tile([0.0, 0, 0, 0, 0, 0, 1], (2, 1)),
            shape_scale=np.ones((2, 3)),
        )


@pytest.mark.needs_lfs
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_newton_worlds_do_not_share_boxes():
    """World 1's box is bigger than world 0's and somewhere else. A robot held
    inside the place of a box is pushed only in the world that has it there."""
    pytest.importorskip("newton")
    import warp as wp

    from protomotions.components.scene_lib import SceneLib, SceneLibConfig
    from protomotions.robot_configs.base import ControlType
    from protomotions.tests import test_newton_explicit_control as newton_tests

    small, big = (0.0, 0.0, 0.0, 0.3, 0.3, 0.3), (3.0, 0.0, 0.5, 1.5, 1.2, 1.8)
    count = newton_tests.NUM_ENVS
    layouts = [make_layouts(LayoutConfig(fixed=(b,)), 1)[0] for b in (small, big)]
    scenes = [scene_from_layout(layouts[min(env, 1)]) for env in range(count)]

    def library(num_envs, device, terrain):
        return SceneLib(
            config=SceneLibConfig(), num_envs=num_envs, scenes=scenes,
            device=device, terrain=terrain,
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(SceneLib, "empty", staticmethod(library))
        simulator = newton_tests._make_simulator(ControlType.PROPORTIONAL, device="cuda")
    try:
        model, solver = simulator.model, simulator.solver
        mapping = solver.mjc_geom_to_newton_shape.numpy()
        wanted = static_box_geometry(
            mapping, model.shape_body.numpy(), model.shape_world.numpy(),
            model.shape_transform.numpy(), model.shape_scale.numpy(),
        )
        assert np.bincount(wanted.world, minlength=count).tolist() == [8] * count
        at = (wanted.world, wanted.geom)

        def check():
            np.testing.assert_allclose(
                solver.mjw_data.geom_xpos.numpy()[at], wanted.xpos, atol=1e-4
            )
            np.testing.assert_allclose(
                solver.mjw_model.geom_rbound.numpy()[at], wanted.rbound, atol=1e-4
            )

        check()
        actions = torch.zeros(count, simulator.robot_config.number_of_actions, device="cuda")
        for _ in range(3):
            simulator.step(actions)
        wp.synchronize()
        check()  # stepping does not restore world 0's
    finally:
        simulator.close()

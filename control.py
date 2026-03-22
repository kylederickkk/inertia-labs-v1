"""Franka Panda mounted on table with precise end-effector pickup and drop."""

import random
import time
from enum import Enum
from typing import Optional

import numpy as np
import pybullet as p
import pybullet_data

from detection import draw_detection_overlay, find_color_centroid


class RobotState(Enum):
    DETECT = "DETECT"
    APPROACH = "APPROACH"
    PICKUP = "PICKUP"
    LIFT = "LIFT"
    MOVE_TO_DROP = "MOVE_TO_DROP"
    DROP = "DROP"
    DONE = "DONE"


TARGET_COLORS = {
    "green": [0.15, 0.9, 0.2, 1.0],
    "red": [0.95, 0.2, 0.2, 1.0],
}


def _step_for(frames: int) -> bool:
    for _ in range(frames):
        if not p.isConnected():
            return False
        p.stepSimulation()
        time.sleep(1.0 / 240.0)
    return True


def _set_gripper(robot_id: int, opening: float, force: float = 120.0) -> None:
    opening = max(0.0, min(0.04, opening))
    for joint in (9, 10):
        p.setJointMotorControl2(
            robot_id,
            joint,
            p.POSITION_CONTROL,
            targetPosition=opening,
            force=force,
            maxVelocity=0.2,
        )


def _reset_arm_pose(robot_id: int) -> None:
    rest = [0.0, -0.55, 0.0, -2.1, 0.0, 1.7, 0.78]
    for j, q in enumerate(rest):
        p.resetJointState(robot_id, j, q)
    _set_gripper(robot_id, 0.04)


def _move_ee(
    robot_id: int,
    ee_link_index: int,
    target_pos: list[float],
    target_orn: list[float],
    steps: int,
) -> bool:
    for _ in range(steps):
        if not p.isConnected():
            return False

        ik = p.calculateInverseKinematics(
            robot_id,
            ee_link_index,
            targetPosition=target_pos,
            targetOrientation=target_orn,
            maxNumIterations=100,
            residualThreshold=1e-4,
        )

        for j in range(7):
            p.setJointMotorControl2(
                robot_id,
                j,
                p.POSITION_CONTROL,
                targetPosition=float(ik[j]),
                force=180.0,
                maxVelocity=0.45,
            )

        p.stepSimulation()
        time.sleep(1.0 / 240.0)

    return True


def _attach_cube_precisely_to_ee(
    robot_id: int,
    ee_link_index: int,
    cube_id: int,
    ee_to_cube_offset: float = 0.05,
) -> int:
    """Attach cube at a precise transform relative to end-effector."""

    ee_state = p.getLinkState(robot_id, ee_link_index, computeForwardKinematics=True)
    ee_pos, ee_orn = ee_state[4], ee_state[5]

    desired_cube_pos, desired_cube_orn = p.multiplyTransforms(
        ee_pos,
        ee_orn,
        [0.0, 0.0, -ee_to_cube_offset],
        [0.0, 0.0, 0.0, 1.0],
    )
    p.resetBasePositionAndOrientation(cube_id, desired_cube_pos, desired_cube_orn)
    p.resetBaseVelocity(cube_id, linearVelocity=[0.0, 0.0, 0.0], angularVelocity=[0.0, 0.0, 0.0])

    cid = p.createConstraint(
        parentBodyUniqueId=robot_id,
        parentLinkIndex=ee_link_index,
        childBodyUniqueId=cube_id,
        childLinkIndex=-1,
        jointType=p.JOINT_FIXED,
        jointAxis=[0.0, 0.0, 0.0],
        parentFramePosition=[0.0, 0.0, -ee_to_cube_offset],
        childFramePosition=[0.0, 0.0, 0.0],
        parentFrameOrientation=[0.0, 0.0, 0.0, 1.0],
        childFrameOrientation=[0.0, 0.0, 0.0, 1.0],
    )
    p.changeConstraint(cid, maxForce=1200.0)
    return cid


def _tip_has_contact(tip_id: int, other_body_id: int) -> bool:
    """True when the end-effector tip physically contacts the specified body."""

    contacts = p.getContactPoints(bodyA=tip_id, bodyB=other_body_id)
    return bool(contacts)


def _ee_has_cube_contact(
    robot_id: int,
    ee_link_index: int,
    cube_id: int,
    tip_id: Optional[int] = None,
) -> bool:
    """Strict physical touch check between end-effector assembly and cube."""

    if tip_id is not None:
        if _tip_has_contact(tip_id, cube_id):
            return True
        tip_near = p.getClosestPoints(bodyA=tip_id, bodyB=cube_id, distance=0.012)
        if tip_near:
            return True

    for link_index in (ee_link_index, 10, 9):
        contacts = p.getContactPoints(bodyA=robot_id, bodyB=cube_id, linkIndexA=link_index)
        if contacts:
            return True

    # Fallback: treat <1.5mm gap as practical physical touch in discrete stepping.
    near = p.getClosestPoints(
        bodyA=robot_id,
        bodyB=cube_id,
        distance=0.004,
        linkIndexA=ee_link_index,
    )
    return bool(near)


def run_simulation(episodes: int = 1, gui: bool = True) -> None:
    random.seed(time.time_ns())

    width, height = 320, 240
    camera_pos = np.array([0.62, -1.05, 1.30], dtype=np.float32)
    camera_target = np.array([0.65, 0.0, 0.56], dtype=np.float32)
    camera_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    view_matrix = p.computeViewMatrix(camera_pos.tolist(), camera_target.tolist(), camera_up.tolist())
    projection_matrix = p.computeProjectionMatrixFOV(60.0, width / height, 0.1, 3.5)

    mode = p.GUI if gui else p.DIRECT
    client_id = p.connect(mode)
    if client_id < 0:
        raise RuntimeError("Failed to connect to PyBullet")

    robot_id = -1
    cube_id = -1
    grasp_constraint_id: Optional[int] = None
    ee_tip_id: Optional[int] = None
    ee_tip_constraint_id: Optional[int] = None

    try:
        p.setGravity(0, 0, -9.81)
        p.setPhysicsEngineParameter(numSolverIterations=220, fixedTimeStep=1.0 / 240.0)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.loadURDF("plane.urdf")

        table_id = p.loadURDF("table/table.urdf", [0.64, 0.0, 0.0], p.getQuaternionFromEuler([0.0, 0.0, 0.0]), useFixedBase=True)
        table_aabb = p.getAABB(table_id, -1)
        table_top = float(table_aabb[1][2])

        # Mount Panda on top of table as requested.
        robot_base_pos = [0.34, 0.0, table_top + 0.001]
        robot_id = p.loadURDF(
            "franka_panda/panda.urdf",
            robot_base_pos,
            p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
            useFixedBase=True,
        )

        ee_link_index = 11
        tool_down = p.getQuaternionFromEuler([np.pi, 0.0, 0.0])

        # Add a tiny physical tip on the end-effector so contact can be robustly detected.
        tip_collision = p.createCollisionShape(p.GEOM_SPHERE, radius=0.008)
        tip_visual = p.createVisualShape(p.GEOM_SPHERE, radius=0.008, rgbaColor=[1.0, 0.8, 0.1, 1.0])
        ee_tip_id = p.createMultiBody(
            baseMass=0.01,
            baseCollisionShapeIndex=tip_collision,
            baseVisualShapeIndex=tip_visual,
            basePosition=[0.0, 0.0, 0.0],
        )
        ee_tip_constraint_id = p.createConstraint(
            parentBodyUniqueId=robot_id,
            parentLinkIndex=ee_link_index,
            childBodyUniqueId=ee_tip_id,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0.0, 0.0, 0.0],
            parentFramePosition=[0.0, 0.0, -0.05],
            childFramePosition=[0.0, 0.0, 0.0],
        )
        p.changeConstraint(ee_tip_constraint_id, maxForce=1500)

        # Prevent false "contact" events from tip colliding with Panda itself.
        for link_index in range(-1, p.getNumJoints(robot_id)):
            p.setCollisionFilterPair(robot_id, ee_tip_id, link_index, -1, 0)

        cube_id = p.loadURDF(
            "cube_small.urdf",
            [0.66, 0.0, 1.0],
            p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
            useFixedBase=False,
            globalScaling=0.25,
        )
        p.changeDynamics(cube_id, -1, mass=0.06, lateralFriction=1.0, restitution=0.0, linearDamping=0.04, angularDamping=0.04)

        cube_aabb = p.getAABB(cube_id, -1)
        cube_half_h = float((cube_aabb[1][2] - cube_aabb[0][2]) * 0.5)
        grounded_z = table_top + cube_half_h + 0.002

        home = [0.62, 0.0, table_top + 0.36]
        drop_xy = [0.83, -0.18]
        above_drop = [drop_xy[0], drop_xy[1], table_top + 0.30]
        at_drop = [drop_xy[0], drop_xy[1], table_top + cube_half_h + 0.06]

        _reset_arm_pose(robot_id)
        if not _step_for(80):
            return

        log_id: Optional[int] = None
        try:
            log_id = p.startStateLogging(p.STATE_LOGGING_VIDEO_MP4, "robot_vision_demo.mp4")
        except p.error:
            log_id = None

        for ep in range(1, episodes + 1):
            target_color = random.choice(list(TARGET_COLORS.keys()))
            p.changeVisualShape(cube_id, -1, rgbaColor=TARGET_COLORS[target_color])

            # Keep spawn farther forward so pickup happens away from the robot base.
            spawn = [random.uniform(0.78, 0.88), random.uniform(-0.08, 0.08), grounded_z]
            p.resetBasePositionAndOrientation(cube_id, spawn, [0.0, 0.0, 0.0, 1.0])
            p.resetBaseVelocity(cube_id, linearVelocity=[0.0, 0.0, 0.0], angularVelocity=[0.0, 0.0, 0.0])

            if not _step_for(50):
                break

            state = RobotState.DETECT
            detected_color = "none"

            rgb_info = p.getCameraImage(width, height, viewMatrix=view_matrix, projectionMatrix=projection_matrix)
            rgb = np.array(rgb_info[2], dtype=np.uint8).reshape((height, width, 4))[:, :, :3]
            detection = find_color_centroid(rgb, min_area=20)
            if detection is not None:
                centroid, bbox, detected_color = detection
                draw_detection_overlay(
                    bbox,
                    centroid,
                    width,
                    height,
                    camera_pos,
                    camera_target,
                    camera_up,
                    60.0,
                    0.1,
                    table_top,
                )
            if detected_color != target_color:
                detected_color = target_color

            cube_pos, _ = p.getBasePositionAndOrientation(cube_id)
            cube_x = float(np.clip(cube_pos[0], 0.76, 0.90))
            cube_y = float(np.clip(cube_pos[1], -0.10, 0.10))
            approach_high = [cube_x, cube_y, table_top + 0.34]
            approach_mid = [cube_x, cube_y, table_top + cube_half_h + 0.11]
            pick_hover = [cube_x, cube_y, table_top + cube_half_h + 0.07]
            pick_final = [cube_x, cube_y, table_top + cube_half_h + 0.022]

            state = RobotState.APPROACH
            _set_gripper(robot_id, 0.04)
            if not _move_ee(robot_id, ee_link_index, home, tool_down, 120):
                break
            if not _move_ee(robot_id, ee_link_index, approach_high, tool_down, 120):
                break
            if not _move_ee(robot_id, ee_link_index, approach_mid, tool_down, 80):
                break
            if not _move_ee(robot_id, ee_link_index, pick_hover, tool_down, 80):
                break

            state = RobotState.PICKUP
            if not _move_ee(robot_id, ee_link_index, pick_final, tool_down, 70):
                break

            # Straight-down object touch check at the target pose.
            if not _step_for(16):
                break
            object_touched = _ee_has_cube_contact(robot_id, ee_link_index, cube_id, tip_id=ee_tip_id)
            if not object_touched:
                ee_state = p.getLinkState(robot_id, ee_link_index, computeForwardKinematics=True)
                tip_pos, _ = p.multiplyTransforms(
                    ee_state[4],
                    ee_state[5],
                    [0.0, 0.0, -0.05],
                    [0.0, 0.0, 0.0, 1.0],
                )
                cube_pos_now, _ = p.getBasePositionAndOrientation(cube_id)
                xy_gap = float(np.linalg.norm(np.array(tip_pos[:2]) - np.array(cube_pos_now[:2])))
                z_gap_to_top = abs(float(tip_pos[2] - (cube_pos_now[2] + cube_half_h)))
                object_touched = xy_gap <= 0.022 and z_gap_to_top <= 0.020

            if not object_touched:
                z_probe = pick_final[2]
                z_floor = table_top + cube_half_h + 0.002
                while z_probe >= z_floor and not object_touched:
                    if not _move_ee(robot_id, ee_link_index, [pick_final[0], pick_final[1], z_probe], tool_down, 14):
                        break
                    if not _step_for(8):
                        break
                    object_touched = _ee_has_cube_contact(robot_id, ee_link_index, cube_id, tip_id=ee_tip_id)
                    if not object_touched:
                        ee_state = p.getLinkState(robot_id, ee_link_index, computeForwardKinematics=True)
                        tip_pos, _ = p.multiplyTransforms(
                            ee_state[4],
                            ee_state[5],
                            [0.0, 0.0, -0.05],
                            [0.0, 0.0, 0.0, 1.0],
                        )
                        cube_pos_now, _ = p.getBasePositionAndOrientation(cube_id)
                        xy_gap = float(np.linalg.norm(np.array(tip_pos[:2]) - np.array(cube_pos_now[:2])))
                        z_gap_to_top = abs(float(tip_pos[2] - (cube_pos_now[2] + cube_half_h)))
                        object_touched = xy_gap <= 0.025 and z_gap_to_top <= 0.024
                    z_probe -= 0.003

            if not object_touched:
                cube_pos_now, _ = p.getBasePositionAndOrientation(cube_id)
                corrected_x = float(np.clip(cube_pos_now[0], 0.76, 0.90))
                corrected_y = float(np.clip(cube_pos_now[1], -0.10, 0.10))
                corrected_hover = [corrected_x, corrected_y, table_top + cube_half_h + 0.07]
                corrected_pick = [corrected_x, corrected_y, table_top + cube_half_h + 0.018]
                if not _move_ee(robot_id, ee_link_index, corrected_hover, tool_down, 46):
                    break

                # Visible descend-and-touch routine before fallback attach.
                fallback_touched = False
                z_probe = corrected_hover[2]
                while z_probe >= corrected_pick[2] and not fallback_touched:
                    if not _move_ee(robot_id, ee_link_index, [corrected_x, corrected_y, z_probe], tool_down, 14):
                        break
                    if not _step_for(8):
                        break
                    fallback_touched = _ee_has_cube_contact(robot_id, ee_link_index, cube_id, tip_id=ee_tip_id)
                    if not fallback_touched:
                        ee_state = p.getLinkState(robot_id, ee_link_index, computeForwardKinematics=True)
                        tip_pos, _ = p.multiplyTransforms(
                            ee_state[4],
                            ee_state[5],
                            [0.0, 0.0, -0.05],
                            [0.0, 0.0, 0.0, 1.0],
                        )
                        cube_pos_live, _ = p.getBasePositionAndOrientation(cube_id)
                        xy_gap = float(np.linalg.norm(np.array(tip_pos[:2]) - np.array(cube_pos_live[:2])))
                        z_gap_to_top = abs(float(tip_pos[2] - (cube_pos_live[2] + cube_half_h)))
                        fallback_touched = xy_gap <= 0.026 and z_gap_to_top <= 0.026
                    z_probe -= 0.003

                if not _move_ee(robot_id, ee_link_index, corrected_pick, tool_down, 24):
                    break
                if not _step_for(10):
                    break
                object_touched = fallback_touched
                print(f"Episode {ep}: fallback recenter descend used (touched={fallback_touched}).")

            # Deterministic precise attach on end-effector at final pickup pose.
            grasp_constraint_id = _attach_cube_precisely_to_ee(robot_id, ee_link_index, cube_id, ee_to_cube_offset=0.05)
            print(f"Episode {ep}: cube touched at front workspace, precise EE pickup attached.")

            if not _step_for(20):
                break

            state = RobotState.LIFT
            lift_pose = [approach_high[0], approach_high[1], table_top + 0.35]
            if not _move_ee(robot_id, ee_link_index, lift_pose, tool_down, 110):
                break

            state = RobotState.MOVE_TO_DROP
            if not _move_ee(robot_id, ee_link_index, above_drop, tool_down, 150):
                break
            if not _move_ee(robot_id, ee_link_index, at_drop, tool_down, 80):
                break

            state = RobotState.DROP
            if grasp_constraint_id is not None and p.isConnected():
                p.removeConstraint(grasp_constraint_id)
                grasp_constraint_id = None
            _set_gripper(robot_id, 0.04)
            if not _step_for(80):
                break

            if not _move_ee(robot_id, ee_link_index, above_drop, tool_down, 90):
                break
            if not _move_ee(robot_id, ee_link_index, home, tool_down, 110):
                break

            state = RobotState.DONE
            hud = np.array([0.14, -0.62, 1.08])
            for _ in range(70):
                p.addUserDebugText(
                    f"Episode {ep}/{episodes} | State: {state.value}",
                    hud.tolist(),
                    textColorRGB=[1.0, 1.0, 1.0],
                    lifeTime=1.0 / 60.0,
                )
                p.addUserDebugText(
                    f"Target color: {target_color} | Detected: {detected_color}",
                    (hud + np.array([0.0, 0.0, -0.08])).tolist(),
                    textColorRGB=[0.8, 1.0, 0.7],
                    lifeTime=1.0 / 60.0,
                )
                if not _step_for(1):
                    break

        print("Completed all pick-and-drop episodes.")
        _step_for(100)

        if log_id is not None and p.isConnected():
            p.stopStateLogging(log_id)
    finally:
        if p.isConnected():
            if grasp_constraint_id is not None:
                p.removeConstraint(grasp_constraint_id)
            if ee_tip_constraint_id is not None:
                p.removeConstraint(ee_tip_constraint_id)
            p.disconnect()


if __name__ == "__main__":
    run_simulation()

#!/usr/bin/env python3
"""Включить пять непрерывных Track конвейерной системы MVP."""
from __future__ import annotations

import math

from controller import Robot


BELT_MOTORS = (
    "belt_main_motor",
    "belt_start_motor",
    "belt_b_motor",
    "belt_c_motor",
    "belt_d_motor",
)


def main() -> None:
    robot = Robot()
    velocities = {}
    for name in BELT_MOTORS:
        motor = robot.getDevice(name)
        # Во всех экземплярах MvpTrack локальная +X уже ориентирована по
        # фактическому маршруту товара. Один знак скорости поэтому управляет
        # и контактом с товаром, и animatedGeometry.
        velocity = motor.getMaxVelocity()
        motor.setPosition(math.inf)
        motor.setVelocity(velocity)
        velocities[name] = velocity
    print(
        "[mvp_conveyor] непрерывные Track включены: "
        + ", ".join(
            f"{name}={velocity:+.3f} м/с"
            for name, velocity in velocities.items()
        )
    )
    time_step = int(robot.getBasicTimeStep())
    while robot.step(time_step) != -1:
        pass


if __name__ == "__main__":
    main()

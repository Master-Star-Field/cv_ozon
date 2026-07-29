#!/usr/bin/env python3
"""Включить пять непрерывных Track конвейерной системы MVP."""
from __future__ import annotations

import argparse
import math

from controller import Robot


BELT_MOTORS = (
    "belt_main_motor",
    "belt_start_motor",
    "belt_b_motor",
    "belt_c_motor",
    "belt_d_motor",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="рабочая скорость полотен, м/с",
    )
    parser.add_argument(
        "--reverse-motor",
        action="append",
        default=[],
        help="имя мотора, скорость которого надо инвертировать",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reversed_motors = set(args.reverse_motor)
    robot = Robot()
    velocities = {}
    for name in BELT_MOTORS:
        motor = robot.getDevice(name)
        speed = abs(float(args.speed))
        if speed > motor.getMaxVelocity():
            raise ValueError(
                f"{name}: скорость {speed:.3f} м/с превышает предел "
                f"{motor.getMaxVelocity():.3f} м/с"
            )
        velocity = speed
        if name in reversed_motors:
            velocity = -velocity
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

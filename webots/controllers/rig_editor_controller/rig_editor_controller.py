"""Поддерживать датчики SensorRig активными во время настройки в интерфейсе."""

from controller import Robot


robot = Robot()
period = max(32, int(robot.getBasicTimeStep()))
for name in (
    "cam_left",
    "cam_right",
    "cam_top",
    "cam_front_left_45",
    "cam_front_right_45",
    "laser_profile",
):
    device = robot.getDevice(name)
    if device is not None:
        device.enable(period)

print(
    "[rig-editor] Датчики включены. Остановите simulation, раскройте "
    "SensorRig и настройте *_MOUNT; затем сохраните мир или экспортируйте Robot."
)
while robot.step(period) != -1:
    pass

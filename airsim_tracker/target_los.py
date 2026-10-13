"""Camera-FLU LOS angles and rotational ego-motion compensated angular rates."""

import math
import numpy as np


def los_angles(ray):
    """Return pitch (down positive) and yaw (left positive), in radians."""
    x, y, z = ray
    return np.array([math.atan2(-z, math.hypot(x, y)), math.atan2(y, x)])


def ray_velocity(angles, rates):
    pitch, yaw = angles
    cp, sp, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return rates[0] * np.array([-sp * cy, -sp * sy, -cp]) + rates[1] * np.array([-cp * sy, cp * cy, 0])


def angular_velocity(ray, velocity):
    x, y, z = ray
    dx, dy, dz = velocity
    horizontal = math.hypot(x, y)
    if horizontal < 1e-6:
        raise ValueError("LOS angular rates are undefined at the vertical pole")
    return np.array([
        (-horizontal * dz + z * (x * dx + y * dy) / horizontal) / np.dot(ray, ray),
        (x * dy - y * dx) / horizontal**2])


class TargetLosEstimator:
    def __init__(self, focal_length, image_center, rate_tau=0.12, max_gap=0.3):
        if (not math.isfinite(focal_length) or focal_length <= 0 or
                not all(math.isfinite(v) for v in image_center) or
                not math.isfinite(rate_tau) or rate_tau < 0 or
                not math.isfinite(max_gap) or max_gap <= 0):
            raise ValueError("Invalid LOS camera intrinsics or filtering parameters")
        self.f = focal_length
        self.center = np.asarray(image_center, dtype=float)
        self.rate_tau = rate_tau
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        self.previous = None
        self.rate = np.zeros(2)

    def update(self, center, timestamp, camera_to_world):
        rotation = np.asarray(camera_to_world, dtype=float)
        values = np.asarray(center, dtype=float)
        if (values.shape != (2,) or rotation.shape != (3, 3) or
                not np.isfinite(values).all() or not math.isfinite(timestamp) or
                not np.isfinite(rotation).all() or
                not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or
                not math.isclose(np.linalg.det(rotation), 1.0, abs_tol=1e-5)):
            raise ValueError("Invalid LOS sample or camera rotation")
        u, v = values - self.center
        ray = np.array([1.0, -u / self.f, -v / self.f])
        angles = los_angles(ray)
        if self.previous is not None:
            previous_time, previous_ray, previous_rotation = self.previous
            dt = timestamp - previous_time
            if dt <= 0:
                raise ValueError("LOS timestamps must increase")
            if dt <= self.max_gap:
                # Rotate the old ray into THIS camera frame before differentiating.
                relative = rotation.T @ previous_rotation
                old_ray = relative @ previous_ray
                old_angles = los_angles(old_ray)
                old_velocity = relative @ ray_velocity(los_angles(previous_ray), self.rate)
                self.rate = angular_velocity(old_ray / np.linalg.norm(old_ray), old_velocity)
                delta = np.arctan2(np.sin(angles - old_angles), np.cos(angles - old_angles))
                alpha = 1.0 if self.rate_tau == 0 else -math.expm1(-dt / self.rate_tau)
                self.rate += alpha * (delta / dt - self.rate)
            else:
                self.rate[:] = 0
        self.previous = (timestamp, ray, rotation.copy())
        return angles, self.rate.copy()

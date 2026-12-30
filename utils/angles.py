import numpy as np


def normalize_angle(angle: float) -> float:
    """Преобразование угла angle к интервалу [-pi; pi)."""
    return float((angle - np.pi) % (2 * np.pi) - np.pi)


def angle_error(angle: float, target: float) -> float:
    """Нормализованная ошибка по углу."""
    return normalize_angle(angle - target)


def deg2rad(val: float) -> float:
    return float(np.deg2rad(val))


def rad2deg(val: float) -> float:
    return float(np.rad2deg(val))

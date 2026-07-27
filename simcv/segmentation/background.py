"""Сегментация товара по RGB-кадру и эталону пустой ленты.

Сегментатор не получает STL или эталонную маску. Он использует текущий
калиброванный RGB-кадр, снимок пустой ленты и карту высот профилометра,
которая задаёт консервативную область интереса на изображении.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..sensors.base import HeightmapReading, RGBReading, SilhouetteReading


def _sigmoid(values: np.ndarray) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float32)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


@dataclass
class BackgroundSegmenter:
    color_threshold: float = 16.0
    soft_width: float = 5.0
    roi_margin_px: int = 10
    min_component_px: int = 24
    require_laser_component_support: bool = True
    component_support_margin_px: int = 3
    min_laser_support_px: int = 1

    def _laser_geometry(
        self, reading: RGBReading, heightmap: HeightmapReading,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Спроецировать измерения лазера в область, метки и априорные столбцы."""
        valid = np.isfinite(heightmap.height)
        yi, xi = np.where(valid)
        roi = np.zeros(reading.rgb.shape[:2], np.uint8)
        seed = np.zeros_like(roi)
        column_prior = np.zeros_like(roi)
        if not len(xi):
            return roi.astype(bool), seed.astype(bool), column_prior.astype(bool)
        # Ограничиваем стоимость проекции крупных объектов, сохраняя контур,
        # верх и низ измеренных вертикальных столбцов.
        stride = max(1, len(xi) // 8000)
        xi = xi[::stride]
        yi = yi[::stride]
        x = heightmap.x_coords[xi]
        y = heightmap.y_coords[yi]
        top = heightmap.height[yi, xi]
        top_points = np.column_stack((x, y, top))
        points = np.vstack((
            top_points,
            np.column_stack((x, y, np.zeros_like(top))),
        ))
        camera = points @ reading.Rt[:, :3].T + reading.Rt[:, 3]
        z = camera[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = reading.K[0, 0] * camera[:, 0] / z + reading.K[0, 2]
            v = reading.K[1, 1] * camera[:, 1] / z + reading.K[1, 2]
        projected = np.column_stack((u, v))
        projected = projected[
            np.isfinite(projected).all(axis=1) & (z > 0)
        ]
        if len(projected) < 3:
            return roi.astype(bool), seed.astype(bool), column_prior.astype(bool)
        hull = cv2.convexHull(np.rint(projected).astype(np.int32))
        cv2.fillConvexPoly(roi, hull, 1)
        margin = max(0, int(self.roi_margin_px))
        if margin:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)
            )
            roi = cv2.dilate(roi, kernel)

        top_camera = top_points @ reading.Rt[:, :3].T + reading.Rt[:, 3]
        top_z = top_camera[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            top_u = (reading.K[0, 0] * top_camera[:, 0] / top_z
                     + reading.K[0, 2])
            top_v = (reading.K[1, 1] * top_camera[:, 1] / top_z
                     + reading.K[1, 2])
        ui = np.zeros_like(top_u, dtype=np.int64)
        vi = np.zeros_like(top_v, dtype=np.int64)
        finite_top = np.isfinite(top_u) & np.isfinite(top_v)
        ui[finite_top] = np.rint(top_u[finite_top]).astype(np.int64)
        vi[finite_top] = np.rint(top_v[finite_top]).astype(np.int64)
        inside = (
            finite_top & (top_z > 0)
            & (ui >= 0) & (vi >= 0)
            & (ui < seed.shape[1]) & (vi < seed.shape[0])
        )
        seed[vi[inside], ui[inside]] = 1
        seed = cv2.dilate(
            seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )

        bottom_points = np.column_stack((x, y, np.zeros_like(top)))
        bottom_camera = bottom_points @ reading.Rt[:, :3].T + reading.Rt[:, 3]
        bottom_z = bottom_camera[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            bottom_u = (reading.K[0, 0] * bottom_camera[:, 0] / bottom_z
                        + reading.K[0, 2])
            bottom_v = (reading.K[1, 1] * bottom_camera[:, 1] / bottom_z
                        + reading.K[1, 2])
        bu = np.zeros_like(bottom_u, dtype=np.int64)
        bv = np.zeros_like(bottom_v, dtype=np.int64)
        finite_bottom = np.isfinite(bottom_u) & np.isfinite(bottom_v)
        bu[finite_bottom] = np.rint(bottom_u[finite_bottom]).astype(np.int64)
        bv[finite_bottom] = np.rint(bottom_v[finite_bottom]).astype(np.int64)
        valid_columns = inside & finite_bottom \
            & (bottom_z > 0)
        for x0, y0, x1, y1 in zip(
            bu[valid_columns], bv[valid_columns],
            ui[valid_columns], vi[valid_columns],
        ):
            cv2.line(
                column_prior, (int(x0), int(y0)), (int(x1), int(y1)), 1, 1
            )
        column_prior = cv2.morphologyEx(
            column_prior, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        return (
            roi.astype(bool), seed.astype(bool), column_prior.astype(bool)
        )

    @staticmethod
    def _compensate_exposure(
        current: np.ndarray, background: np.ndarray, roi: np.ndarray,
    ) -> np.ndarray:
        """Компенсировать общий дрейф экспозиции по известному фону."""
        stable = ~roi
        if stable.sum() < 100:
            stable = np.ones_like(roi, bool)
        cur = current.astype(np.float32)
        bg = background.astype(np.float32)
        offset = np.median(cur[stable] - bg[stable], axis=0)
        return np.clip(cur - offset, 0, 255).astype(np.uint8)

    def segment(
        self,
        reading: RGBReading,
        background: RGBReading,
        heightmap: HeightmapReading,
    ) -> SilhouetteReading:
        if reading.rgb.shape != background.rgb.shape:
            raise ValueError("RGB frame и empty-belt reference имеют разные размеры")
        roi, laser_seed, laser_prior = self._laser_geometry(reading, heightmap)
        current = self._compensate_exposure(reading.rgb, background.rgb, roi)
        bg = background.rgb

        lab_cur = cv2.cvtColor(current, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_bg = cv2.cvtColor(bg, cv2.COLOR_RGB2LAB).astype(np.float32)
        delta = lab_cur - lab_bg
        color_score = np.sqrt(
            0.35 * delta[..., 0] ** 2
            + delta[..., 1] ** 2 + delta[..., 2] ** 2
        )
        gray_cur = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gray_bg = cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx_cur = cv2.Sobel(gray_cur, cv2.CV_32F, 1, 0, ksize=3)
        gy_cur = cv2.Sobel(gray_cur, cv2.CV_32F, 0, 1, ksize=3)
        gx_bg = cv2.Sobel(gray_bg, cv2.CV_32F, 1, 0, ksize=3)
        gy_bg = cv2.Sobel(gray_bg, cv2.CV_32F, 0, 1, ksize=3)
        edge_score = 0.10 * np.hypot(gx_cur - gx_bg, gy_cur - gy_bg)
        score = color_score + np.minimum(edge_score, 18.0)

        # Тень в основном меняет яркость, а не цветность. Её подавление не даёт
        # тени на ленте попасть в визуальную оболочку товара.
        hsv_cur = cv2.cvtColor(current, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv_bg = cv2.cvtColor(bg, cv2.COLOR_RGB2HSV).astype(np.float32)
        value_ratio = (hsv_cur[..., 2] + 1.0) / (hsv_bg[..., 2] + 1.0)
        hue_delta = np.abs(hsv_cur[..., 0] - hsv_bg[..., 0])
        hue_delta = np.minimum(hue_delta, 180.0 - hue_delta)
        chroma_delta = hue_delta + 0.25 * np.abs(
            hsv_cur[..., 1] - hsv_bg[..., 1]
        )
        shadow = (
            (value_ratio > 0.45) & (value_ratio < 0.96)
            & (chroma_delta < 10.0)
        )
        # Измеренный лазером столбец подтверждает наличие товара. Тёмный
        # нейтральный пиксель в нём нельзя отбрасывать как обычную тень.
        shadow &= ~laser_prior
        score[shadow] *= 0.30
        score[~roi] = 0.0

        threshold = float(self.color_threshold)
        high_confidence = (score >= threshold) & roi
        # GrabCut инициализируется только измерениями: пикселями пустой ленты,
        # изменениями RGB и проекциями лазера. Маска из STL ему недоступна.
        gc_mask = np.full(score.shape, cv2.GC_PR_BGD, np.uint8)
        gc_mask[~roi] = cv2.GC_BGD
        gc_mask[(score >= 0.60 * threshold) & roi] = cv2.GC_PR_FGD
        gc_mask[high_confidence | laser_seed] = cv2.GC_FGD
        if np.any(gc_mask == cv2.GC_FGD):
            bg_model = np.zeros((1, 65), np.float64)
            fg_model = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(
                    cv2.cvtColor(current, cv2.COLOR_RGB2BGR), None, gc_mask,
                    bg_model, fg_model, 2, cv2.GC_INIT_WITH_MASK,
                )
                mask = np.isin(
                    gc_mask, (cv2.GC_FGD, cv2.GC_PR_FGD)
                ).astype(np.uint8)
            except cv2.error:
                mask = (high_confidence | laser_seed).astype(np.uint8)
        else:
            mask = (high_confidence | laser_seed).astype(np.uint8)
        kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel5)
        mask |= laser_seed.astype(np.uint8)
        # Если товар визуально сливается с лентой, RGB не восстановит его
        # внутренность. Вместо пустой разрушающей маски используем
        # консервативную экструзию измеренных лазером столбцов.
        prior_area = int(np.count_nonzero(laser_prior))
        if prior_area and np.count_nonzero(mask) < 0.65 * prior_area:
            mask |= laser_prior.astype(np.uint8)

        # ROI является выпуклой оболочкой и сам по себе может захватить
        # следующий товар. Поэтому компонента относится к текущему товару,
        # только если пересекает проекцию его лазерного footprint.
        component_support = (
            laser_prior.astype(np.uint8) | laser_seed.astype(np.uint8)
        )
        support_margin = max(0, int(self.component_support_margin_px))
        if support_margin:
            support_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2 * support_margin + 1, 2 * support_margin + 1),
            )
            component_support = cv2.dilate(
                component_support, support_kernel
            )
        component_support = component_support.astype(bool)
        min_support = max(1, int(self.min_laser_support_px))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        clean = np.zeros_like(mask)
        for label in range(1, count):
            component = labels == label
            area_ok = stats[label, cv2.CC_STAT_AREA] >= int(
                self.min_component_px
            )
            support_px = np.count_nonzero(component & component_support)
            support_ok = (
                not self.require_laser_component_support
                or support_px >= min_support
            )
            if area_ok and support_ok:
                clean[component] = 1
        mask = clean

        inside = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        outside = cv2.distanceTransform(
            1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        signed = (inside - outside) / max(float(self.soft_width), 1e-3)
        probability = _sigmoid(signed)
        probability[~roi] = np.minimum(probability[~roi], 1e-4)
        P = reading.K @ reading.Rt
        return SilhouetteReading(
            mask=mask.astype(bool), P=P, K=reading.K.copy(),
            Rt=reading.Rt.copy(), cam_position=reading.cam_position.copy(),
            size=reading.size, name=reading.name,
            foreground_probability=probability,
            boundary_sigma_px=max(float(self.soft_width), 1e-3),
            source_rgb=reading.rgb, background_rgb=background.rgb,
        )

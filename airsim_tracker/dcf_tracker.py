# -*- coding: utf-8 -*-
"""Grayscale DCF (discriminative correlation filter) and its fusion with NanoTrack.

目的：提供一个稳定、不抖动的边界框中心点。NanoTrack 负责鲁棒的全局跟踪与尺度，
DCF 只负责在局部搜索窗内锁定亚像素级中心。融合输出 = (DCF 中心, NanoTrack 尺寸)。

纯 numpy + cv2 实现，不依赖 torch / CUDA。
"""
import math

import cv2
import numpy as np

from nanotrack import NanoTracker_trt


def _hann2d(sz):
    """size x size 的二维汉宁窗"""
    w = np.hanning(sz)
    return np.outer(w, w).astype(np.float64)


class GrayscaleDCF:
    """手写的灰度 MOSSE 风格相关滤波器，用于定位稳定、亚像素的目标中心。

    在固定的 model_sz 分辨率上工作（patch 先 resize 再滤波），学到的滤波器形状跨帧
    恒定、与目标尺度解耦（尺度交给 NanoTrack）。稳定性策略：
      - 固定模板（fixed_template=True，默认）：仅在 init/重锚定时学习，跟踪时不更新，
        模型不受背景干扰、无更新微跳；缓慢外观变化由 NanoTrack 重锚定补充。
      - 正则化 lambda_reg：H = A/(B+λ)，防止过拟合噪声，连续帧间峰值更聚拢稳定。
      - 汉宁窗 + 亚像素抛物线拟合，抑制边界效应与量化抖动。
    当 fixed_template=False 时，用极低学习率 lr 在线缓慢更新。
    """

    def __init__(self, model_sz=96, pad=1.0, sigma_factor=0.1,
                 learning_rate=0.01, psr_thresh=5.0, lambda_reg=1e-4,
                 fixed_template=True, eps=1e-5):
        self.model_sz = int(model_sz)
        self.pad = float(pad)
        self.sigma_factor = float(sigma_factor)
        self.lr = float(learning_rate)
        self.psr_thresh = float(psr_thresh)
        # 滤波器正则化 λ：防止过拟合到噪声，使连续帧间峰值更稳定
        self.lambda_reg = float(lambda_reg)
        # 固定模板：仅在 init（及重锚定）时学习，跟踪时不更新——
        # 模型不受背景干扰，无因更新带来的微跳，中心稳定度极高。
        # 缓慢外观变化由 NanoTrack 的重检测/矫正（重锚定）补充。
        self.fixed_template = bool(fixed_template)
        self.eps = float(eps)

        self._trained = False
        self.A = None
        self.B = None
        self.H = None

        # 固定的窗与高斯回归标签（峰值在中心）
        self.window = _hann2d(self.model_sz)
        c = (self.model_sz - 1) / 2.0
        sigma = self.model_sz * self.sigma_factor
        ys, xs = np.meshgrid(np.arange(self.model_sz), np.arange(self.model_sz),
                             indexing='ij')
        self.label = np.exp(-0.5 * ((xs - c) ** 2 + (ys - c) ** 2)
                            / (sigma ** 2)).astype(np.float64)
        self.Y = np.fft.fft2(self.label)
        self.scale = 1.0

    def _native_size(self, size_wh):
        w, h = float(size_wh[0]), float(size_wh[1])
        native_sz = int(round(((w + h) / 2.0) * (1.0 + 2.0 * self.pad)))
        return max(16, native_sz)

    def _get_patch(self, gray, center_xy, native_sz):
        # cv2.getRectSubPix 抽取以 center 为中心、边长 native_sz 的正方形 patch，
        # 边界自动外扩复制；patchSize 顺序为 (width, height)，center 为 (x, y)。
        patch = cv2.getRectSubPix(gray, (native_sz, native_sz),
                                  (float(center_xy[0]), float(center_xy[1])))
        if patch.shape[0] != self.model_sz or patch.shape[1] != self.model_sz:
            patch = cv2.resize(patch, (self.model_sz, self.model_sz),
                               interpolation=cv2.INTER_LINEAR)
        patch = patch.astype(np.float64) / 255.0
        # 逐 patch 归一化，提升对光照变化的鲁棒性
        patch -= patch.mean()
        std = patch.std()
        if std > self.eps:
            patch /= std
        return patch * self.window

    def init(self, gray, center_xy, size_wh):
        """学习模板（单样本 MOSSE + 正则化）。固定模板模式下跟踪期间不再更新。"""
        native_sz = self._native_size(size_wh)
        self.scale = native_sz / float(self.model_sz)
        X = np.fft.fft2(self._get_patch(gray, center_xy, native_sz))
        self.A = self.Y * np.conj(X)
        self.B = X * np.conj(X)
        self.H = self.A / (self.B + self.lambda_reg)
        self._trained = True

    def update(self, gray, search_center_xy, size_wh):
        """在以 search_center_xy 为中心的搜索窗内定位中心。

        Returns:
            (new_center_xy, psr) 或 (None, 0.0)（未训练时）
        """
        if not self._trained:
            return None, 0.0

        native_sz = self._native_size(size_wh)
        self.scale = native_sz / float(self.model_sz)
        S = np.fft.fft2(self._get_patch(gray, search_center_xy, native_sz))
        R = np.fft.ifft2(S * np.conj(self.H)).real

        r, c, psr = self._peak(R)
        center = (self.model_sz - 1) / 2.0
        # 响应峰相对中心的位移（模型像素）-> 原图像素
        disp_x = (c - center) * self.scale
        disp_y = (r - center) * self.scale
        new_center = (search_center_xy[0] + disp_x, search_center_xy[1] + disp_y)

        # 固定模板：跟踪时不更新滤波器，避免背景干扰引入的峰值微跳。
        # 仅当 fixed_template=False 时，以极低学习率在线缓慢更新。
        if not self.fixed_template:
            X = np.fft.fft2(self._get_patch(gray, new_center, native_sz))
            self.A = self.lr * (self.Y * np.conj(X)) + (1.0 - self.lr) * self.A
            self.B = self.lr * (X * np.conj(X)) + (1.0 - self.lr) * self.B
            self.H = self.A / (self.B + self.lambda_reg)

        return new_center, psr

    def _peak(self, R):
        """返回 (row, col, psr)，row/col 含亚像素精修；psr 为峰旁信噪比"""
        sz = self.model_sz
        ri, ci = np.unravel_index(np.argmax(R), R.shape)  # 整数索引
        peak = R[ri, ci]

        # 抛物线亚像素插值（边缘跳过）——这是抑制中心抖动的关键
        rmax, cmax = float(ri), float(ci)
        if 1 <= ri < sz - 1 and 1 <= ci < sz - 1:
            dr_den = R[ri - 1, ci] - 2.0 * peak + R[ri + 1, ci]
            dc_den = R[ri, ci - 1] - 2.0 * peak + R[ri, ci + 1]
            if abs(dr_den) > self.eps:
                rmax = ri + 0.5 * (R[ri - 1, ci] - R[ri + 1, ci]) / dr_den
            if abs(dc_den) > self.eps:
                cmax = ci + 0.5 * (R[ri, ci - 1] - R[ri, ci + 1]) / dc_den

        # PSR = (max - mean) / std，峰附近邻域（含旁瓣）置 NaN 后统计
        rr = R.copy()
        r0 = max(0, ri - 5)
        r1 = min(sz, ri + 6)
        c0 = max(0, ci - 5)
        c1 = min(sz, ci + 6)
        rr[r0:r1, c0:c1] = np.nan
        mean = np.nanmean(rr)
        std = np.nanstd(rr)
        psr = (peak - mean) / std if std > self.eps else 0.0
        return rmax, cmax, float(psr)


class NanoDcfTracker:
    """NanoTrack + 灰度 DCF 融合跟踪器。

    - NanoTrack：每帧给出鲁棒的框与尺度（并经由节点侧 YOLO 触发重初始化完成恢复）。
    - DCF：在局部搜索窗内锁定低抖动的中心。
    - 输出框 = (DCF 中心, NanoTrack 尺寸)。
    - 当 DCF 与 NanoTrack 中心偏离过大、或 DCF 峰值置信度不足时，信任 NanoTrack 并
      以 NanoTrack 中心重新锚定 DCF。

    对外暴露与原 NanoTrack 包装相同的 init/update 协议以及 tracker_type='nanotrack'，
    因此节点的 catch-up / 跳变抑制 / 卡尔曼滤波管线无需改动。
    """

    def __init__(self, nanotrack_backbone, nanotrack_head, enable_dcf=True,
                 model_sz=96, pad=1.0, sigma_factor=0.1, learning_rate=0.01,
                 psr_thresh=5.0, lambda_reg=1e-4, fixed_template=True,
                 max_div_factor=0.5):
        self.nano = NanoTracker_trt(nanotrack_backbone, nanotrack_head)
        self.dcf = GrayscaleDCF(model_sz=model_sz, pad=pad,
                                sigma_factor=sigma_factor,
                                learning_rate=learning_rate,
                                psr_thresh=psr_thresh,
                                lambda_reg=lambda_reg,
                                fixed_template=fixed_template)
        self.enable_dcf = bool(enable_dcf)
        self.max_div_factor = float(max_div_factor)
        self.tracker_type = 'nanotrack'
        self._prev_center = None

    @staticmethod
    def _gray(frame):
        if frame.ndim == 2:
            return frame
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def init(self, frame, bbox):
        gray = self._gray(frame)
        self.nano.init(frame, list(bbox))
        x, y, w, h = bbox
        center = (x + w / 2.0, y + h / 2.0)
        size = (float(w), float(h))
        self.dcf.init(gray, center, size)
        self._prev_center = center
        return True

    def update(self, frame):
        """Returns: (ok, bbox) where bbox=(x, y, w, h) top-left + size"""
        result = self.nano.track(frame)
        if not result or 'bbox' not in result:
            return False, None
        x, y, w, h = result['bbox']
        w, h = float(w), float(h)
        nano_center = (x + w / 2.0, y + h / 2.0)
        size = (w, h)

        if not self.enable_dcf:
            chosen = nano_center
        else:
            gray = self._gray(frame)
            search_center = self._prev_center if self._prev_center is not None else nano_center
            dcf_center, psr = self.dcf.update(gray, search_center, size)
            if dcf_center is None:
                chosen = nano_center
                self.dcf.init(gray, nano_center, size)
            else:
                div = math.hypot(dcf_center[0] - nano_center[0],
                                 dcf_center[1] - nano_center[1])
                max_div = self.max_div_factor * ((w + h) / 2.0)
                if psr < self.dcf.psr_thresh or div > max_div:
                    # DCF 失锁：信任 NanoTrack，并以其中心重新锚定滤波器
                    chosen = nano_center
                    self.dcf.init(gray, nano_center, size)
                else:
                    chosen = dcf_center

        self._prev_center = chosen
        return True, (chosen[0] - w / 2.0, chosen[1] - h / 2.0, w, h)

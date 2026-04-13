import cv2
import numpy as np
from pathlib import Path
from .preprocess import resize_keep_aspect, make_gray, clahe_gray
from .postprocess import nms_quads
from .geometry import order_quad_points, polygon_area
from .visualize import draw_quads


def _normalize_points(points):
    if points is None:
        return np.empty((0, 4, 2), dtype=np.float32)
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim == 2 and pts.shape == (4, 2):
        return pts.reshape(1, 4, 2)
    if pts.ndim == 3 and pts.shape[1:] == (4, 2):
        return pts
    return np.empty((0, 4, 2), dtype=np.float32)


def _filter_and_format(points, decoded_info, min_area):
    points = _normalize_points(points)
    decoded_info = decoded_info or []
    out = []
    for i, quad in enumerate(points):
        oq = order_quad_points(quad)
        area = polygon_area(oq)
        if area < min_area:
            continue
        content = decoded_info[i] if i < len(decoded_info) and decoded_info[i] is not None else ''
        if not isinstance(content, str):
            content = str(content)
        score = float(area)
        if content.strip() != '':
            score += 2_000_000.0
        out.append({'quad': oq, 'score': score, 'content': content, 'support': 1})
    return out


def _add_support_counts(dets, center_thr=28.0, iou_thr=0.12):
    if len(dets) <= 1:
        return dets
    centers = [d['quad'].mean(axis=0) for d in dets]
    for i in range(len(dets)):
        support = 1
        ci = centers[i]
        qi = dets[i]['quad']
        for j in range(len(dets)):
            if i == j:
                continue
            cj = centers[j]
            if np.linalg.norm(ci - cj) > center_thr:
                continue
            qj = dets[j]['quad']
            # Approximate overlap using axis-aligned boxes for speed.
            x0 = max(qi[:, 0].min(), qj[:, 0].min())
            y0 = max(qi[:, 1].min(), qj[:, 1].min())
            x1 = min(qi[:, 0].max(), qj[:, 0].max())
            y1 = min(qi[:, 1].max(), qj[:, 1].max())
            iw = max(0.0, x1 - x0)
            ih = max(0.0, y1 - y0)
            inter = iw * ih
            area_i = max(0.0, qi[:, 0].max() - qi[:, 0].min()) * max(0.0, qi[:, 1].max() - qi[:, 1].min())
            area_j = max(0.0, qj[:, 0].max() - qj[:, 0].min()) * max(0.0, qj[:, 1].max() - qj[:, 1].min())
            iou = inter / (area_i + area_j - inter + 1e-6)
            if iou >= iou_thr:
                support += 1
        dets[i]['support'] = support
        dets[i]['score'] += min(6, support - 1) * 1800.0
    return dets


def _detect_and_decode_multi(detector, image):
    try:
        result = detector.detectAndDecodeMulti(image)
    except UnicodeDecodeError:
        return np.empty((0, 4, 2), dtype=np.float32), []
    except cv2.error:
        return np.empty((0, 4, 2), dtype=np.float32), []
    if not isinstance(result, tuple):
        return np.empty((0, 4, 2), dtype=np.float32), []

    if len(result) == 4:
        ok, decoded_info, points, _ = result
    elif len(result) == 3:
        ok, decoded_info, points = result
    else:
        return np.empty((0, 4, 2), dtype=np.float32), []

    if not ok:
        return np.empty((0, 4, 2), dtype=np.float32), []
    return _normalize_points(points), list(decoded_info) if decoded_info is not None else []


def _detect_multi(detector, image):
    try:
        result = detector.detectMulti(image)
    except cv2.error:
        return np.empty((0, 4, 2), dtype=np.float32)
    if not isinstance(result, tuple) or len(result) < 2:
        return np.empty((0, 4, 2), dtype=np.float32)
    ok, points = result[0], result[1]
    if not ok:
        return np.empty((0, 4, 2), dtype=np.float32)
    return _normalize_points(points)

class QRPipeline:
    def __init__(self, debug_dir=None):
        self.debug_dir = Path(debug_dir) if debug_dir else None
        if self.debug_dir:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
        self.detector = cv2.QRCodeDetector()
        # Step-1 recall boost: add stronger upscale pass for tiny QR regions.
        self.scales = [1.0, 1.35, 1.7]

    def save_debug(self, image_id, name, image):
        if self.debug_dir is None:
            return
        out = self.debug_dir / f"{image_id}_{name}.png"
        cv2.imwrite(str(out), image)

    def _variant_images(self, base_color):
        gray = make_gray(base_color)
        clahe = clahe_gray(gray)
        blur = cv2.GaussianBlur(clahe, (3, 3), 0)
        thr = cv2.adaptiveThreshold(
            clahe,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            3,
        )
        otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        thr_inv = cv2.bitwise_not(thr)
        return [base_color, gray, clahe, blur, thr, otsu, thr_inv]

    def process_image(self, image_path, image_id):
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            return []

        base, scale_back = resize_keep_aspect(img, max_side=1400)
        min_area = max(80.0, float(base.shape[0] * base.shape[1]) * 0.00010)

        all_dets = []
        for scale in self.scales:
            if abs(scale - 1.0) < 1e-6:
                work = base
            else:
                work = cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

            for variant in self._variant_images(work):
                points, decoded = _detect_and_decode_multi(self.detector, variant)
                scaled_min_area = min_area * (scale ** 2)
                dets = _filter_and_format(points, decoded, min_area=scaled_min_area)
                for det in dets:
                    det['quad'] /= scale
                all_dets.extend(dets)

                # Fallback: detect corners only when decode is empty.
                extra_points = _detect_multi(self.detector, variant)
                extra_dets = _filter_and_format(extra_points, [], min_area=scaled_min_area)
                for det in extra_dets:
                    det['quad'] /= scale
                all_dets.extend(extra_dets)

        if not all_dets:
            return []

        for det in all_dets:
            det['quad'] = order_quad_points(det['quad'] * scale_back)

        all_dets = _add_support_counts(all_dets)

        merged = nms_quads(all_dets, iou_thr=0.22, center_thr=24.0)

        final_dets = []
        for m in merged:
            has_content = str(m.get('content', '')).strip() != ''
            support = int(m.get('support', 1))
            if polygon_area(m['quad']) >= 110 and (support >= 2 or has_content):
                final_dets.append({'quad': m['quad'], 'content': m.get('content', '')})

        final_dets = final_dets[:12]

        if self.debug_dir is not None and final_dets:
            vis = draw_quads(img, final_dets)
            self.save_debug(image_id, 'final_dets', vis)

        return final_dets
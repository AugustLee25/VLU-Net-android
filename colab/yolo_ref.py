"""T05 reference: numpy decode of YOLO11n / YOLO11n-seg (TFLite fp32) + COCO-style mAP. Port source for Kotlin (T10/T11).

Run (WSL): ~/vlu/venv-yolo/bin/python -I colab/yolo_ref.py            -> colab/yolo_ref_results.csv
           ... colab/yolo_ref.py --selftest     mAP self-check
           ... colab/yolo_ref.py --crosscheck   decode vs ultralytics predict on the same .tflite
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TYPES = ["haze", "rain", "noise", "blur", "lowlight"]
SIZE, CONF, IOU_NMS, GT_CONF, MAX_DET = 640, 0.25, 0.45, 0.5, 300
IOU_THRS = np.linspace(0.5, 0.95, 10)


def letterbox(img):
    """HxWx3 RGB uint8 -> [1,640,640,3] float32, ratio, pad left, pad top. round() is half-even (= kotlin.math.round)."""
    h, w = img.shape[:2]
    r = min(SIZE / h, SIZE / w)
    nw, nh = round(w * r), round(h * r)
    left, top = round((SIZE - nw) / 2 - 0.1), round((SIZE - nh) / 2 - 0.1)
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((SIZE, SIZE, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out[None].astype(np.float32) / 255, r, left, top


def box_iou(a, b):
    """[n,4], [m,4] xyxy -> [n,m]"""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def nms(boxes, scores, classes):
    """Per-class greedy NMS; returns kept indices, best first."""
    order, keep = np.argsort(-scores, kind="stable"), []
    while order.size and len(keep) < MAX_DET:
        i, rest = order[0], order[1:]
        keep.append(i)
        order = rest[(box_iou(boxes[i:i + 1], boxes[rest])[0] <= IOU_NMS) | (classes[rest] != classes[i])]
    return np.array(keep, int)


def box_mask(prob, box, r, left, top, h, w):
    """prob: 160x160 sigmoid map in letterbox space. Bilinear-sample it at each original pixel inside box, > 0.5."""
    mask = np.zeros((h, w), bool)
    x1, y1, x2, y2 = (int(np.ceil(v)) for v in box)

    def axis(lo, hi, pad):
        p = np.clip(((np.arange(lo, hi) + 0.5) * r + pad) / 4 - 0.5, 0, 159)  # 4 = 640/160
        i0 = p.astype(int)
        return i0, np.minimum(i0 + 1, 159), (p - i0).astype(np.float32)

    x0i, x1i, fx = axis(x1, x2, left)
    y0i, y1i, fy = axis(y1, y2, top)
    a = prob[np.ix_(y0i, x0i)] * (1 - fx) + prob[np.ix_(y0i, x1i)] * fx
    b = prob[np.ix_(y1i, x0i)] * (1 - fx) + prob[np.ix_(y1i, x1i)] * fx
    mask[y1:y2, x1:x2] = a * (1 - fy[:, None]) + b * fy[:, None] > 0.5
    return mask


class Yolo:
    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter

        self.it = Interpreter(str(path), num_threads=8)
        self.it.allocate_tensors()

    def __call__(self, img, conf=CONF):
        """img HxWx3 RGB uint8 -> classes, scores, boxes xyxy (original pixels), masks (list; None for detection)."""
        h, w = img.shape[:2]
        x, r, left, top = letterbox(img)
        self.it.set_tensor(self.it.get_input_details()[0]["index"], x)
        self.it.invoke()
        outs = [self.it.get_tensor(d["index"])[0] for d in self.it.get_output_details()]
        det = next(o for o in outs if o.ndim == 2).T  # [8400, 4 + 80 (+ 32)]
        proto = next((o for o in outs if o.ndim == 3), None)  # [160,160,32]
        cls = det[:, 4:84].argmax(1)
        score = det[np.arange(len(det)), 4 + cls]
        keep = score >= conf
        det, cls, score = det[keep], cls[keep], score[keep]
        center, wh = det[:, :2] * SIZE, det[:, 2:4] * SIZE  # model outputs cx,cy,w,h normalized to 0..1
        boxes = np.concatenate([center - wh / 2, center + wh / 2], 1)
        i = nms(boxes, score, cls)
        boxes = ((boxes[i] - [left, top, left, top]) / r).clip(0, [w, h, w, h])
        masks = [None] * len(i)
        if proto is not None:
            masks = [box_mask(1 / (1 + np.exp(-(proto @ det[k, 84:]))), b, r, left, top, h, w) for k, b in zip(i, boxes)]
        return cls[i], score[i], boxes, masks


def iou_box(a, b):
    return box_iou(a[None], b[None])[0, 0]


def iou_mask(a, b):
    union = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / union if union else 0.0


def mean_ap(preds, gts, iou_fn):
    """preds/gts: {image_key: [(cls, conf, box_or_mask)]}. COCO 101-point AP over classes present in gts.
    Returns (mAP50, mAP50-95)."""
    classes = sorted({g[0] for v in gts.values() for g in v})
    if not classes:
        return float("nan"), float("nan")
    ap = np.zeros((len(classes), len(IOU_THRS)))
    for ci, c in enumerate(classes):
        gt = {k: [g[2] for g in v if g[0] == c] for k, v in gts.items()}
        n_gt = sum(len(v) for v in gt.values())
        dets = sorted(((p[1], k, p[2]) for k, v in preds.items() for p in v if p[0] == c), key=lambda d: -d[0])
        if not dets:
            continue
        ious = [np.array([iou_fn(d[2], g) for g in gt.get(d[1], [])]) for d in dets]
        for ti, thr in enumerate(IOU_THRS):
            used = {k: np.zeros(len(v), bool) for k, v in gt.items()}
            tp = np.zeros(len(dets))
            for j, (d, iou) in enumerate(zip(dets, ious)):
                if iou.size:
                    free = np.where(used[d[1]], -1.0, iou)
                    best = free.argmax()
                    if free[best] >= thr - 1e-9:
                        tp[j], used[d[1]][best] = 1, True
            recall = tp.cumsum() / n_gt
            precision = tp.cumsum() / np.arange(1, len(dets) + 1)
            precision = np.maximum.accumulate(precision[::-1])[::-1]
            idx = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
            ap[ci, ti] = np.where(idx < len(dets), precision[np.minimum(idx, len(dets) - 1)], 0).mean()
    return float(ap[:, 0].mean()), float(ap.mean())


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def run():
    rows = []
    for task, name, iou_fn in (("det", "yolo11n_fp32", iou_box), ("seg", "yolo11n-seg_fp32", iou_mask)):
        model = Yolo(ROOT / "models" / f"{name}.tflite")
        data = {"gt": {}, "input": {}, "restored": {}}
        for kind in TYPES:
            for gt_path in sorted((ROOT / "data" / "test_images" / kind / "gt").glob("*.png")):
                paths = {"gt": gt_path,
                         "input": gt_path.parents[1] / "input" / gt_path.name,
                         "restored": ROOT / "data" / "ref" / "tflite_tiled" / kind / gt_path.name}
                for which, p in paths.items():
                    if p.exists():
                        cls, score, boxes, masks = model(load(p), GT_CONF if which == "gt" else CONF)
                        geom = boxes if task == "det" else masks
                        data[which][kind, gt_path.name] = [(int(c), float(s), g) for c, s, g in zip(cls, score, geom)]
        for kind in TYPES + ["all"]:
            sel = {w: {k: v for k, v in d.items() if kind in ("all", k[0])} for w, d in data.items()}
            inp = mean_ap(sel["input"], sel["gt"], iou_fn)
            complete = len(sel["restored"]) == len(sel["gt"])
            res = mean_ap(sel["restored"], sel["gt"], iou_fn) if complete else (None, None)
            fmt = lambda v: "" if v is None else f"{v:.4f}"
            rows.append([kind, task, fmt(inp[0]), fmt(res[0]), fmt(inp[1]), fmt(res[1]),
                         sum(len(v) for v in sel["gt"].values())])
    header = ["loai", "task", "mAP50_input", "mAP50_restored", "mAP50_95_input", "mAP50_95_restored", "n_pseudo_gt"]
    with open(ROOT / "colab" / "yolo_ref_results.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    for r in [header] + rows:
        print(",".join(map(str, r)))


def crosscheck():
    from ultralytics import YOLO

    for task, name in (("detect", "yolo11n_fp32"), ("segment", "yolo11n-seg_fp32")):
        mine, theirs = Yolo(ROOT / "models" / f"{name}.tflite"), YOLO(str(ROOT / "models" / f"{name}.tflite"), task=task)
        n_a = n_b = matched = 0
        box_ious, mask_ious = [], []
        for path in sorted((ROOT / "data" / "test_images").glob("*/gt/*.png")):
            cls, _, boxes, masks = mine(load(path))
            u = theirs.predict(str(path), conf=CONF, iou=IOU_NMS, imgsz=SIZE, retina_masks=True, verbose=False)[0]
            ub, uc = u.boxes.xyxy.cpu().numpy(), u.boxes.cls.cpu().numpy().astype(int)
            n_a, n_b = n_a + len(cls), n_b + len(ub)
            for i in range(len(cls)):
                same = np.where(uc == cls[i])[0]
                if same.size:
                    iou = box_iou(boxes[i:i + 1], ub[same])[0]
                    j = same[iou.argmax()]
                    if iou.max() > 0.95:
                        matched += 1
                        box_ious.append(iou.max())
                        if task == "segment":
                            mask_ious.append(iou_mask(masks[i], u.masks.data[j].cpu().numpy() > 0.5))
        extra = f", mask IoU mean {np.mean(mask_ious):.4f} min {min(mask_ious):.4f}" if mask_ious else ""
        print(f"{task}: mine {n_a}, ultralytics {n_b}, matched(same class, IoU>0.95) {matched}, "
              f"box IoU min {min(box_ious):.4f}{extra}")


def selftest():
    box = lambda *v: np.array(v, float)
    gts = {"a": [(0, 1.0, box(0, 0, 10, 10)), (1, 1.0, box(20, 20, 30, 30))]}
    assert mean_ap(gts, gts, iou_box) == (1.0, 1.0)
    assert mean_ap({}, gts, iou_box) == (0.0, 0.0)
    # 2 GT, one false positive ranked first then one hit: precision 0.5 up to recall 0.5 -> AP = 51 * 0.5 / 101
    gts = {"a": [(0, 1, box(0, 0, 10, 10)), (0, 1, box(20, 20, 30, 30))]}
    preds = {"a": [(0, 0.9, box(50, 50, 60, 60)), (0, 0.8, box(0, 0, 10, 10))]}
    assert abs(mean_ap(preds, gts, iou_box)[0] - 51 * 0.5 / 101) < 1e-9
    # IoU 0.6 passes thresholds 0.50, 0.55, 0.60 only
    gts, preds = {"a": [(0, 1, box(0, 0, 10, 10))]}, {"a": [(0, 0.9, box(0, 0, 10, 6))]}
    assert np.allclose(mean_ap(preds, gts, iou_box), (1.0, 0.3))
    print("selftest OK")


if __name__ == "__main__":
    {"--selftest": selftest, "--crosscheck": crosscheck}.get(sys.argv[1] if len(sys.argv) > 1 else "", run)()

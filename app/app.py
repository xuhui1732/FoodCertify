import sys
import os
# 禁用 ultralytics 的自动更新与依赖检查（必须放在 import ultralytics 之前）
os.environ["YOLO_OFFLINE"] = "True"
os.environ["ULTRALYTICS_AUTOINSTALL"] = "False"
if getattr(sys, 'frozen', False):
    # 获取打包后的 _internal 临时目录路径
    bundle_dir = sys._MEIPASS
    openvino_path = os.path.join(bundle_dir, 'openvino')
    if os.path.exists(openvino_path) and openvino_path not in sys.path:
        sys.path.insert(0, openvino_path)
        sys.path.insert(0, bundle_dir)
from wechat_alert import (
    is_serious_violation,
    send_foodcertify_violation_alerts
)
import re
import datetime
import threading
import importlib.util  # 👈 补充引入该模块
import json
import logging
import time
import tempfile
from collections import deque
import psutil
import difflib
import base64
import requests
import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from flask import Flask, request, jsonify, render_template, send_from_directory, session, redirect, url_for
from werkzeug.utils import secure_filename
import openvino as ov
from openai import OpenAI
from neo4j import GraphDatabase
from difflib import SequenceMatcher
from dotenv import load_dotenv

# ==============================================================
# 0. 路径拓扑树与打包兼容判定 (PyInstaller / PyArmor 适配)
# ==============================================================
if getattr(sys, 'frozen', False):
    # 打包为 EXE 运行时：外部可读写目录（存放 .env、output 等动态数据）
    BASE_DIR = os.path.dirname(sys.executable)
    # 打包内部临时解压资源目录（存放 templates、models 等内置资源）
    BUNDLE_DIR = sys._MEIPASS
else:
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    BUNDLE_DIR = BASE_DIR

# 显式指定从 BASE_DIR 加载外置 .env 文件
load_dotenv(os.path.join(BASE_DIR, ".env"))

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
DASHSCOPE_BASE_URL = os.getenv("DASHSCOPE_BASE_URL")

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_AUTH = (NEO4J_USER, NEO4J_PASSWORD)

BLOCKCHAIN_SERVICE_URL = os.getenv("BLOCKCHAIN_SERVICE_URL")

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")

FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("FLASK_PORT", 5000))

# ==============================================================
# 企业微信群机器人预警配置
# 仅食品检测报告出现“严重违规”或“不合格”时发送消息
# Webhook 配置在同目录 .env 文件中，不写入源代码
# ==============================================================
WECOM_WEBHOOK = os.getenv("WECOM_WEBHOOK", "").strip()
WECOM_REQUEST_TIMEOUT = 10


# Windows/局域网联调上传配置。可在 .env 中设置 UPLOAD_API_TOKEN；留空时兼容现有 ceshi.py。
UPLOAD_API_TOKEN = os.getenv("UPLOAD_API_TOKEN", "").strip()
UPLOAD_TEMP_DIR = os.path.join(BASE_DIR, "upload_inbox")
os.makedirs(UPLOAD_TEMP_DIR, exist_ok=True)

# ==============================================================
# 1. 动态与静态目录拓扑定义
# ==============================================================
# 外部读写/落盘目录（EXE 同级）
OUTPUT_ROOT = os.path.join(BASE_DIR, "output")
BATCH_INDEX_DIR = os.path.join(OUTPUT_ROOT, "batch_index")

# 静态内置资源路径（打包解压目录）
TEMPLATES_DIR = os.path.join(BUNDLE_DIR, "templates")
# 树莓派直接加载本地 OpenVINO IR 模型目录，不依赖 Ultralytics
STAMP_MODEL_PATH = "/home/pi/Desktop/best_openvino_model"

# 核心追溯单据链拓扑
DOC_TYPES = ["食品检验检测报告单", "发票", "出口报关单", "物流记录单", "其他"]
REQUIRED_DOC_TYPES = set(DOC_TYPES[:-1])

os.makedirs(BATCH_INDEX_DIR, exist_ok=True)
for d in DOC_TYPES:
    os.makedirs(os.path.join(OUTPUT_ROOT, d), exist_ok=True)

# ==============================================================
# 2. 边缘算力内核、远端图谱拓扑与三方大模型云端客户端初始化
# ==============================================================
# 使用 standard rapidocr 包，并直接加载本地 OpenVINO OCR 模型
OCR_MODEL_DIR = "/home/pi/Desktop/ocr_openvino_fp32"

# RapidOCR/OpenVINO 的 Infer Request 不是线程安全的；串行化共享实例调用
OCR_LOCK = threading.Lock()

def _find_ocr_model(model_dir, task_name):
    """在本地模型目录中查找 RapidOCR 的检测/识别模型文件（XML、ONNX）。"""
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"RapidOCR 模型目录不存在: {model_dir}")

    valid_ext = (".xml", ".onnx")
    files = []
    for root, _, names in os.walk(model_dir):
        for name in names:
            if name.lower().endswith(valid_ext):
                files.append(os.path.join(root, name))
    matches = [f for f in files if task_name in os.path.basename(f).lower()]
    if not matches:
        raise FileNotFoundError(
            f"在 {model_dir} 中没有找到文件名包含 '{task_name}' 的 XML/ONNX 模型。"
            f"当前模型文件: {[os.path.basename(f) for f in files]}"
        )
    # 优先 XML（OpenVINO IR），否则使用 ONNX（由 OpenVINO Runtime 读取）
    matches.sort(key=lambda f: (not f.lower().endswith(".xml"), f.lower()))
    return matches[0]

try:
    from rapidocr import RapidOCR, EngineType

    det_model_path = _find_ocr_model(OCR_MODEL_DIR, "det")
    rec_model_path = _find_ocr_model(OCR_MODEL_DIR, "rec")

    # 若模型目录带有识别字典，则显式指定；否则使用 RapidOCR 对应版本默认配置
    key_candidates = []
    for root, _, names in os.walk(OCR_MODEL_DIR):
        for name in names:
            if name.lower().endswith((".txt", ".dict")) and any(
                k in name.lower() for k in ("key", "dict", "ppocr")
            ):
                key_candidates.append(os.path.join(root, name))
    ocr_params = {
        "Global.use_cls": False,
        "Det.engine_type": EngineType.OPENVINO,
        "Det.model_path": det_model_path,
        "Rec.engine_type": EngineType.OPENVINO,
        "Rec.model_path": rec_model_path,
    }
    if key_candidates:
        ocr_params["Rec.rec_keys_path"] = key_candidates[0]

    ocr_engine = RapidOCR(params=ocr_params)
    print(">>> [引擎就位] 已通过 rapidocr + OpenVINO 加载本地 OCR 模型。")
    print(f"    OCR 模型目录: {OCR_MODEL_DIR}")
    print(f"    Det 模型: {det_model_path}")
    print(f"    Rec 模型: {rec_model_path}")
except Exception as e:
    print(f"❌ 加载本地 RapidOCR OpenVINO 模型失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 明确指定 Flask 前端 HTML 模板路径
app = Flask(__name__, template_folder=TEMPLATES_DIR)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "food_safety_secure_key_2026_audit")

# 初始化 OpenAI 客户端（接入通义千问）
try:
    client = OpenAI(
        api_key=DASHSCOPE_API_KEY,
        base_url=DASHSCOPE_BASE_URL,
    )
    print("🧠 结构化引擎 (通义千问) 初始化成功。")
except Exception as e:
    print(f"⚠️ [大模型警告] 客户端初始化失败: {str(e)}")
    client = None

# 直接通过 OpenVINO Runtime 加载印章检测模型（不使用 Ultralytics）
class OpenVINODetector:
    """适配常见 Ultralytics 导出的 OpenVINO YOLO 检测模型输出。"""

    def __init__(self, model_dir, device="CPU"):
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(f"OpenVINO 模型目录不存在: {model_dir}")

        xml_candidates = [
            os.path.join(model_dir, name)
            for name in os.listdir(model_dir)
            if name.lower().endswith(".xml")
        ]
        if not xml_candidates:
            raise FileNotFoundError(
                f"目录中没有找到 .xml 模型文件: {model_dir}。"
                "请确认 best_openvino_model 目录包含 .xml 和对应的 .bin 文件。"
            )

        # 优先使用目录中与目录名匹配的 XML，否则使用第一个 XML
        preferred_xml = os.path.join(model_dir, os.path.basename(model_dir) + ".xml")
        self.model_path = preferred_xml if os.path.isfile(preferred_xml) else sorted(xml_candidates)[0]

        self.core = ov.Core()
        model = self.core.read_model(self.model_path)
        self.compiled_model = self.core.compile_model(model, device)
        self.input_port = self.compiled_model.input(0)
        self.output_ports = list(self.compiled_model.outputs)

        input_shape = list(self.input_port.shape)
        if len(input_shape) != 4:
            raise ValueError(f"暂不支持非四维图像输入，模型输入形状为: {input_shape}")

        # 模型通常为 NCHW；如果通道维在末尾，则按 NHWC 处理
        if input_shape[1] in (1, 3, 4):
            self.input_layout = "NCHW"
            self.input_h = int(input_shape[2])
            self.input_w = int(input_shape[3])
        elif input_shape[3] in (1, 3, 4):
            self.input_layout = "NHWC"
            self.input_h = int(input_shape[1])
            self.input_w = int(input_shape[2])
        else:
            raise ValueError(f"无法识别模型输入布局: {input_shape}")

        print(f"✅ OpenVINO 模型加载成功: {self.model_path}")
        print(f"   输入形状: {input_shape}; 推理设备: {device}")

    @staticmethod
    def _letterbox(image, target_w, target_h):
        h, w = image.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_x = (target_w - new_w) / 2
        pad_y = (target_h - new_h) / 2
        left, top = int(round(pad_x - 0.1)), int(round(pad_y - 0.1))
        right, bottom = target_w - new_w - left, target_h - new_h - top
        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        canvas[top:top + new_h, left:left + new_w] = resized
        return canvas, scale, left, top

    def infer(self, image, conf=0.3, iou=0.45):
        if image is None or image.size == 0:
            return []

        original_h, original_w = image.shape[:2]
        padded, scale, pad_x, pad_y = self._letterbox(
            image, self.input_w, self.input_h
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        if self.input_layout == "NCHW":
            tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        else:
            tensor = tensor[None, ...]

        outputs = self.compiled_model({self.input_port: tensor})
        output = np.asarray(outputs[self.output_ports[0]])
        output = np.squeeze(output)

        if output.ndim == 1:
            output = output[None, :]
        if output.ndim != 2:
            raise ValueError(f"无法解析的 YOLO 输出形状: {output.shape}")

        detections = []

        # YOLOv10 end-to-end 常见输出: [N, 6] = x1,y1,x2,y2,score,class
        if output.shape[-1] == 6 and output.shape[0] >= 6:
            rows = output
        elif output.shape[0] == 6 and output.shape[1] > 6:
            rows = output.T
        else:
            rows = None

        if rows is not None:
            for row in rows:
                x1, y1, x2, y2, score, cls_id = [float(v) for v in row[:6]]
                if not np.isfinite(score) or score < conf:
                    continue
                if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
                    x1 *= self.input_w
                    x2 *= self.input_w
                    y1 *= self.input_h
                    y2 *= self.input_h
                x1 = (x1 - pad_x) / scale
                x2 = (x2 - pad_x) / scale
                y1 = (y1 - pad_y) / scale
                y2 = (y2 - pad_y) / scale
                x1 = max(0, min(original_w - 1, x1))
                x2 = max(0, min(original_w - 1, x2))
                y1 = max(0, min(original_h - 1, y1))
                y2 = max(0, min(original_h - 1, y2))
                if x2 > x1 and y2 > y1:
                    detections.append({
                        "box": [x1, y1, x2, y2],
                        "confidence": float(score),
                        "class_id": int(cls_id)
                    })
            return detections

        if output.shape[0] < output.shape[1] and output.shape[0] >= 5:
            predictions = output.T
        else:
            predictions = output

        boxes, scores, class_ids = [], [], []
        for pred in predictions:
            if len(pred) < 5:
                continue
            cx, cy, bw, bh = [float(v) for v in pred[:4]]
            class_scores = pred[4:]
            cls_id = int(np.argmax(class_scores))
            score = float(class_scores[cls_id])
            if not np.isfinite(score) or score < conf:
                continue

            x1, y1 = cx - bw / 2, cy - bh / 2
            x2, y2 = cx + bw / 2, cy + bh / 2
            if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
                x1 *= self.input_w
                x2 *= self.input_w
                y1 *= self.input_h
                y2 *= self.input_h

            x1 = (x1 - pad_x) / scale
            x2 = (x2 - pad_x) / scale
            y1 = (y1 - pad_y) / scale
            y2 = (y2 - pad_y) / scale
            x1 = max(0, min(original_w - 1, x1))
            x2 = max(0, min(original_w - 1, x2))
            y1 = max(0, min(original_h - 1, y1))
            y2 = max(0, min(original_h - 1, y2))
            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
            scores.append(score)
            class_ids.append(cls_id)

        if boxes:
            keep = cv2.dnn.NMSBoxes(boxes, scores, conf, iou)
            for idx in np.array(keep).reshape(-1) if len(keep) else []:
                x, y, w, h = boxes[int(idx)]
                detections.append({
                    "box": [float(x), float(y), float(x + w), float(y + h)],
                    "confidence": float(scores[int(idx)]),
                    "class_id": int(class_ids[int(idx)])
                })
        return detections


try:
    stamp_detector = OpenVINODetector(STAMP_MODEL_PATH, device="CPU")
    print("🚀 成功加载 OpenVINO 印章检测端侧模型（直接推理，不依赖 Ultralytics）")
except Exception as e:
    print(f"❌ 加载印章检测模型失败: {str(e)}")
    stamp_detector = None

# 全局状态控制中心
data_lock = threading.Lock()
# 摄像头自动采集与 HTTP 上传共用同一条审核流水线，串行执行以保护批次全局状态。
PIPELINE_LOCK = threading.Lock()
current_batch_id = None
batch_records = []
batch_doc_types = set()
total_count = 0

web_status = {
    "status": "ready",
    "latest_filename": None,
    "latest_type": "就绪/等待终端数据",
    "latest_text": "当前没有正在处理的文档序列...",
    "latest_json": None,
    "report": [],
    "batch_id": "无活跃批次",
    "collected": [],
    "last_update": "--",
    "img_url": None,
    "raw_path": "",
    "total_count": 0,
    "data_source": "系统就绪",
    "time_costs": None
}


# ==============================================================
# 3. ⚡ 图像标准化空间重排与多角度自适应计算核 (极速优化版)
# ==============================================================
def run_single_ocr(img_input):
    """ 针对单张输入图像执行基础 RapidOCR 提取与行重排 """
    try:
        with OCR_LOCK:
            ocr_output = ocr_engine(img_input)

        if isinstance(ocr_output, tuple):
            result = ocr_output[0]
        else:
            result = ocr_output

        if result is None:
            return "", []

        parsed_boxes = []
        result_boxes = getattr(result, "boxes", None)
        result_texts = getattr(result, "txts", None)
        result_scores = getattr(result, "scores", None)

        if result_boxes is not None and result_texts is not None:
            result_scores = result_scores if result_scores is not None else [1.0] * len(result_texts)
            rows_to_parse = [
                (box, text, score)
                for box, text, score in zip(result_boxes, result_texts, result_scores)
            ]
        else:
            rows_to_parse = result or []

        for item in rows_to_parse:
            if isinstance(item, (tuple, list)) and len(item) == 3:
                box, text, score = item
            else:
                continue
            if box is None or text is None:
                continue
            score = float(score) if score is not None else 1.0
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            parsed_boxes.append({
                'x_min': min(xs), 'x_max': max(xs),
                'y_min': min(ys), 'y_max': max(ys),
                'text': str(text), 'score': score
            })

        parsed_boxes.sort(key=lambda b: b['y_min'])
        rows = []
        for box in parsed_boxes:
            if not rows:
                rows.append([box])
                continue
            last_row = rows[-1]
            row_y_min = min(b['y_min'] for b in last_row)
            row_y_max = max(b['y_max'] for b in last_row)
            row_height = row_y_max - row_y_min
            overlap = min(box['y_max'], row_y_max) - max(box['y_min'], row_y_min)
            box_h = box['y_max'] - box['y_min']

            if overlap > 0 and (overlap / min(box_h, row_height)) > 0.45:
                last_box_in_row = max(last_row, key=lambda b: b['x_max'])
                horizontal_gap = box['x_min'] - last_box_in_row['x_max']
                if horizontal_gap > (img_input.shape[1] * 0.35):
                    rows.append([box])
                else:
                    last_row.append(box)
            else:
                rows.append([box])

        cleaned_text_list = []
        for row in rows:
            row.sort(key=lambda b: b['x_min'])
            for box in row:
                cleaned_text_list.append(
                    box['text'].replace("*", "").replace("(", "（").replace(")", "）").replace("￥", "¥"))

        pred_text = "".join(cleaned_text_list)
        return pred_text, parsed_boxes
    except Exception as e:
        print(f"❌ 基础OCR重排核异常: {str(e)}")
        return "", []


def local_advanced_ocr_pipeline_core(img_raw):
    """ [极速优化版] 去除多角度盲测循环，直接对正向图片执行单次高精 OCR 与霍夫纠偏流水线 """
    try:
        h_orig, w_orig = img_raw.shape[:2]
        target_side = 960
        max_side = max(h_orig, w_orig)
        if max_side > target_side:
            scale = target_side / max_side
            img_scaled = cv2.resize(img_raw, (int(w_orig * scale), int(h_orig * scale)), interpolation=cv2.INTER_AREA)
        else:
            img_scaled = img_raw.copy()

        # 🌟 移除原本耗时的 4 角度循环 [0, 90, 180, 270]，直接对正向图做一次推理
        best_text, best_boxes = run_single_ocr(img_scaled)
        img_oriented = img_raw.copy()

        if best_boxes:
            gray = cv2.cvtColor(img_oriented, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)
            if lines is not None:
                angles = []
                for line in lines:
                    coords = np.asarray(line).reshape(-1)
                    if coords.size < 4:
                        continue

                    x1, y1, x2, y2 = map(float, coords[:4])
                    angle = np.arctan2(
                        y2 - y1, x2 - x1
                    ) * 180 / np.pi

                    if -15 < angle < 15:
                        angles.append(float(angle))
                if angles:
                    median_angle = np.median(angles)
                    H, W = img_oriented.shape[:2]
                    M = cv2.getRotationMatrix2D((W // 2, H // 2), median_angle, 1.0)
                    img_oriented = cv2.warpAffine(img_oriented, M, (W, H), flags=cv2.INTER_CUBIC,
                                                  borderMode=cv2.BORDER_REPLICATE)

        return best_text, best_boxes, img_oriented
    except Exception as e:
        print(f"❌ 智能空间重排流水线全局异常: {str(e)}")
        return "", [], img_raw


def classify_document_type(text):
    if not text: return "其他"
    text = text.replace(" ", "").replace("\n", "")
    if "检验报告" in text or "检测报告" in text: return "食品检验检测报告单"
    if "发票" in text: return "发票"
    if "报关单" in text or "海关" in text: return "出口报关单"
    if any(k in text for k in ["物流", "运单", "出库", "送货", "后勤", "配货", "配货单"]):
        return "物流记录单"
    return "other"


def detect_stamps_workflow_core(img_matrix):
    stamp_info = {"has_stamp": False, "stamp_count": 0, "confidences": []}
    if stamp_detector is None:
        return stamp_info
    try:
        detections = stamp_detector.infer(img_matrix, conf=0.3)
        if detections:
            stamp_info["has_stamp"] = True
            stamp_info["stamp_count"] = len(detections)
            stamp_info["confidences"] = [
                float(item["confidence"]) for item in detections
            ]
    except Exception as e:
        print(f"印章检测端侧异常: {str(e)}")
        import traceback
        traceback.print_exc()
    return stamp_info


# ==============================================================
# 4. 🎯 混合结构化抽取引擎与被认可的知识图谱打分审计核 (含精准耗时采样)
# ==============================================================
def normalize_unit(unit_str):
    if not unit_str: return ""
    unit_str = unit_str.lower().replace(" ", "")
    return unit_str.replace("μg", "ug")


def is_value_not_detected(val_raw):
    """严格判定‘未检出/零值’，避免把 10、100、0.5 这类含 0 的数值误判为未检出。"""
    s = str(val_raw or "").strip()
    if not s:
        return False
    # 明确的未检出语义关键词
    if any(k in s for k in ("未检出", "不得检出", "阴性", "not detected", "NOT DETECTED", "N.D.")):
        return True
    # 纯零值：0、0.0、<0、≤0（整串匹配，而不是子串包含）
    if re.fullmatch(r"[<≤]?\s*0+(\.0+)?\s*", s):
        return True
    return False


def convert_value_to_kg_unit(det_val, det_unit, kg_unit):
    det_u = normalize_unit(det_unit)
    kg_u = normalize_unit(kg_unit)
    if det_u == kg_u: return det_val, "无需换算"
    if kg_u == "mg/kg" and det_u == "ug/kg": return det_val / 1000.0, "已将 ug/kg 换算为 mg/kg"
    if kg_u == "ug/kg" and det_u == "mg/kg": return det_val * 1000.0, "已将 mg/kg 换算为 ug/kg"
    if kg_u == "cfu/g" and "万" in det_unit: return det_val * 10000.0, "已将万CFU/g换算为CFU/g"
    return det_val, f"⚠️ 单位未匹配({det_unit} vs {kg_unit})"


def clean_item_name(name_str):
    if not name_str: return ""
    name_str = re.sub(r'[\(（].*?[\)）]', '', name_str)
    name_str = name_str.replace("总", "").replace("及其再残留限量", "").replace("代谢物", "").replace("盐酸", "")
    return name_str.split("/")[0].strip()


def get_text_similarity(str1, str2):
    if not str1 or not str2: return 0.0
    return SequenceMatcher(None, str1, str2).ratio()


def extract_product_name_from_ocr(text):
    """从 OCR 文本中按字段标签提取产品/样品名称，避免从标准条款误判肉种。"""
    if not text:
        return ""
    compact = re.sub(r"[ \t]+", "", str(text))
    patterns = [
        r"(?:产品名称|样品名称|样品名称及规格|样品类别|受检产品|检验产品)[：:]?([^，,；;\n]{2,30})",
    ]
    for pattern in patterns:
        match = re.search(pattern, compact)
        if match:
            value = match.group(1).strip("：:：。.;；,，")
            # pred_str 是 OCR 文本框拼接结果，未必保留换行；同时截断常见后续标题/字段。
            value = re.split(
                r"(?:检验检测报告单|食品检验报告单|检验报告单|检测报告单|"
                r"检验报告|检测报告|检测项目|检验项目|生产日期|抽样日期|"
                r"检验日期|规格型号|委托单位|生产者)[：:]?",
                value
            )[0]
            if value:
                return value
    return ""


def infer_meat_type(product_name):
    """只依据报告明确提取的产品/样品名称识别肉种，不根据候选顺序猜测。"""
    text = re.sub(r"\s+", "", str(product_name or "")).lower()
    species_patterns = [
        ("猪", ["猪产品", "猪肉", "pork", "pig", "swine"]),
        ("牛", ["牛产品", "牛肉", "beef", "cattle"]),
        ("羊", ["羊产品", "羊肉", "mutton", "lamb", "sheep"]),
        ("鸡", ["鸡产品", "鸡肉", "chicken"]),
        ("鸭", ["鸭产品", "鸭肉", "duck"]),
    ]
    for species, terms in species_patterns:
        if any(term in text for term in terms):
            return species
    return ""


def get_candidate_species(limit_item):
    """从知识图谱限值节点 name 中识别其适用肉种。"""
    name = re.sub(r"\s+", "", str(limit_item.get("name", "")))
    species_terms = {
        "猪": ("猪肉", "猪产品"),
        "牛": ("牛肉", "牛产品"),
        "羊": ("羊肉", "羊产品"),
        "鸡": ("鸡肉", "鸡产品"),
        "鸭": ("鸭肉", "鸭产品"),
    }
    found = [species for species, terms in species_terms.items()
             if any(term in name for term in terms)]
    return found[0] if len(found) == 1 else ""


def get_raw_meat_limits_from_neo4j():
    try:
        with GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH) as driver:
            with driver.session() as session:
                cypher = """
                MATCH (f:食品类别 {name: "原料肉"})
                MATCH (f)-[*0..3]-(target)
                MATCH (target)-[]-(l:限值)
                RETURN DISTINCT properties(l) AS limit_item
                """
                result = session.run(cypher)
                return [record["limit_item"] for record in result]
    except Exception as e:
        print(f"❌ 远程云端 Neo4j 图谱网络接入失败: {str(e)}")
        return []


def local_regex_extract_core(pred_str, doc_type, parsed_boxes=None, image_path=None):
    norm_pred = pred_str.replace(" ", "").replace(":", "：").replace("（", "(").replace("）", ")")
    pred_kie = {}
    confidence_map = {}

    def fetch_ocr_score(text_segment):
        if not text_segment or not parsed_boxes: return 0.0
        best_score = 0.0
        for b in parsed_boxes:
            clean_box_txt = b['text'].replace(" ", "").replace(":", "：").replace("（", "(").replace("）", ")").replace(
                "￥", "¥")
            if text_segment in clean_box_txt:
                return b['score']
            ratio = difflib.SequenceMatcher(None, text_segment, clean_box_txt).ratio()
            if ratio > 0.6:
                best_score = max(best_score, b['score'])
        return best_score if best_score > 0 else 0.85

    if doc_type == "食品检验检测报告单":
        if client is None: return {"错误": "大模型客户端未初始化"}, {}, []
        if not image_path or not os.path.exists(image_path): return {"错误": "丢失图片源"}, {}, []

        try:
            t_kg_fetch_start = time.perf_counter()
            print("🔗 [知识图谱交互] 正在动态连接云端 Neo4j 数据库获取【原料肉】准入阈值拓扑...")
            kg_limits = get_raw_meat_limits_from_neo4j()
            kg_allowed_items = list(
                set([kl.get("belong") for kl in kg_limits if isinstance(kl, dict) and kl.get("belong")]))
            t_kg_fetch_ms = (time.perf_counter() - t_kg_fetch_start) * 1000
            print(f"📊 图谱激活成功，当前已成功拉取支持的核心比对指标: {len(kg_allowed_items)} 种。")

            print("📡 [同步云端算力] 启动通义千问 (Qwen-VL) 进行全要素跨模态自适应结构化分析...")
            with open(image_path, "rb") as img_file:
                img_base64 = base64.b64encode(img_file.read()).decode('utf-8')

            whitelist_str = json.dumps(kg_allowed_items, ensure_ascii=False) if kg_allowed_items else "常见食品理化指标与微生物指标"

            prompt = f"""
            你是一个食品安全系统的数据清洗与结构化专家。
            请审阅图片，精准判定单据类型（检验报告单、发票、出库单、送货单），提取全要素字段。

            🎯 【核心规则】：
            1. **全量无损提取**：必须将原始单据中出现的**所有检测项目/指标**全部提取出来。不管它在不在系统标准白名单里，都必须无条件转为 JSON 对象。报告里有多少个检测项，就必须吐出多少个 JSON，严禁自行漏报或过滤！
            2. **严格区分检测结果与标准值**：
               - `value` 字段必须精准对应图片中的【检测结果/实测值】（如：10、0.05、未检出、<30）。
               - 严禁将【标准值/限量值】（如：<=15、<=0.2、<=1.0、不得检出）错填到 `value` 字段中！
            3. **禁止行合并**：如果某指标重复出现了多次，必须在返回的 JSON 数组中保留完全相同的行数，不允许做聚类或去重。
            4. **处理未检出/空值**：如果检测结果是“未检出”或为空，`value` 请保留为 "未检出"，绝对不能因为没有具体数值而丢弃该行。
            5. **单位规范化**：精准提取指标对应的单位。挥发性盐基氮的单位若模糊，请对齐为 mg/100g。
            6. **产品类别提取**：必须从报告中的“产品名称/样品名称/样品类别/受检产品”等字段提取实际产品名称，写入 document_info.product_name。不得根据知识图谱候选限值推测产品名称；如果报告中没有明确产品名称，则填写空字符串。比如报告写“猪产品”，必须原样提取为“猪产品”。

            受控知识图谱指标列表：{whitelist_str}

            ⚠️ 严格仅输出标准的 JSON 字符串，不要包含 Markdown 标记(如 ```json) 和任何多余的解释。

            输出格式定义：
            {{
              "document_info": {{
                "title": "单据名称",
                "customer_name": "客户/购买方/委托单位名称",
                "document_number": "核心单据编号", 
                "delivery_date": "单据核心日期（YYYY-MM-DD）",
                "delivery_address": "送货地址或车牌号（若有）",
                "remarks": "表格以外的独立备注文本，没有则填 null",
                "product_name": "报告中的产品名称或样品名称，例如猪产品、猪肉；未明确出现则填空字符串"
              }},
              "material_items": [
                {{
                  "material_name": "原始检测项目名称",
                  "specification": "规格 或 标准限量值",
                  "brand": "实际检测结果文本",
                  "unit": "单位符号",
                  "detection_method": "检测方法"
                }}
              ],
              "detected_chemical_items": [
                 {{ 
                   "belong": "直接映射或填写的检测项名称", 
                   "value": "纯检测结果值",
                   "unit": "单位"
                 }}
              ]
            }}
            """

            response = client.chat.completions.create(
                model="qwen3-vl-plus",
                max_tokens=4096,
                response_format={"type": "json_object"},
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img_base64}"
                            }
                        }
                    ]
                }],
                temperature=0.01
            )

            raw_content = response.choices[0].message.content.strip()
            clean_json_str = re.sub(r"^```json\s*|```$", "", raw_content, flags=re.IGNORECASE).strip()
            parsed_dict = json.loads(clean_json_str)
            print("✅ [大模型提取完毕] 通义千问跨模态全要素结构化映射成功。")

            # 读取报告自身的产品/样品名称，为肉种专属限值消歧提供上下文。
            document_info = parsed_dict.get("document_info", {})
            if not isinstance(document_info, dict):
                document_info = {}
            product_name = str(
                document_info.get("product_name")
                or parsed_dict.get("product_name")
                or ""
            ).strip()
            if not product_name:
                product_name = extract_product_name_from_ocr(pred_str)
            meat_type = infer_meat_type(product_name)
            if product_name:
                print(f"📦 [产品类别上下文] 报告产品名称：{product_name}")
            if meat_type:
                print(f"🔎 [产品类别识别] 已识别为：{meat_type}产品")
            else:
                print("⚠️ [产品类别识别] 未能从报告产品名称中可靠识别肉种。")

            t_kg_audit_start = time.perf_counter()
            print("⚖️ [知识图谱多字段解耦审计启动] 开始进行深层限值合规性对比分析（完美兼容兽药残留）...")
            analysis_report_raw = []

            detected_results = parsed_dict.get("detected_chemical_items", [])
            if not detected_results and parsed_dict.get("material_items"):
                for mat in parsed_dict.get("material_items", []):
                    detected_results.append({
                        "belong": mat.get("material_name"),
                        "value": mat.get("brand"),
                        "unit": mat.get("unit")
                    })

            for detected in detected_results:
                if not isinstance(detected, dict): continue
                detected_belong = detected.get("belong", "")
                detected_val_raw = detected.get("value")
                detected_unit_raw = detected.get("unit", "")

                if not detected_belong: continue
                if "挥发性盐基氮" in detected_belong and normalize_unit(detected_unit_raw) == "mg/kg":
                    detected_unit_raw = "mg/100g"

                clean_ocr_name = clean_item_name(detected_belong)

                scored_candidates = []
                for kl in kg_limits:
                    if not isinstance(kl, dict): continue
                    kg_belong = kl.get("belong", "")
                    kg_name_field = kl.get("name", "")

                    clean_kg_belong = clean_item_name(kg_belong)
                    clean_kg_name_field = clean_item_name(kg_name_field)

                    is_match = False
                    match_score = 0.0

                    if clean_ocr_name in clean_kg_belong or clean_kg_belong in clean_ocr_name:
                        is_match = True
                        match_score = 1.0
                    elif clean_ocr_name in clean_kg_name_field or clean_kg_name_field in clean_ocr_name:
                        is_match = True
                        match_score = 0.9
                    else:
                        sim1 = get_text_similarity(clean_ocr_name, clean_kg_belong)
                        sim2 = get_text_similarity(clean_ocr_name, clean_kg_name_field)
                        max_sim = max(sim1, sim2)
                        if max_sim >= 0.5:
                            is_match = True
                            match_score = max_sim

                    if is_match:
                        scored_candidates.append((match_score, kl))

                scored_candidates.sort(key=lambda x: x[0], reverse=True)

                # ======================================================
                # 基于报告产品名称的肉种上下文消歧
                # 例如：报告产品名称=猪产品，检测项目=水分，
                # 则从“猪肉水分/鸡肉水分/牛肉水分/羊肉水分”中
                # 选择猪肉对应的限值，而不是依赖 Neo4j 返回顺序。
                # 此规则对所有存在肉种专属限值的检测指标生效。
                # ======================================================
                species_specific = [
                    (score, kl)
                    for score, kl in scored_candidates
                    if get_candidate_species(kl)
                ]
                distinct_species = {
                    get_candidate_species(kl)
                    for _, kl in species_specific
                    if get_candidate_species(kl)
                }

                if species_specific:
                    generic_candidates = [
                        (score, kl)
                        for score, kl in scored_candidates
                        if not get_candidate_species(kl)
                    ]

                    if meat_type:
                        matched_species_candidates = [
                            (score, kl)
                            for score, kl in species_specific
                            if get_candidate_species(kl) == meat_type
                        ]
                        if matched_species_candidates:
                            scored_candidates = matched_species_candidates
                            print(
                                f"🎯 [图谱上下文匹配] {product_name} + {detected_belong} -> "
                                + "；".join(
                                    str(kl.get("name", ""))
                                    for _, kl in matched_species_candidates
                                )
                            )
                        elif generic_candidates:
                            # 当前指标没有该肉种专属节点时，只允许使用真正通用的限值。
                            scored_candidates = generic_candidates
                            print(
                                f"ℹ️ [图谱上下文匹配] 未找到{meat_type}专属限值，"
                                "改用无物种限定的通用限值。"
                            )
                        else:
                            scored_candidates = []
                            print(
                                f"❌ [图谱上下文匹配] 图谱中没有{meat_type}对应的"
                                f"“{detected_belong}”限值，不借用其他肉类限值。"
                            )
                    else:
                        # 无法确认报告肉种时，禁止从多个肉种专属限值中任意取第一条。
                        scored_candidates = generic_candidates
                        if len(distinct_species) > 1:
                            print(
                                f"⚠️ [图谱上下文匹配] {detected_belong} 存在多个肉种专属限值，"
                                "但报告产品类别未知；仅保留通用限值候选。"
                            )
                        elif not generic_candidates:
                            print(
                                f"⚠️ [图谱上下文匹配] 无法识别产品肉种，"
                                f"不自动套用唯一候选肉种 {next(iter(distinct_species), '')} 的专属限值。"
                            )

                if not scored_candidates:
                    analysis_report_raw.append({
                        "item_name": detected_belong,
                        "value": f"{detected_val_raw} {detected_unit_raw}".strip(),
                        "kg_standard": "未找到图谱匹配项",
                        "conclusion": "⚪ 无法评估 (未匹配到对应限值的标准)"
                    })
                    continue

                best_score, best_kl = scored_candidates[0]
                std_text = best_kl.get("name", "无标准文本说明")
                kg_display_belong = best_kl.get("belong", "")
                if kg_display_belong == "兽药残留" and "：" in std_text:
                    kg_display_belong = std_text.split("：")[0].split(":")[0]

                conclusion = "💡 请结合标准文本人工确认"

                is_microbiological = "n=" in std_text.lower() or "m=" in std_text.lower() or any(
                    k in kg_display_belong for k in ["菌落", "大肠", "沙门", "霉菌", "酵母"])
                is_detected_negative = is_value_not_detected(detected_val_raw)

                if is_microbiological:
                    conclusion = "💡 微生物限值特殊，请人工核对标准文本"

                    def parse_exponential_limit(val_str):
                        if not val_str: return None
                        val_str = val_str.strip()
                        if "^" in val_str:
                            exp_match = re.search(r"10\^(\d+)", val_str)
                            if exp_match: return 10 ** int(exp_match.group(1))
                        if val_str in ["102", "103", "104", "105", "106"]:
                            return 10 ** int(val_str[2])
                        num_match = re.search(r"([0-9.]+)", val_str)
                        return float(num_match.group(1)) if num_match else None

                    std_text_clean = std_text.replace(" ", "")
                    all_limits = re.findall(r"[mM]=([0-9\^+]+)", std_text_clean)

                    m_val, M_val = None, None
                    if len(all_limits) == 1:
                        m_val = parse_exponential_limit(all_limits[0])
                    elif len(all_limits) >= 2:
                        val1 = parse_exponential_limit(all_limits[0])
                        val2 = parse_exponential_limit(all_limits[1])
                        if val1 is not None and val2 is not None:
                            m_val = min(val1, val2)
                            M_val = max(val1, val2)

                    det_raw_str = str(detected_val_raw).replace(" ", "").lower()
                    has_less_than = "<" in det_raw_str
                    det_num_match = re.search(r"([0-9.]+)", det_raw_str)
                    det_val = float(det_num_match.group(1)) if det_num_match else None

                    det_unit_lower = str(detected_unit_raw).replace(" ", "").lower()
                    std_text_lower = std_text.lower().replace(" ", "")

                    is_det_per_100 = "100g" in det_unit_lower or "100ml" in det_unit_lower
                    is_std_per_100 = "100g" in std_text_lower or "100ml" in std_text_lower

                    if det_val is not None and is_det_per_100 and not is_std_per_100:
                        det_val = det_val / 100.0

                    if "不得检出" in std_text or (m_val == 0):
                        if is_detected_negative or (det_val is not None and det_val == 0) or has_less_than:
                            conclusion = "✅ 🟢 合格"
                        else:
                            conclusion = "❌ 🔴 严重违规 (指标超标/不合格)"
                    elif m_val is not None and det_val is not None:
                        if det_val <= m_val:
                            conclusion = "✅ 🟢 合格"
                        elif M_val is not None and det_val > M_val:
                            conclusion = "❌ 🔴 严重违规 (指标超标/不合格)"
                        elif M_val is not None and m_val < det_val <= M_val:
                            conclusion = "⚠️ 🟡 临界合格 (需结合抽样数c确认)"
                        else:
                            conclusion = "💡 请结合标准文本人工确认"
                    else:
                        conclusion = "💡 标准限值解析缺失，请人工确认"

                else:
                    is_compliant = True
                    if is_detected_negative:
                        conclusion = "✅ 🟢 合格"
                    else:
                        if "不得检出" in std_text:
                            if any(k in str(detected_val_raw) for k in ["检出", "阳性"]):
                                is_compliant = False
                            else:
                                # 不得检出类标准：实测为任何正数即视为检出，判不合规
                                _nd_num = re.search(r"(\d+\.?\d*)", str(detected_val_raw))
                                if _nd_num and float(_nd_num.group(1)) > 0:
                                    is_compliant = False
                        else:
                            kg_limit_nums = [float(n) for n in re.findall(r"\d+\.?\d*", std_text)]
                            # 优先取 ≤ / <= / < 后的第一个数字作为准入限值，
                            # 避免标准文本中的条款编号、抽样数等其它数字把限值抬高导致误判合格。
                            limit_match = re.search(r"[≤<]=?\s*(\d+\.?\d*)", std_text)
                            kg_limit = float(limit_match.group(1)) if limit_match else (max(kg_limit_nums) if kg_limit_nums else None)
                            det_num_match = re.search(r"(\d+\.?\d*)", str(detected_val_raw))
                            if det_num_match and kg_limit is not None:
                                det_val_float = float(det_num_match.group(1))

                                det_u = normalize_unit(detected_unit_raw)
                                if "mg/kg" in std_text.lower() and det_u == "ug/kg":
                                    det_val_float = det_val_float / 1000.0
                                elif "ug/kg" in std_text.lower() and det_u == "mg/kg":
                                    det_val_float = det_val_float * 1000.0

                                if det_val_float > kg_limit:
                                    is_compliant = False

                        if not is_compliant:
                            conclusion = "❌ 🔴 严重违规 (指标超标/不合格)"
                        else:
                            conclusion = "✅ 🟢 合格"

                analysis_report_raw.append({
                    "item_name": f"{detected_belong} -> [{kg_display_belong}]",
                    "value": f"{detected_val_raw} {detected_unit_raw}".strip(),
                    "kg_standard": std_text,
                    "conclusion": conclusion
                })

            analysis_report = []
            seen_keys = set()
            for r in analysis_report_raw:
                clean_std = r["kg_standard"].replace(" ", "")
                unique_key = (r["item_name"], r["value"], clean_std, r["conclusion"])
                if unique_key not in seen_keys:
                    seen_keys.add(unique_key)
                    analysis_report.append(r)

            t_kg_audit_ms = (time.perf_counter() - t_kg_audit_start) * 1000
            total_kg_process_ms = t_kg_fetch_ms + t_kg_audit_ms

            pred_kie = {
                "document_type": doc_type,
                "product_name": product_name,
                "meat_type": meat_type,
                "universal_extracted_payload": parsed_dict
            }
            return pred_kie, {"vlm_extracted": 1.0, "graph_verified": 1.0, "kg_total_cost_ms": total_kg_process_ms}, analysis_report

        except Exception as e:
            print(f"❌ [同步 VLM + 图谱联合验证失败] 异常原因: {str(e)}")
            return {"错误": f"分布式混合验证引擎挂起: {str(e)}"}, {}, []

    elif doc_type == "物流记录单":
        pred_kie["单据编号"] = ""
        pred_kie["发货日期"] = ""
        m_no = re.search(r"单据编号[：]?(\d{6,20})", norm_pred)
        if m_no: pred_kie["单据编号"] = m_no.group(1)
        m_d = re.search(r"发货日期[：]?(\d{4}-\d{2}-\d{2})", norm_pred)
        if m_d: pred_kie["发货日期"] = m_d.group(1)

        items = []
        if parsed_boxes:
            parsed_boxes = sorted(parsed_boxes, key=lambda x: x['y_min'])
            rows = []
            for box in parsed_boxes:
                assigned = False
                for row in rows:
                    center_y = np.mean([(b['y_min'] + b['y_max']) / 2 for b in row])
                    if abs((box['y_min'] + box['y_max']) / 2 - center_y) < 15:
                        row.append(box)
                        assigned = True
                        break
                if not assigned: rows.append([box])
            for row in rows:
                row.sort(key=lambda x: x['x_min'])
                texts = [b['text'].strip() for b in row]
                code, name = None, None
                for idx, txt in enumerate(texts):
                    txt_clean = txt.replace(" ", "")
                    if re.fullmatch(r"\d{10,14}", txt_clean):
                        code = txt_clean
                        for next_txt in texts[idx + 1:]:
                            if re.search(r"[\u4e00-\u9fa5]{2,}", next_txt):
                                name = next_txt
                                break
                        break
                if code: items.append({"商品编码": code, "商品名称": name or ""})

        for idx, item in enumerate(items, start=1):
            pred_kie[f"商品编码_{idx}"] = item["商品编码"]
            pred_kie[f"商品名称_{idx}"] = item["商品名称"]

        plate_pattern = re.compile(
            r'([京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][A-Z0-9]{5,6})')
        matches = plate_pattern.findall(norm_pred)
        pred_kie["车牌号"] = matches[0] if matches else ""
        for k, v in pred_kie.items(): confidence_map[k] = 0.9
        return pred_kie, confidence_map, []

    elif doc_type == "发票":
        np_str = norm_pred.replace("￥", "¥")
        m_inv_no = re.search(r"发票号码[：]?(\d{20})", np_str)
        pred_kie["发票号码"] = m_inv_no.group(1) if m_inv_no else ""
        m_inv_date = re.search(r"开票日期[：]?(\d{4}年\d{1,2}月\d{1,2}日)", np_str)
        pred_kie["开票日期"] = m_inv_date.group(1) if m_inv_date else ""
        pred_kie["购买方名称"] = "上海理工大学" if "上海理工大学" in np_str else ""
        m_amount = re.search(r"小写[）)]?¥?(\d+\.\d{2})", np_str)
        pred_kie["小写金额"] = m_amount.group(1) if m_amount else ""
        for k, v in pred_kie.items(): confidence_map[k] = round(fetch_ocr_score(v), 4) if v else 0.0
        return pred_kie, confidence_map, []
    elif doc_type == "出口报关单":
        # ==========================================================
        # 出口报关单：优先使用 Qwen-VL 按报关单版式进行全字段结构化，
        # 若模型不可用或调用失败，则使用 OCR 文本进行本地兜底提取。
        # ==========================================================
        customs_text = str(pred_str or "").strip()
        customs_payload = {
            "document_info": {
                "document_type": "出口报关单",
                "customs_declaration_number": "",
                "unified_number": "",
                "domestic_shipper": "",
                "overseas_consignee": "",
                "domestic_production_sales_unit": "",
                "contract_number": "",
                "supervision_mode": "",
                "exemption_nature": "",
                "trade_country_region": "",
                "destination_country_region": "",
                "port_of_destination": "",
                "port_of_departure": "",
                "packaging_type": "",
                "package_count": "",
                "gross_weight_kg": "",
                "net_weight_kg": "",
                "transaction_method": "",
                "freight": "",
                "insurance": "",
                "miscellaneous_charges": "",
                "attached_documents": "",
                "marks_and_remarks": ""
            },
            "goods_items": [],
            "raw_ocr_text": customs_text
        }

        # 本地 OCR 兜底：只按明确字段标签提取，不凭空推断字段值。
        local_field_patterns = {
            "customs_declaration_number": [r"海关编号", r"报关单号", r"报关单编号"],
            "unified_number": [r"统一编号"],
            "domestic_shipper": [r"境内发货人", r"发货人"],
            "overseas_consignee": [r"境外收货人", r"收货人"],
            "domestic_production_sales_unit": [r"生产销售单位", r"生产经营单位"],
            "contract_number": [r"合同协议号", r"合同号"],
            "supervision_mode": [r"监管方式"],
            "exemption_nature": [r"征免性质"],
            "trade_country_region": [r"贸易国\s*\(?地区\)?", r"贸易国"],
            "destination_country_region": [r"运抵国\s*\(?地区\)?", r"运抵国", r"最终目的国"],
            "port_of_destination": [r"指运港"],
            "port_of_departure": [r"离境口岸"],
            "packaging_type": [r"包装种类"],
            "package_count": [r"件数"],
            "gross_weight_kg": [r"毛重(?:\s*\(?千克\)?)?"],
            "net_weight_kg": [r"净重(?:\s*\(?千克\)?)?"],
            "transaction_method": [r"成交方式"],
            "freight": [r"运费"],
            "insurance": [r"保费"],
            "miscellaneous_charges": [r"杂费"],
            "attached_documents": [r"随附单证"],
            "marks_and_remarks": [r"标记唛码及备注", r"备注"]
        }
        flat_text = re.sub(r"[\t\r]+", " ", customs_text)
        flat_text = re.sub(r"[ ]{2,}", " ", flat_text)
        all_labels = sorted(
            {p for patterns in local_field_patterns.values() for p in patterns},
            key=len, reverse=True
        )
        next_label_pattern = "|".join("(?:" + p + ")" for p in all_labels)
        for field_name, patterns in local_field_patterns.items():
            for label_pattern in patterns:
                match = re.search(
                    r"(?:^|[\n\s])(?:" + label_pattern + r")\s*[：:]?\s*([^\n]{1,100}?)"
                    r"(?=\s*(?:" + next_label_pattern + r")\s*[：:]?|$)",
                    flat_text,
                    flags=re.IGNORECASE
                )
                if match:
                    value = re.sub(r"^[：:\s]+|[：:\s]+$", "", match.group(1)).strip()
                    if value:
                        customs_payload["document_info"][field_name] = value
                        break

        # Qwen-VL 读取原始单据版式，重点提取报关单表头及商品明细。
        if client is not None and image_path and os.path.exists(image_path):
            try:
                with open(image_path, "rb") as img_file:
                    customs_img_base64 = base64.b64encode(img_file.read()).decode("utf-8")

                customs_prompt = """
你是专业的中国海关出口报关单信息结构化提取系统。请直接阅读图片，完整提取出口报关单中的表头信息和所有商品明细。
要求：
1. 只提取图片中真实出现的内容，不得猜测、补全或编造；无法辨认或未出现的字段填写空字符串。
2. 商品明细必须逐项提取，不能合并、遗漏或去重；多个商品必须按原顺序保留为数组。
3. 数字、日期、币制、数量单位、商品编码应尽量按原文保留；不要把商品编码与项号混淆。
4. 输出必须是合法 JSON，不要 Markdown，不要解释。
JSON结构：
{
  "document_info": {
    "document_type": "出口报关单",
    "customs_declaration_number": "海关编号/报关单号",
    "unified_number": "统一编号",
    "domestic_shipper": "境内发货人",
    "overseas_consignee": "境外收货人",
    "domestic_production_sales_unit": "生产销售单位",
    "contract_number": "合同协议号",
    "supervision_mode": "监管方式",
    "exemption_nature": "征免性质",
    "trade_country_region": "贸易国（地区）",
    "destination_country_region": "运抵国（地区）",
    "port_of_destination": "指运港",
    "port_of_departure": "离境口岸",
    "packaging_type": "包装种类",
    "package_count": "件数",
    "gross_weight_kg": "毛重（千克）",
    "net_weight_kg": "净重（千克）",
    "transaction_method": "成交方式",
    "freight": "运费",
    "insurance": "保费",
    "miscellaneous_charges": "杂费",
    "attached_documents": "随附单证",
    "marks_and_remarks": "标记唛码及备注"
  },
  "goods_items": [
    {
      "item_number": "项号",
      "commodity_code": "商品编号",
      "commodity_name": "商品名称",
      "specification_model": "规格型号",
      "quantity_and_unit": "数量及单位（按原单据顺序完整保留）",
      "unit_price": "单价",
      "total_price": "总价",
      "currency": "币制",
      "country_of_origin": "原产国（地区）",
      "destination_country_region": "最终目的国（地区）",
      "domestic_source_region": "境内货源地",
      "tax_exemption": "征免"
    }
  ],
  "raw_ocr_text": ""
}
"""
                customs_response = client.chat.completions.create(
                    model="qwen3-vl-plus",
                    max_tokens=6000,
                    response_format={"type": "json_object"},
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": customs_prompt},
                            {"type": "image_url", "image_url": {
                                "url": f"data:image/jpeg;base64,{customs_img_base64}"
                            }}
                        ]
                    }],
                    temperature=0.01
                )
                customs_raw = customs_response.choices[0].message.content.strip()
                customs_clean = re.sub(r"^```json\s*|```$", "", customs_raw, flags=re.IGNORECASE).strip()
                model_payload = json.loads(customs_clean)
                if isinstance(model_payload, dict):
                    model_info = model_payload.get("document_info", {})
                    if isinstance(model_info, dict):
                        # 模型有值时采用模型提取结果；模型空值时保留本地 OCR 兜底值。
                        for key in customs_payload["document_info"]:
                            if key == "document_type":
                                continue
                            model_value = model_info.get(key)
                            if model_value not in (None, "", [], {}):
                                customs_payload["document_info"][key] = model_value
                    model_items = model_payload.get("goods_items", [])
                    if isinstance(model_items, list):
                        customs_payload["goods_items"] = [
                            item for item in model_items if isinstance(item, dict)
                        ]
                    if model_payload.get("raw_ocr_text"):
                        customs_payload["raw_ocr_text"] = model_payload["raw_ocr_text"]
                print("✅ [出口报关单] Qwen-VL 结构化提取完成。")
            except Exception as customs_model_error:
                print(f"⚠️ [出口报关单] 大模型提取失败，已使用本地 OCR 兜底：{customs_model_error}")
        else:
            print("ℹ️ [出口报关单] 未提供可用图片或大模型客户端，使用本地 OCR 文本提取。")

        # confidence_map 与 pred_kie 使用现有前端约定的键值结构。
        pred_kie = {
            "document_type": "出口报关单",
            "universal_extracted_payload": customs_payload
        }
        for field_name, field_value in customs_payload["document_info"].items():
            confidence_map[field_name] = round(fetch_ocr_score(str(field_value)), 4) if field_value else 0.0
        confidence_map["goods_items"] = 0.9 if customs_payload["goods_items"] else 0.0
        confidence_map["raw_ocr_text"] = 1.0 if customs_text else 0.0
        return pred_kie, confidence_map, []

    else:
        pred_kie["提示"] = "非受控资产，本地规整文本就绪"
        confidence_map["提示"] = 1.0
        return pred_kie, confidence_map, []


def seal_current_batch():
    global current_batch_id, batch_records, batch_doc_types, web_status
    if not current_batch_id: return
    index_path = os.path.join(BATCH_INDEX_DIR, f"{current_batch_id}.json")
    try:
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(batch_records, f, ensure_ascii=False, indent=2)
        print(f"🎉 [状态机触发] 核心追溯单据链已齐备，批次 {current_batch_id} 已落盘封存！")
    except Exception as e:
        print(f"❌ 封存当前批次流水账本挂起: {str(e)}")

    current_batch_id = None
    batch_records = []
    batch_doc_types = set()
    web_status["latest_type"] = "🎉 当前批次核心追溯单据链全数收齐，已触发自动封存归档！"


def anchors_payload_to_blockchain(business_payload, filename):
    try:
        core_data = {
            "filename": filename,
            "timestamp": datetime.datetime.now().isoformat(),
            "business_data": business_payload.get("business_data", {}),
            "stamp_audit": business_payload.get("stamp_audit", {})
        }
        logger_url = f"{BLOCKCHAIN_SERVICE_URL}/api/record_hash"
        headers = {'Content-Type': 'application/json'}

        print(f"⛓️  [分布式账本存证] 正在将凭证 {filename} 的结构化资产哈希锚定至联盟链...")
        response = requests.post(logger_url, headers=headers, data=json.dumps(core_data), timeout=5)

        if response.status_code == 200:
            res_json = response.json()
            if res_json.get("success"):
                tx_receipt = res_json.get("transaction_receipt", {})
                tx_hash = tx_receipt.get("transactionHash", "0x00000000000000000000")
                data_hash = res_json.get("hash")
                print(f"✅ [上链成功] 链上存证哈希: {data_hash} | 交易区块哈希: {tx_hash}")
                return {
                    "chain_status": "ANCHORED",
                    "data_hash": data_hash,
                    "transaction_hash": tx_hash
                }

        print(f"⚠️ [上链警告] 中间件返回异常响应: {response.text}")
        return {"chain_status": "FAILED_RESPONSE", "data_hash": None, "transaction_hash": None}
    except Exception as e:
        print(f"❌ [区块链存证异常] 远程网络共识挂起: {str(e)}")
        return {"chain_status": "NETWORK_EXCEPTION", "data_hash": None, "transaction_hash": None}


# ==============================================================
# 5.1 FoodCertify 严重违规企业微信预警模块
# ==============================================================
def is_serious_violation(conclusion):
    """仅识别严重违规或明确不合格，不触发合格、临界合格等结论。"""
    conclusion = str(conclusion or "").strip()
    return ("严重违规" in conclusion) or ("不合格" in conclusion)


def build_violation_alert_message(
    report_number, product_name, item_name, test_value, standard_limit
):
    """按 FoodCertify 预警格式生成 UTF-8 Markdown 消息。"""
    result_text = str(test_value or "检测结果异常").strip()
    standard_text = str(standard_limit or "").strip()

    if standard_text:
        result_line = (
            f"- 检测结果：{result_text}（超出标准限值；"
            f"标准限值：{standard_text}）"
        )
    else:
        result_line = f"- 检测结果：{result_text}（超出标准限值）"

    return (
        "## <font color=\"warning\">严重违规</font>\n\n"
        "**FoodCertify 严重违规预警**\n\n"
        f"- 报告编号：{report_number}\n"
        f"- 产品名称：{product_name}\n"
        f"- 检测项目：{item_name}\n"
        f"{result_line}\n"
        "- 审核结论：严重违规\n\n"
        "请相关质检人员及时处理。"
    )


def send_wecom_markdown_message(content):
    """通过企业微信群机器人发送 Markdown，显式使用 UTF-8 编码。"""
    if not WECOM_WEBHOOK:
        logging.warning(
            "[FoodCertify预警] 未配置 WECOM_WEBHOOK，跳过消息发送。"
        )
        return False

    payload = {
        "msgtype": "markdown",
        "markdown": {"content": content}
    }

    try:
        request_body = json.dumps(
            payload, ensure_ascii=False
        ).encode("utf-8")

        response = requests.post(
            WECOM_WEBHOOK,
            data=request_body,
            headers={
                "Content-Type": "application/json; charset=utf-8"
            },
            timeout=WECOM_REQUEST_TIMEOUT
        )
        response.raise_for_status()
        result = response.json()

        if result.get("errcode") == 0:
            logging.info("[FoodCertify预警] 企业微信群消息发送成功。")
            return True

        logging.error(
            "[FoodCertify预警] 企业微信接口返回错误：%s", result
        )
        return False

    except requests.RequestException:
        logging.exception("[FoodCertify预警] 企业微信消息发送失败。")
        return False
    except ValueError:
        logging.exception("[FoodCertify预警] 企业微信响应不是有效 JSON。")
        return False


def send_foodcertify_violation_alerts(
    analysis_report, structured_data, filename
):
    """
    使用 local_regex_extract_core() 的真实数据结构：
    structured_data.product_name
    structured_data.universal_extracted_payload.document_info.document_number
    analysis_report[*].item_name/value/kg_standard/conclusion

    每个严重违规或不合格项目发送一条群消息。
    """
    if not isinstance(analysis_report, list) or not analysis_report:
        return 0

    if not isinstance(structured_data, dict):
        structured_data = {}

    product_name = str(
        structured_data.get("product_name") or "未知产品"
    ).strip()

    report_number = ""
    universal_payload = structured_data.get(
        "universal_extracted_payload", {}
    )
    if isinstance(universal_payload, dict):
        document_info = universal_payload.get("document_info", {})
        if isinstance(document_info, dict):
            report_number = str(
                document_info.get("document_number") or ""
            ).strip()

    # 未提取到报告编号时，使用文件名作为追溯编号，不虚构编号。
    if not report_number:
        report_number = os.path.splitext(
            os.path.basename(filename or "未知文件")
        )[0]

    sent_count = 0

    for item in analysis_report:
        if not isinstance(item, dict):
            continue

        if not is_serious_violation(item.get("conclusion", "")):
            continue

        item_name = str(
            item.get("item_name") or "未知检测项目"
        ).strip()

        # item_name 可能为“原始项目 -> [图谱匹配项目]”，展示原始项目名。
        if " -> [" in item_name:
            item_name = item_name.split(" -> [", 1)[0].strip()

        test_value = str(
            item.get("value") or "检测结果异常"
        ).strip()
        standard_limit = str(
            item.get("kg_standard") or ""
        ).strip()

        message = build_violation_alert_message(
            report_number=report_number,
            product_name=product_name,
            item_name=item_name,
            test_value=test_value,
            standard_limit=standard_limit
        )

        if send_wecom_markdown_message(message):
            sent_count += 1

    return sent_count


# ==============================================================
# 5. 🎯 自动化管线工作单元
# ==============================================================
def pipeline_processing_worker(image_path, filename, upstream_times=None):
    global current_batch_id, batch_records, batch_doc_types, web_status, total_count

    if not os.path.exists(image_path):
        return {"status": "error", "msg": "文件不存在", "pc_process_cost_ms": 0}

    img_raw = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_raw is None:
        return {"status": "error", "msg": "图片矩阵解析失败", "pc_process_cost_ms": 0}

    t_pc_pure_start = time.perf_counter()
    img_processed_base = img_raw.copy()

    # === 1. 独立计时：OCR 文本检测与识别 ===
    t_ocr_start = time.perf_counter()
    rearranged_text, parsed_boxes, img_oriented = local_advanced_ocr_pipeline_core(img_processed_base)
    t_ocr_ms = (time.perf_counter() - t_ocr_start) * 1000
    doc_type = classify_document_type(rearranged_text)

    # === 2. 独立计时：YOLO 印章推理检测 ===
    t_yolo_start = time.perf_counter()
    stamp_audit = detect_stamps_workflow_core(img_oriented)
    t_yolo_ms = (time.perf_counter() - t_yolo_start) * 1000

    structured_data, KIE_confidences, analysis_report = local_regex_extract_core(
        rearranged_text, doc_type, parsed_boxes, image_path=image_path
    )
    kg_cost_ms = KIE_confidences.get("kg_total_cost_ms", 0.0)

    if not stamp_audit["has_stamp"] or doc_type == "其他":
        reason = "缺失物理有效公章" if not stamp_audit["has_stamp"] else "属于非受控‘其他’类单据"
        print(f"⚠️ [端侧风控拦截] 凭证 {filename} 触发熔断。原因：{reason}。")

        t_pc_pure_err_ms = (time.perf_counter() - t_pc_pure_start) * 1000
        up = upstream_times or {"photo_time": 0.0, "receive_save_time": 0.0}
        photo_time = up.get("photo_time", 0.0)
        save_time = up.get("receive_save_time", 0.0)

        # 宏观全链路总延迟 = 各个独立数值直接相加
        total_macro_latency = photo_time + t_ocr_ms + t_yolo_ms + kg_cost_ms

        time_costs = {
            "raspberry_photo_time": f"{photo_time:.2f} ms",
            "ocr_detection_recognition_time": f"{t_ocr_ms:.2f} ms",
            "yolo_stamp_inference_time": f"{t_yolo_ms:.2f} ms",
            "knowledge_graph_time": f"{kg_cost_ms:.2f} ms",
            "archive_system_time": "0.00 ms (触发拦截)",
            "total_pipeline_latency": f"{total_macro_latency:.2f} ms"
        }

        with data_lock:
            web_status.update({
                "status": "invalid", "latest_filename": filename,
                "latest_type": f"【风控拦截】{doc_type}", "latest_text": f"🚨 拦截警报：{reason}",
                "latest_json": {
                    "status": "invalid", "msg": f"【风控警报】触发拦截：{reason}",
                    "doc_type": doc_type, "stamp_audit": stamp_audit, "time_costs": time_costs
                },
                "report": [],
                "batch_id": current_batch_id if current_batch_id else "无活跃批次",
                "last_update": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "img_url": f"/output_image/{doc_type}/{filename}", "raw_path": image_path, "total_count": total_count,
                "data_source": "🛰️ 本地捕捉终端 (已拦截)", "time_costs": time_costs
            })

        return {
            "status": "invalid", "msg": f"【风控警报】触发拦截：{reason}",
            "doc_type": doc_type, "stamp_audit": stamp_audit,
            "pc_process_cost_ms": t_pc_pure_err_ms
        }

    t_archive_start = time.perf_counter()
    img_final_archive = img_raw

    with data_lock:
        if current_batch_id is None:
            current_batch_id = f"BATCH_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

        new_name = f"{current_batch_id}_{filename}"
        target_path = os.path.join(OUTPUT_ROOT, doc_type, new_name)

        _, img_encoded = cv2.imencode('.jpg', img_final_archive, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        with open(target_path, "wb") as f:
            f.write(img_encoded)

        target_json_path = os.path.splitext(target_path)[0] + ".json"

        up = upstream_times or {"photo_time": 0.0, "receive_save_time": 0.0}
        photo_time = up.get("photo_time", 0.0)
        save_time = up.get("receive_save_time", 0.0)
        
        t_archive_ms = (time.perf_counter() - t_archive_start) * 1000
        t_pc_pure_total_ms = (time.perf_counter() - t_pc_pure_start) * 1000 + save_time

        # 宏观全链路总延迟 = 各个独立数值直接相加
        total_macro_latency = photo_time + t_ocr_ms + t_yolo_ms + kg_cost_ms + t_archive_ms

        time_costs = {
            "raspberry_photo_time": f"{photo_time:.2f} ms",
            "ocr_detection_recognition_time": f"{t_ocr_ms:.2f} ms",
            "yolo_stamp_inference_time": f"{t_yolo_ms:.2f} ms",
            "knowledge_graph_time": f"{kg_cost_ms:.2f} ms",
            "archive_system_time": f"{t_archive_ms:.2f} ms",
            "total_pipeline_latency": f"{total_macro_latency:.2f} ms"
        }

        base_payload = {
            "business_data": structured_data,
            "kie_confidences": KIE_confidences,
            "stamp_audit": stamp_audit,
            "time_costs": time_costs
        }

        blockchain_proof = anchors_payload_to_blockchain(base_payload, filename)

        final_payload = {
            "blockchain_proof": blockchain_proof,
            **base_payload
        }

        with open(target_json_path, "w", encoding="utf-8") as f:
            json.dump(final_payload, f, ensure_ascii=False, indent=2)

        record_node = {
            "batch_id": current_batch_id, "doc_type": doc_type, "file": target_path,
            "time": datetime.datetime.now().isoformat(), "stamp_audit": stamp_audit,
            "structured_data": final_payload,
            "report": analysis_report
        }

        batch_records.append(record_node)
        batch_doc_types.add(doc_type)
        total_count += 1

        web_status.update({
            "status": "success",
            "latest_type": f"{doc_type}",
            "latest_text": rearranged_text if rearranged_text else "未解析出可视文本内容",
            "latest_json": final_payload,
            "report": analysis_report,
            "batch_id": current_batch_id,
            "collected": list(batch_doc_types),
            "last_update": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "img_url": f"/output_image/{doc_type}/{new_name}",
            "raw_path": target_json_path,
            "total_count": total_count,
            "data_source": "🛰️ 本地捕捉终端 (已通过联盟链存证)",
            "time_costs": time_costs
        })

        if REQUIRED_DOC_TYPES.issubset(batch_doc_types):
            seal_current_batch()

    # ==========================================================
    # FoodCertify 严重违规预警
    # 仅食品检验检测报告单触发，且必须存在严重违规/不合格项目。
    # 在 data_lock 外启动后台线程，避免网络请求阻塞审核流程。
    # 出口报关单等其他单据不会触发。
    # ==========================================================
    if doc_type == "食品检验检测报告单" and analysis_report:
        has_serious_violation = any(
            isinstance(item, dict)
            and is_serious_violation(item.get("conclusion", ""))
            for item in analysis_report
        )

        if has_serious_violation:
            threading.Thread(
                target=send_foodcertify_violation_alerts,
                kwargs={
                    "analysis_report": analysis_report,
                    "structured_data": structured_data,
                    "filename": filename
                },
                daemon=True,
                name="FoodCertify-WeCom-Alert"
            ).start()

    return {
        "status": "success", "doc_type": doc_type, "structured_data": final_payload,
        "report": analysis_report,
        "pc_process_cost_ms": t_pc_pure_total_ms,
        "archive_info": f"资产已落盘并成功上链锚定。归档至 output/{doc_type}/ 目录"
    }


# ==============================================================
# 6. 网络交互端点与控制面板路由
# ==============================================================
def _check_upload_api_auth():
    """可选 API Token 校验；未配置 UPLOAD_API_TOKEN 时兼容局域网联调。"""
    if not UPLOAD_API_TOKEN:
        return None
    supplied = request.headers.get("X-API-Token", "").strip()
    if supplied != UPLOAD_API_TOKEN:
        return jsonify({"status": "error", "msg": "API Token 缺失或不正确"}), 401
    return None


def _time_value_ms(value):
    """从形如 '123.45 ms' 或数值的字段中提取毫秒数。"""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return max(0.0, float(match.group(0))) if match else 0.0


@app.route('/upload', methods=['POST'])
def upload_and_process_image():
    """接收 Windows 上传图片，并调用原有 FoodCertify 完整审核流水线。"""
    auth_error = _check_upload_api_auth()
    if auth_error:
        return auth_error

    request_start = time.perf_counter()
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"status": "error", "msg": "缺少上传文件，请使用 multipart 字段名 file"}), 400

    original_filename = os.path.basename(uploaded.filename.replace("\\", "/"))
    safe_name = secure_filename(original_filename)
    if not safe_name:
        safe_name = "uploaded_image.jpg"

    allowed_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in allowed_ext:
        return jsonify({"status": "error", "msg": f"不支持的图片格式: {ext or '无扩展名'}"}), 400

    try:
        photo_time_ms = float(request.headers.get("X-Photo-Time", "0") or 0)
        if photo_time_ms < 0:
            raise ValueError("拍照耗时不能为负数")
    except (TypeError, ValueError):
        return jsonify({"status": "error", "msg": "X-Photo-Time 必须是非负数字（毫秒）"}), 400

    # 使用唯一文件名，避免同名上传覆盖；审核完成后删除临时副本。
    unique_name = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{safe_name}"
    temp_path = os.path.join(UPLOAD_TEMP_DIR, unique_name)

    try:
        uploaded.save(temp_path)
        receive_save_ms = (time.perf_counter() - request_start) * 1000
        if not os.path.isfile(temp_path) or os.path.getsize(temp_path) <= 0:
            return jsonify({"status": "error", "msg": "上传文件为空或保存失败"}), 400

        # 同时兼容摄像头自动采集：所有输入都进入同一个 pipeline_processing_worker。
        upstream_times = {
            "photo_time": photo_time_ms,
            "receive_save_time": receive_save_ms,
        }
        print(
            f"\n[HTTP图片上传] 收到 {original_filename}，"
            f"文件大小 {os.path.getsize(temp_path)} bytes；"
            f"拍照耗时 {photo_time_ms:.2f} ms；服务器接收/保存耗时 {receive_save_ms:.2f} ms"
        )

        t_pipeline_start = time.perf_counter()
        with PIPELINE_LOCK:
            pipeline_result = pipeline_processing_worker(
                image_path=temp_path,
                filename=safe_name,
                upstream_times=upstream_times
            )
        server_processing_ms = (time.perf_counter() - t_pipeline_start) * 1000

        # worker 将完整结构化结果写入 web_status；这里取出本次审核快照返回给 Windows。
        with data_lock:
            status_snapshot = dict(web_status)
            report_snapshot = list(web_status.get("report") or [])
            latest_json_snapshot = web_status.get("latest_json")
            time_costs_snapshot = dict(web_status.get("time_costs") or {})

        response_payload = {
            "status": pipeline_result.get("status", status_snapshot.get("status", "unknown")),
            "filename": safe_name,
            "doc_type": pipeline_result.get("doc_type", status_snapshot.get("latest_type")),
            "pipeline_result": pipeline_result,
            "latest_json": latest_json_snapshot,
            "report": report_snapshot,
            "time_costs": time_costs_snapshot,
            "batch_id": status_snapshot.get("batch_id"),
            "web_status": status_snapshot,
            "server_receive_save_time_ms": round(receive_save_ms, 2),
            "server_processing_time_ms": round(server_processing_ms, 2),
        }

        http_status = 200 if response_payload["status"] in ("success", "invalid") else 500
        return jsonify(response_payload), http_status

    except Exception as exc:
        logging.exception("[HTTP图片审核失败] %s", exc)
        return jsonify({"status": "error", "msg": f"图片审核流水线执行异常: {str(exc)}"}), 500
    finally:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError as cleanup_error:
            logging.warning("临时上传文件清理失败 %s: %s", temp_path, cleanup_error)


@app.route('/update_network_cost', methods=['POST'])
def update_network_cost():
    """接收 Windows 端测得的网络耗时，并回写当前看板的全链路时延。"""
    auth_error = _check_upload_api_auth()
    if auth_error:
        return auth_error

    payload = request.get_json(silent=True) or {}
    try:
        network_time_ms = float(payload.get("network_time_ms", 0))
        if network_time_ms < 0:
            raise ValueError("网络耗时不能为负数")
    except (TypeError, ValueError):
        return jsonify({"status": "error", "msg": "network_time_ms 必须是非负数字（毫秒）"}), 400

    with data_lock:
        costs = dict(web_status.get("time_costs") or {})
        costs["network_transmission_time"] = f"{network_time_ms:.2f} ms"

        # 总时延按实际分项相加，避免使用 Windows 端不完整的估算值覆盖后端流水线耗时。
        total_ms = (
            _time_value_ms(costs.get("raspberry_photo_time"))
            + _time_value_ms(costs.get("ocr_detection_recognition_time"))
            + _time_value_ms(costs.get("yolo_stamp_inference_time"))
            + _time_value_ms(costs.get("knowledge_graph_time"))
            + _time_value_ms(costs.get("archive_system_time"))
        )
        costs["total_pipeline_latency"] = f"{total_ms:.2f} ms"
        web_status["time_costs"] = costs

        latest_json = web_status.get("latest_json")
        if isinstance(latest_json, dict):
            latest_json["time_costs"] = costs
            structured_data = latest_json.get("structured_data")
            if isinstance(structured_data, dict):
                structured_data["time_costs"] = costs
            web_status["latest_json"] = latest_json

    print(
        f"[网络时延同步] 网络传输 {network_time_ms:.2f} ms；"
        f"更新后全链路总时延 {total_ms:.2f} ms"
    )
    return jsonify({
        "status": "success",
        "network_time_ms": round(network_time_ms, 2),
        "total_pipeline_latency_ms": round(total_ms, 2),
        "time_costs": costs,
    })


@app.route('/')
def index():
    if 'logged_in' in session:
        session.pop('logged_in', None)
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session['logged_in'] = True
            return render_template('index.html')
        else:
            error = "用户名或密码错误，请重新输入！"

    return render_template('login.html', error=error)


@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    return redirect(url_for('login'))


@app.route('/status')
def pull_realtime_status():
    return jsonify(web_status)


@app.route('/batch_query/<batch_id>', methods=['GET'])
def query_batch_assets(batch_id):
    if not batch_id or batch_id == "无活跃批次":
        return jsonify({"status": "error", "msg": "当前无有效活跃批次号，无法追溯"}), 400

    target_key = batch_id.strip()
    assets_list = []
    hit_source = "Disk Ledger"

    try:
        all_json_files = [f for f in os.listdir(BATCH_INDEX_DIR) if f.endswith('.json')]
        matched_jsons = []
        for json_file in all_json_files:
            pure_file_batch_id = os.path.splitext(json_file)[0]
            if target_key == pure_file_batch_id or target_key in pure_file_batch_id:
                matched_jsons.append(json_file)

        for matched_json in matched_jsons:
            full_json_path = os.path.join(BATCH_INDEX_DIR, matched_json)
            with open(full_json_path, "r", encoding="utf-8") as f:
                records = json.load(f)
                for r in records:
                    fname = os.path.basename(r["file"])
                    assets_list.append({
                        "doc_type": r["doc_type"], "filename": fname,
                        "img_url": f"/output_image/{r['doc_type']}/{fname}"
                    })
    except Exception as e:
        print(f"❌ 检索落盘历史账本发生异常: {str(e)}")

    with data_lock:
        for r in batch_records:
            mem_batch_id = r.get("batch_id", "")
            if target_key == mem_batch_id or target_key in mem_batch_id:
                fname = os.path.basename(r["file"])
                is_duplicate = any(item['filename'] == fname for item in assets_list)
                if not is_duplicate:
                    if not assets_list:
                        hit_source = "Memory Buffer"
                    else:
                        hit_source = "Disk & Memory Hybrid"
                    assets_list.append({
                        "doc_type": r["doc_type"], "filename": fname,
                        "img_url": f"/output_image/{r['doc_type']}/{fname}"
                    })

    if assets_list:
        assets_list.sort(key=lambda x: x["doc_type"])
        return jsonify({"status": "success", "batch_id": batch_id, "data": assets_list, "source": hit_source})

    return jsonify(
        {"status": "error", "msg": f"❌ 未在系统落盘文件及运行内存中检索到包含 '{target_key}' 的单据资产。"}), 404


@app.route('/output_image/<doc_type>/<filename>')
def serve_output_images(doc_type, filename):
    target_dir = os.path.join(OUTPUT_ROOT, doc_type)
    return send_from_directory(target_dir, filename)


log = logging.getLogger('werkzeug')
log.setLevel(logging.WARNING)


# ==============================================================
# 7. 区块链中间件后台子线程挂载
# ==============================================================
def start_blockchain_service_thread():
    """ 自动在后台线程中启动区块链中间件服务 (Port 8888) """
    try:
        bc_path = os.path.join(BUNDLE_DIR, "blockchain_service.py")
        if os.path.exists(bc_path):
            print("⛓️  正在拉起区块链中间件服务 (Port 8888)...")
            spec = importlib.util.spec_from_file_location("blockchain_service", bc_path)
            bc_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(bc_module)
            threading.Thread(
                target=bc_module.app.run,
                kwargs={"host": "0.0.0.0", "port": 8888, "debug": False, "use_reloader": False},
                daemon=True
            ).start()
            print("✅ 区块链中间件服务后台启动成功！")
        else:
            print(f"⚠️ 未在资源路径找到区块链脚本: {bc_path}")
    except Exception as e:
        print(f"❌ 启动区块链服务失败: {str(e)}")

# ==============================================================
# 8. 海康 UVC 摄像头自动采集模块（与本地 AI 审核流水线直连）
# ==============================================================
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS_INTERVAL = 30

# 保留原采集程序的本地图片暂存目录；审核通过/拦截结果由原流水线管理
CAPTURE_SAVE_DIR = "/home/pi/Desktop/zhaopian"
os.makedirs(CAPTURE_SAVE_DIR, exist_ok=True)

# 运动检测参数
ENTER_THRESHOLD = 15000
STABLE_THRESHOLD = 3000
STABLE_FRAMES = 15
MIN_INTERVAL = 5

last_frame_gray = None
stable_count = 0
capture_state = "idle"
last_shot_time = 0.0

cap = None
root = None
preview_label = None
camera_running = False


def detect_paper_hough(frame_bgr):
    """基于霍夫直线和轮廓面积的单据存在性过滤。"""
    h, w = frame_bgr.shape[:2]
    frame_area = h * w

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 130)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=50,
        minLineLength=80, maxLineGap=30
    )
    horizontals, verticals = [], []

    if lines is not None:
        for line in lines:
            coords = np.asarray(line).reshape(-1)
            if coords.size < 4:
                continue
            x1, y1, x2, y2 = map(int, coords[:4])
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 25 or angle > 155:
                horizontals.append((x1, y1, x2, y2))
            elif 65 < angle < 115:
                verticals.append((x1, y1, x2, y2))

    if len(horizontals) < 2 or len(verticals) < 2:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            max_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(max_contour) >= frame_area * 0.15:
                return True

    if len(horizontals) >= 2 and len(verticals) >= 2:
        xs, ys = [], []
        for x1, y1, x2, y2 in horizontals + verticals:
            xs.extend([x1, x2])
            ys.extend([y1, y2])
        rect_area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        return rect_area >= frame_area * 0.15

    return False


def local_process_task(image_path, filename, detect_cost_ms, save_cost_ms):
    """
    抓拍线程直接调用既有 FoodCertify 流水线。
    本地直接调用审核流水线，不经过 HTTP 图片上传，因此不统计无线网传输耗时。
    """
    print(
        f"[本地审核启动] {image_path} "
        f"(单据检测: {detect_cost_ms:.2f} ms)"
    )

    upstream_times = {
        "photo_time": float(detect_cost_ms),
        "receive_save_time": float(save_cost_ms),
    }

    try:
        with PIPELINE_LOCK:
            result = pipeline_processing_worker(
                image_path=image_path,
                filename=filename,
                upstream_times=upstream_times
            )
        print(f"[本地审核完成] {filename}: {result.get('status', 'unknown')}")
    except Exception as exc:
        logging.exception("[本地审核异常] %s", exc)


def auto_capture(frame_bgr):
    """运动进入、画面稳定、单据边缘确认后自动抓拍。"""
    global last_frame_gray, capture_state, stable_count, last_shot_time

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (19, 19), 0)

    if last_frame_gray is None:
        last_frame_gray = gray
        return

    frame_diff = cv2.absdiff(last_frame_gray, gray)
    thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)[1]
    diff_score = cv2.countNonZero(thresh)
    last_frame_gray = gray

    current_time = time.time()

    if capture_state == "idle":
        if diff_score > ENTER_THRESHOLD:
            capture_state = "entering"
            stable_count = 0
        return

    if capture_state == "entering":
        if diff_score < ENTER_THRESHOLD * 0.5:
            capture_state = "waiting_stable"
            stable_count = 0
        return

    if capture_state == "waiting_stable":
        if diff_score < STABLE_THRESHOLD:
            stable_count += 1
        else:
            stable_count = 0

        if (
            stable_count >= STABLE_FRAMES
            and (current_time - last_shot_time) >= MIN_INTERVAL
        ):
            t_detect_start = time.perf_counter()
            is_paper_present = detect_paper_hough(frame_bgr)
            detect_cost_ms = (
                time.perf_counter() - t_detect_start
            ) * 1000

            if is_paper_present:
                # 微秒级文件名，避免同一秒内连续抓拍时覆盖文件
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"paper_{timestamp}.jpg"
                image_path = os.path.join(CAPTURE_SAVE_DIR, filename)

                t_save_start = time.perf_counter()
                save_ok = cv2.imwrite(
                    image_path,
                    frame_bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95]
                )
                save_cost_ms = (
                    time.perf_counter() - t_save_start
                ) * 1000

                if save_ok:
                    print(
                        f"[自动抓拍成功] {image_path} | "
                        f"检测耗时: {detect_cost_ms:.2f} ms | "
                        f"保存耗时: {save_cost_ms:.2f} ms"
                    )

                    threading.Thread(
                        target=local_process_task,
                        args=(
                            image_path, filename,
                            detect_cost_ms, save_cost_ms
                        ),
                        daemon=True,
                        name=f"FoodCertify-{timestamp}"
                    ).start()

                    last_shot_time = current_time
                    stable_count = 0
                    capture_state = "idle"
                else:
                    print(f"[抓拍失败] 无法写入图片: {image_path}")
                    stable_count = 0
            else:
                stable_count = 0


def update_camera_frame():
    """Tkinter 主线程刷新预览，并驱动自动抓拍状态机。"""
    global camera_running

    if not camera_running or cap is None or not cap.isOpened():
        return

    ret, frame_bgr = cap.read()
    if ret:
        # 🌟 摄像头原始画面顺时针旋转 90 度（确保图片和预览始终是正着的）
        frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)

        frame_small = cv2.resize(frame_bgr, (960, 540))
        cv2.putText(
            frame_small,
            f"State: {capture_state}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        frame_rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)
        photo = ImageTk.PhotoImage(image)

        preview_label.config(image=photo)
        preview_label.image = photo

        auto_capture(frame_bgr)
    else:
        print("[摄像头警告] 当前帧读取失败。")

    if root is not None and camera_running:
        root.after(CAMERA_FPS_INTERVAL, update_camera_frame)


def on_camera_window_close():
    """关闭预览窗口时释放摄像头资源。"""
    global camera_running

    print("[INFO] 正在释放海康摄像头资源...")
    camera_running = False

    if cap is not None and cap.isOpened():
        cap.release()

    if root is not None:
        root.destroy()


def initialize_camera():
    """初始化海康 UVC 摄像头。"""
    global cap

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    if not cap.isOpened():
        print(
            f"[ERROR] 无法打开摄像头 /dev/video{CAMERA_INDEX}，"
            "请检查摄像头连接、设备编号及权限。"
        )
        return False

    actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(
        f"[摄像头就绪] /dev/video{CAMERA_INDEX}，"
        f"实际分辨率: {actual_w:.0f}×{actual_h:.0f}"
    )
    return True


def run_flask_server():
    """在后台线程启动原有 Flask Web 管理端。"""
    app.run(
        host=FLASK_HOST,
        port=FLASK_PORT,
        debug=False,
        threaded=True,
        use_reloader=False
    )


# ==============================================================
# 9. 统一程序入口：模型预热 + 区块链 + Flask + 摄像头自动采集
# ==============================================================
if __name__ == "__main__":
    print("\n" + "═" * 64)
    print("FoodCertify：树莓派自动采集与智能审核系统")
    print("正在执行 OpenVINO / RapidOCR 模型预热...")
    try:
        dummy_img = np.zeros((512, 512, 3), dtype=np.uint8)
        _, _, _ = local_advanced_ocr_pipeline_core(dummy_img)
        if stamp_detector is not None:
            _ = detect_stamps_workflow_core(dummy_img)
        print("[预热完成] 边缘视觉模型已就绪。")
    except Exception as warmup_err:
        print(f"[预热警告] {warmup_err}")
    print("═" * 64 + "\n")

    # 启动区块链中间件
    start_blockchain_service_thread()

    # Flask 使用后台线程，避免阻塞 Tkinter 摄像头预览
    flask_thread = threading.Thread(
        target=run_flask_server,
        daemon=True,
        name="FoodCertify-Flask"
    )
    flask_thread.start()
    print(f"[Web 服务] [http://0.0.0.0](http://0.0.0.0):{FLASK_PORT}")

    # 摄像头初始化失败时，Web 服务仍保持运行
    if initialize_camera():
        root = tk.Tk()
        root.title("FoodCertify - 海康高拍仪自动采集与智能审核")
        preview_label = tk.Label(root)
        preview_label.pack()

        camera_running = True
        root.protocol("WM_DELETE_WINDOW", on_camera_window_close)

        try:
            update_camera_frame()
            root.mainloop()
        except KeyboardInterrupt:
            on_camera_window_close()
        finally:
            camera_running = False
            if cap is not None and cap.isOpened():
                cap.release()
    else:
        print("[提示] 摄像头未启动，Flask 服务继续运行。按 Ctrl+C 结束程序。")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("[INFO] 正在退出 FoodCertify...")
            if cap is not None and cap.isOpened():
                cap.release()
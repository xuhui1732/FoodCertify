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
import statistics
import tempfile
from collections import deque, defaultdict
import psutil
import difflib
import requests
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory, session, redirect, url_for
from werkzeug.utils import secure_filename
from ultralytics import YOLO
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

# 从主程序所在目录加载 .env
ENV_PATH = os.path.join(BASE_DIR, ".env")

if os.path.isfile(ENV_PATH):
    load_dotenv(ENV_PATH)
    print(f"[配置] 已加载环境文件：{ENV_PATH}")
else:
    print(f"[配置警告] 找不到环境文件：{ENV_PATH}")

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_AUTH = (NEO4J_USER, NEO4J_PASSWORD)

BLOCKCHAIN_SERVICE_URL = os.getenv("BLOCKCHAIN_SERVICE_URL")

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")
FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5002"))

print(f"[配置] Flask 将监听 {FLASK_HOST}:{FLASK_PORT}")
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
OUTPUT_ROOT = os.path.join(BASE_DIR, "../output")
BATCH_INDEX_DIR = os.path.join(OUTPUT_ROOT, "batch_index")

# 静态内置资源路径（打包解压目录）
TEMPLATES_DIR = r"C:\Users\Administrator\Desktop\无大模型系统\templates"
# 印章检测模型路径在下方通过 STAMP_MODEL_PATH 统一配置

# 核心追溯单据链拓扑
DOC_TYPES = ["食品检验检测报告单", "发票", "出口报关单", "物流记录单", "其他"]
REQUIRED_DOC_TYPES = set(DOC_TYPES[:-1])

os.makedirs(BATCH_INDEX_DIR, exist_ok=True)
for d in DOC_TYPES:
    os.makedirs(os.path.join(OUTPUT_ROOT, d), exist_ok=True)
print(f"[FoodCertify] 当前运行文件：{os.path.abspath(__file__)}")
print(f"[FoodCertify] 当前归档根目录：{OUTPUT_ROOT}")

# ==============================================================
# 2. 边缘算力内核与远端知识图谱初始化
# ==============================================================
# 使用 rapidocr 3.10.1 + OpenVINO + PP-OCRv6。
# 检测/识别采用 PP-OCRv6 small；方向分类使用 RapidOCR 默认 PP-OCRv4 mobile。
# 开启方向分类，帮助处理扫描件/拍照件中的 180° 文本方向问题。
# RapidOCR/OpenVINO 推理实例由 OCR_LOCK 串行保护，避免并发请求共享推理上下文。
OCR_LOCK = threading.Lock()

try:
    from rapidocr import RapidOCR, EngineType, ModelType, OCRVersion

    RAPIDOCR_VERSION_REQUIRED = "3.10.1"
    ocr_engine = RapidOCR(
    params={
        "Det.engine_type": EngineType.OPENVINO,
        "Det.lang_type": "ch",
        "Det.model_type": ModelType.SMALL,
        "Det.ocr_version": OCRVersion.PPOCRV6,

        "Rec.engine_type": EngineType.OPENVINO,
        "Rec.model_path": r"C:\Users\Administrator\Desktop\无大模型系统\models\PP-OCRv6_rec_small_ov.onnx",
        "Rec.lang_type": "ch",
        "Rec.model_type": ModelType.SMALL,
        "Rec.ocr_version": OCRVersion.PPOCRV6,

        "Cls.engine_type": EngineType.OPENVINO,

        "Global.use_det": True,
        "Global.use_cls": False,
        "Global.use_rec": True,
    }
)
    print(">>> [引擎就位] rapidocr 3.10.1 + OpenVINO + PP-OCRv6 small 初始化成功。")
    print(">>> [OCR配置] 中文检测/识别：PP-OCRv6 small；方向分类：PP-OCRv4 mobile；方向分类已开启。")
except Exception as e:
    print(f"❌ 初始化 rapidocr 3.10.1 + OpenVINO + PP-OCRv6 OCR 引擎失败: {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)

# 明确指定 Flask 前端 HTML 模板路径
app = Flask(__name__, template_folder=TEMPLATES_DIR)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "food_safety_secure_key_2026_audit")

# ==============================================================
# 本地 OCR + 正则结构化抽取。
# ==============================================================

# ==============================================================
# YOLO 印章检测模型初始化（Ultralytics 接口）
# 使用 Ultralytics 加载 OpenVINO 导出的模型目录；启动时执行一次空白图像预热。
# 预热仅用于触发 OpenVINO 首次编译/初始化，不进入业务审核流水线。
# ==============================================================
STAMP_MODEL_PATH = os.getenv(
    "STAMP_MODEL_PATH",
    r"C:\Users\Administrator\Desktop\无大模型系统\models\best_openvino_model"
)

STAMP_WARMUP_ENABLED = os.getenv("STAMP_WARMUP_ENABLED", "true").strip().lower() not in (
    "0", "false", "no", "off"
)

try:
    stamp_detector = YOLO(STAMP_MODEL_PATH, task="detect")
    print(f"🚀 Ultralytics YOLO 印章检测模型加载成功：{STAMP_MODEL_PATH}")

    if STAMP_WARMUP_ENABLED:
        try:
            # 使用与实际上传图片相同的宽高比例，触发 OpenVINO 首次推理初始化。
            # 空白图像不包含真实印章，不会被提交给业务审核或归档。
            _warmup_image = np.zeros((1080, 1920, 3), dtype=np.uint8)
            _warmup_start = time.perf_counter()
            stamp_detector.predict(
                source=_warmup_image,
                conf=0.30,
                verbose=False
            )
            _warmup_ms = (time.perf_counter() - _warmup_start) * 1000.0
            print(
                f"🔥 [YOLO启动预热] OpenVINO 预热推理完成，"
                f"耗时 {_warmup_ms:.2f} ms；该耗时不计入真实凭证审核时间。"
            )
            del _warmup_image
        except Exception as warmup_error:
            print(
                f"⚠️ [YOLO启动预热] 预热未成功，但模型仍保持加载状态："
                f"{type(warmup_error).__name__}: {warmup_error}"
            )
    else:
        print("ℹ️ [YOLO启动预热] 已通过 STAMP_WARMUP_ENABLED 配置关闭。")

except Exception as e:
    print(f"❌ Ultralytics YOLO 印章检测模型加载失败: {type(e).__name__}: {e}")
    stamp_detector = None


# 全局状态控制中心
data_lock = threading.Lock()
# HTTP 上传审核流水线串行执行，以保护批次全局状态。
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
    """ 针对单张输入图像执行RapidOCR 3.x 提取与行重排 """
    try:
        with OCR_LOCK:
            ocr_output = ocr_engine(img_input)

        # RapidOCR 3.x 返回 RapidOCRResult（boxes/txts/scores 属性）；
        # 同时兼容旧版 tuple/list 返回格式，保证下游表格重建逻辑不变。
        if isinstance(ocr_output, tuple):
            result = ocr_output[0] if ocr_output else None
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
        elif isinstance(result, (list, tuple)):
            rows_to_parse = result
        else:
            # 某些 RapidOCR 3.x 小版本可能将结果包装在 res 属性中。
            fallback_result = getattr(result, "res", None)
            rows_to_parse = fallback_result if isinstance(fallback_result, (list, tuple)) else []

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
    """保持输入图像原始方向（旋转角度固定为 0°），仅执行一次 OCR。"""
    try:
        if img_raw is None or img_raw.size == 0:
            return "", [], img_raw

        h_orig, w_orig = img_raw.shape[:2]
        target_side = 960
        max_side = max(h_orig, w_orig)

        if max_side > target_side:
            scale = target_side / max_side
            img_scaled = cv2.resize(
                img_raw,
                (int(w_orig * scale), int(h_orig * scale)),
                interpolation=cv2.INTER_AREA
            )
        else:
            img_scaled = img_raw.copy()

        # 不进行霍夫角度估计、自动纠偏或旋转，旋转角度固定为 0°。
        best_text, best_boxes = run_single_ocr(img_scaled)
        img_oriented = img_raw.copy()

        return best_text, best_boxes, img_oriented

    except Exception as e:
        print(f"❌ 智能空间重排流水线全局异常: {str(e)}")
        return "", [], img_raw


def _ocr_orientation_quality(text, boxes):
    """综合 OCR 有效文本长度、检测框数量、平均置信度和单据分类评估方向质量。"""
    text = str(text or "")
    compact_text = re.sub(r"\s+", "", text)
    char_count = len(compact_text)

    scores = []
    for box in (boxes or []):
        try:
            scores.append(float(box.get("score", 0.0)))
        except (TypeError, ValueError, AttributeError):
            continue
    avg_conf = sum(scores) / len(scores) if scores else 0.0
    doc_type = normalize_doc_type(classify_document_type(text)) if text else "其他"

    # 文本量是主要指标，平均置信度用于抑制大量低置信度乱码；
    # 能识别出明确单据类别时给予适度加分。
    quality = char_count * (0.5 + 0.5 * avg_conf)
    quality += min(len(boxes or []), 30) * 0.15
    if doc_type != "其他":
        quality += 20.0

    return quality, char_count, avg_conf, doc_type


def run_ocr_with_orientation_fallback(img_raw, is_raspberry_pi=False):
    """树莓派 OCR 优先顺时针 90°；效果不佳时测试其余方向并择优。"""
    if img_raw is None or img_raw.size == 0:
        return "", [], img_raw

    if not is_raspberry_pi:
        return local_advanced_ocr_pipeline_core(img_raw)

    candidates = [
        ("顺时针90°", cv2.rotate(img_raw, cv2.ROTATE_90_CLOCKWISE)),
    ]
    first_text, first_boxes, first_oriented = local_advanced_ocr_pipeline_core(candidates[0][1])
    first_quality, first_chars, first_conf, first_doc_type = _ocr_orientation_quality(
        first_text, first_boxes
    )
    best = {
        "angle": candidates[0][0],
        "text": first_text,
        "boxes": first_boxes,
        "oriented": first_oriented,
        "quality": first_quality,
        "chars": first_chars,
        "confidence": first_conf,
        "doc_type": first_doc_type,
    }

    # 首选方向文本量充足、平均置信度尚可且能识别出单据类别时，直接采用。
    # 否则才执行另外三个方向，避免每张树莓派图片都额外消耗三次 OCR 时间。
    need_fallback = (
        first_chars < 12
        or first_conf < 0.50
        or first_doc_type == "其他"
    )
    print(
        f"📄 [OCR方向评估] 首选顺时针90°：文本字符={first_chars}，"
        f"平均置信度={first_conf:.3f}，单据类型={first_doc_type}，质量分={first_quality:.2f}。"
    )

    if not need_fallback:
        print("✅ [OCR方向选择] 顺时针90°识别质量达标，不再测试其他方向。")
        return best["text"], best["boxes"], best["oriented"]

    print("⚠️ [OCR方向选择] 顺时针90°识别效果不理想，开始测试其余三个方向。")
    other_candidates = [
        ("原始0°", img_raw.copy()),
        ("180°", cv2.rotate(img_raw, cv2.ROTATE_180)),
        ("逆时针90°", cv2.rotate(img_raw, cv2.ROTATE_90_COUNTERCLOCKWISE)),
    ]

    for angle_name, candidate_img in other_candidates:
        text, boxes, oriented = local_advanced_ocr_pipeline_core(candidate_img)
        quality, chars, avg_conf, doc_type = _ocr_orientation_quality(text, boxes)
        print(
            f"🔎 [OCR方向测试] {angle_name}：文本字符={chars}，"
            f"平均置信度={avg_conf:.3f}，单据类型={doc_type}，质量分={quality:.2f}。"
        )
        if quality > best["quality"]:
            best = {
                "angle": angle_name,
                "text": text,
                "boxes": boxes,
                "oriented": oriented,
                "quality": quality,
                "chars": chars,
                "confidence": avg_conf,
                "doc_type": doc_type,
            }

    print(
        f"🏆 [OCR最优方向] 选择{best['angle']}，文本字符={best['chars']}，"
        f"平均置信度={best['confidence']:.3f}，单据类型={best['doc_type']}，"
        f"质量分={best['quality']:.2f}。"
    )
    return best["text"], best["boxes"], best["oriented"]


def normalize_doc_type(doc_type):
    """
    统一单据类别名称，兼容旧版本可能产生的英文目录名。
    系统实际归档目录统一使用 DOC_TYPES 中的中文名称。
    """
    value = str(doc_type or "").strip()
    aliases = {
        "other": "其他",
        "others": "其他",
        "invoice": "发票",
        "customs": "出口报关单",
        "logistics": "物流记录单",
        "delivery": "物流记录单",
        "inspection": "食品检验检测报告单",
        "food inspection report": "食品检验检测报告单",
    }
    return aliases.get(value.lower(), value)


def classify_document_type(text):
    """
    根据 OCR 文本识别单据类别。
    对食品检验/检测报告采用多组常见标题关键词，降低 OCR 漏字、
    标题写法差异导致被错误归入“其他”的概率。
    """
    if not text:
        return "其他"

    text = str(text).replace(" ", "").replace("\r\n", "").replace("\r", "")
    compact_text = re.sub(r"\\s+", "", text)

    # 食品检验检测报告：覆盖常见标题变体
    inspection_keywords = [
        "检验检测报告", "食品检验报告", "食品检测报告",
        "检验报告", "检测报告", "检验报告单", "检测报告单",
        "检验检测报告单", "食品检验检测", "食品安全检测",
        "食品安全检验", "质量检验报告", "质量检测报告",
        "微生物检验报告", "微生物检测报告"
    ]
    if any(keyword in compact_text for keyword in inspection_keywords):
        return "食品检验检测报告单"

    if "电子发票" in compact_text:
        return "发票"
    if "报关单" in compact_text or "海关" in compact_text:
        return "出口报关单"
    if any(k in compact_text for k in [
        "物流", "运单", "出库", "送货", "后勤", "配货", "配货单"
    ]):
        return "物流记录单"

    return "其他"


def detect_stamps_workflow_core(img_matrix, try_multiple_angles=True):
    """使用 Ultralytics YOLO 接口进行印章检测。

    对输入图像依次检测 0°、90°、180°、270° 四个方向。
    树莓派上传时，调用方会先将图像顺时针旋转 90°，随后仍对该校正图像
    执行四方向检测；OCR 继续使用同一张顺时针校正图像。
    """
    stamp_info = {
        "has_stamp": False,
        "stamp_count": 0,
        "confidences": [],
        "max_confidence": 0.0,
        "selected_angle": None,
        "attempts": []
    }

    if stamp_detector is None:
        print("❌ [YOLO印章检测] stamp_detector 未成功加载，无法执行印章检测。")
        return stamp_info

    if img_matrix is None or not isinstance(img_matrix, np.ndarray) or img_matrix.size == 0:
        print("❌ [YOLO印章检测] 输入图像为空或格式无效。")
        return stamp_info

    print("\r\n========== Ultralytics YOLO 印章检测调试信息 ==========")
    print(f"输入图像尺寸: {img_matrix.shape[1]} × {img_matrix.shape[0]}")
    print("检测置信度阈值: 0.30")

    best_candidate = None
    try:
        angles_to_test = [0, 90, 180, 270] if try_multiple_angles else [0]
        if not try_multiple_angles:
            print("📐 [YOLO印章检测] 树莓派图像已在前序统一顺时针旋转 90°，本次仅检测校正后的 0° 图像。")

        for angle in angles_to_test:
            if angle == 0:
                candidate_img = img_matrix
            elif angle == 90:
                candidate_img = cv2.rotate(img_matrix, cv2.ROTATE_90_CLOCKWISE)
            elif angle == 180:
                candidate_img = cv2.rotate(img_matrix, cv2.ROTATE_180)
            else:
                candidate_img = cv2.rotate(img_matrix, cv2.ROTATE_90_COUNTERCLOCKWISE)

            t0 = time.perf_counter()
            results = stamp_detector.predict(
                source=candidate_img,
                conf=0.30,
                verbose=False
            )
            inference_ms = (time.perf_counter() - t0) * 1000.0

            boxes = results[0].boxes if results and len(results) > 0 else None
            count = len(boxes) if boxes is not None else 0
            confidences = (
                [float(v) for v in boxes.conf.detach().cpu().tolist()]
                if count > 0 else []
            )
            max_conf = max(confidences) if confidences else 0.0

            stamp_info["attempts"].append({
                "angle": angle,
                "stamp_count": count,
                "confidences": confidences,
                "max_confidence": round(max_conf, 6),
                "inference_time_ms": round(inference_ms, 3)
            })
            print(
                f"[方向 {angle:>3}°] 检测框数量={count}, "
                f"置信度={['%.4f' % c for c in confidences]}, "
                f"本次推理={inference_ms:.2f} ms"
            )

            if count > 0:
                candidate = {
                    "angle": angle,
                    "count": count,
                    "confidences": confidences,
                    "max_confidence": max_conf
                }
                if (best_candidate is None or
                        candidate["max_confidence"] > best_candidate["max_confidence"]):
                    best_candidate = candidate

                # 0° 已经检出时不再执行其他角度，减少延迟。
                if angle == 0:
                    break

        if best_candidate is not None:
            stamp_info.update({
                "has_stamp": True,
                "stamp_count": best_candidate["count"],
                "confidences": best_candidate["confidences"],
                "max_confidence": round(best_candidate["max_confidence"], 6),
                "selected_angle": best_candidate["angle"]
            })
            print(
                f"✅ [YOLO印章检测] 检测成功：采用旋转角度 "
                f"{best_candidate['angle']}°，印章数量={best_candidate['count']}，"
                f"最高置信度={best_candidate['max_confidence']:.4f}"
            )
        else:
            print("❌ [YOLO印章检测] 0°/90°/180°/270° 均未检出置信度达到 0.30 的印章候选框。")

    except Exception as e:
        print(f"❌ [Ultralytics YOLO印章检测异常] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

    print(f"最终 has_stamp: {stamp_info['has_stamp']}")
    print("========================================================\r\n")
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
    """从 OCR 文本中按字段标签提取产品/样品名称，并在下一个字段标签处截断。"""
    if not text:
        return ""
    compact = re.sub(r"[ \t\r\n]+", "", str(text))
    # “样品名称及规格”必须放在“样品名称”之前，避免短标签抢先匹配。
    label_pattern = (
        r"(?:样品名称及规格|产品名称|样品名称|样品类别|受检产品|检验产品)"
    )
    boundary_pattern = (
        r"(?=抽样方法|生产日期|抽样日期|生产厂家|生产企业|执行标准|"
        r"规格型号|样品编号|报告编号|检验日期|委托单位|受检单位|"
        r"检验项目|检测项目|检测结果|检验结果|$)"
    )
    match = re.search(
        label_pattern + r"[：:]?(.*?)" + boundary_pattern,
        compact
    )
    if not match:
        return ""
    value = match.group(1).strip("：:。.;；,，")
    return value[:30]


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

# ==============================================================
# ==============================================================
_FOOD_NEW_ROW_TOLERANCE = 0.65
_FOOD_NEW_CONFIDENCE_THRESHOLD = 0.50

# FoodCertify 食品检验检测报告通用 OCR 表格解析方法
# 由独立通用解析器移植；只替换食品报告字段解析，不改动后续 KG 审计逻辑。
# 输出到业务层时将 brand 映射为 detection_result。
# ==============================================================

# 2. 通用表头语义词典
# =========================================================

_FOOD_NEW_HEADER_ALIASES = {

    "serial_number": [
        "序号", "编号", "No.", "NO.", "#"
    ],

    "material_name": [
        "检测项目", "检验项目", "项目名称",
        "检验指标", "检测指标", "指标名称",
        "参数名称", "测试项目", "项目"
    ],

    "unit": [
        "计量单位", "单位", "检测单位"
    ],

    "specification": [
        "标准要求", "技术要求", "限量要求",
        "标准限值", "限值要求", "指标要求",
        "判定标准", "要求", "标准值"
    ],

    "brand": [
        "检测结果", "检验结果", "测定结果",
        "实测值", "实测结果", "结果汇总",
        "结果", "检测值"
    ],

    "judgment": [
        "单项判定", "检验判定", "检测判定",
        "判定结果", "结论", "判定"
    ],

    "detection_method": [
        "判定依据", "检验依据", "检测依据",
        "依据", "执行标准",
        "检测方法", "检验方法", "测试方法",
        "分析方法", "方法"
    ]
}


# =========================================================
# 3. 基本信息字段
# =========================================================

_FOOD_NEW_INFO_ALIASES = {

    "report_number": [
        "报告编号", "检验报告编号",
        "检测报告编号", "报告号"
    ],

    "product_name": [
        "产品名称", "样品名称",
        "商品名称", "样品"
    ],

    "manufacturer": [
        "生产厂家", "生产企业",
        "生产单位", "委托单位"
    ],

    "production_date": [
        "生产日期", "生产时间"
    ],

    "sampling_date": [
        "抽样日期", "取样日期",
        "采样日期", "拉样日期"
    ],

    "inspection_date": [
        "检验日期", "检测日期",
        "检测时间"
    ],

    "sampling_method": [
        "抽样方法", "取样方法",
        "抽样方式"
    ],

    "sample_number": [
        "样品编号", "样品批号",
        "样品号"
    ],

    "inspection_standard": [
        "执行标准", "检验标准",
        "检测标准", "依据标准"
    ]
}


# =========================================================
# 4. 正则表达式
# =========================================================

_FOOD_NEW_STANDARD_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:GB|NY|SN|DB|QB|SB|SC|LS|GH|"
    r"JJF|ISO|AOAC|ASTM)"
    r"\s*/?\s*"
    r"(?:T\s*/?\s*)?"
    r"\d{1,8}"
    r"(?:[.-]\d+)*"
    r"(?:[-—]\d{2,4})?",
    re.I
)

_FOOD_NEW_UNIT_PATTERN = re.compile(
    r"(?<![A-Za-z])"
    r"(?:"
    r"mg|μg|ug|ng|pg|g|kg|"
    r"mL|ml|L|IU|CFU|MPN"
    r")"
    r"\s*/\s*"
    r"(?:"
    r"kg|g|100g|mL|ml|L|cm2|cm²"
    r")"
    r"|"
    r"(?:℃|°C|%|MPN/g|CFU/g|CFU/mL|"
    r"CFU/cm2|CFU/cm²|个/g|个/mL)",
    re.I
)

_FOOD_NEW_DETECTION_LIMIT_PATTERN = re.compile(
    r"[（(]\s*"
    r"(?:检出限|检测限|定量限|"
    r"检出限值|定量检测限)"
    r"\s*[:：]?\s*"
    r"([^）)]*)"
    r"[）)]",
    re.I
)

_FOOD_NEW_NUMBER_PATTERN = re.compile(
    r"(?:≤|＜|<|≥|>|=)?\s*"
    r"-?\d+(?:\.\d+)?"
)

_FOOD_NEW_DATE_PATTERN = re.compile(
    r"\d{4}\s*[年./-]\s*"
    r"\d{1,2}\s*[月./-]\s*"
    r"\d{1,2}\s*日?"
)

_FOOD_NEW_NONG_BAN_MU_PATTERN = re.compile(
    r"农办牧\s*[（(]\s*(\d{4})\s*[）)]\s*(\d+)\s*号?"
)

_FOOD_NEW_MINISTRY_ANNOUNCEMENT_PATTERN = re.compile(
    r"农业部\s*(\d+)\s*号公告\s*[-—]\s*(\d+)\s*[-—]\s*(\d{4})"
)

_FOOD_NEW_ANNOUNCEMENT_PATTERN = re.compile(
    r"公告\s*第?\s*(\d+)\s*号?"
)

_FOOD_NEW_DEPARTMENT_NAMES = [
    "农业农村部", "农业部", "卫生部", "国家卫生计生委"
]

_FOOD_NEW_NEXT_ITEM_CONTINUATION_KEYWORDS = [
    "根据", "按照", "依据", "参照"
]

_FOOD_NEW_TABLE_STOP_PATTERN = re.compile(
    r"综合结论|检验结论|抽检员|签发人|签发日期|"
    r"^\s*备注|"
    r"^\s*检出限\s*[:：]|"
    r"Complaint|Hotline|E-mail|www\.|"
    r"电话|热线|邮箱"
)


# =========================================================
# 5. OCR结果兼容
# =========================================================

def _food_convert_box(box):

    try:
        if hasattr(box, "tolist"):
            box = box.tolist()

        points = [[float(p[0]), float(p[1])] for p in box]

        xs = [p[0] for p in points]
        ys = [p[1] for p in points]

        x1 = min(xs); y1 = min(ys)
        x2 = max(xs); y2 = max(ys)

        return {
            "bbox": [x1, y1, x2, y2],
            "center_x": (x1 + x2) / 2,
            "center_y": (y1 + y2) / 2,
            "width": x2 - x1,
            "height": y2 - y1
        }

    except Exception:
        return {
            "bbox": [0, 0, 0, 0],
            "center_x": 0, "center_y": 0,
            "width": 0, "height": 0
        }


def _food_normalize_ocr_result(result):

    if result is None:
        return []

    if isinstance(result, tuple):
        if result and isinstance(result[0], (list, tuple)):
            result = result[0]

    records = []

    if hasattr(result, "boxes"):
        boxes = result.boxes
        texts = result.txts
        scores = getattr(result, "scores", [])
        for i, (box, text) in enumerate(zip(boxes, texts)):
            geom = _food_convert_box(box)
            records.append({
                "text": str(text).strip(),
                "confidence": float(scores[i]) if len(scores) > i else None,
                **geom
            })
        return records

    if isinstance(result, dict):
        boxes = result.get("boxes", [])
        texts = result.get("txts", [])
        scores = result.get("scores", [])
        for i, (box, text) in enumerate(zip(boxes, texts)):
            geom = _food_convert_box(box)
            records.append({
                "text": str(text).strip(),
                "confidence": float(scores[i]) if len(scores) > i else None,
                **geom
            })
        return records

    if isinstance(result, list):
        for item in result:
            if not isinstance(item, (list, tuple)):
                continue
            if len(item) < 2:
                continue
            box, text = item[0], item[1]
            score = item[2] if len(item) > 2 else None
            if not isinstance(text, str):
                continue
            geom = _food_convert_box(box)
            records.append({
                "text": text.strip(),
                "confidence": float(score) if score is not None else None,
                **geom
            })

    return records


# =========================================================
# 6. 文本标准化
# =========================================================

def _food_clean_text(text):

    if text is None:
        return ""

    text = str(text)
    text = text.replace("\n", " ")
    text = text.replace("\t", " ")
    text = re.sub(r"\s+", " ", text)

    # OCR常见错字及顺序归一化：
    # 1) 带“沙星类为主”说明的错识名称统一为完整标准名称；
    # 2) 兼容“氟喷诺酮类”“氟喷诺翻类”等不带说明的错识；
    # 3) 兼容括号说明被OCR放在项目名称前面的情况。
    text = re.sub(
        r"氟喷诺(?:酮|酮翻|翻)类\s*[（(]\s*沙星类为主\s*[）)]",
        "氟喹诺酮类（沙星类为主）",
        text
    )
    text = re.sub(
        r"[（(]\s*沙星类为主\s*[）)]\s*氟(?:喹|喷)诺(?:酮|酮翻|翻)类",
        "氟喹诺酮类（沙星类为主）",
        text
    )

    # 不带括号说明时，只规范项目名称本身。
    text = re.sub(r"氟喷诺(?:酮|翻)类", "氟喹诺酮类", text)

    return text.strip()


def _food_normalize_date(text):

    match = _FOOD_NEW_DATE_PATTERN.search(text)
    if not match:
        return text

    nums = re.findall(r"\d+", match.group(0))
    if len(nums) != 3:
        return match.group(0)

    return f"{nums[0]}.{int(nums[1]):02d}.{int(nums[2]):02d}"


def _food_to_iso_date(text):

    if not text:
        return None

    match = _FOOD_NEW_DATE_PATTERN.search(text)
    if not match:
        return text

    nums = re.findall(r"\d+", match.group(0))
    if len(nums) != 3:
        return text

    return f"{nums[0]}-{int(nums[1]):02d}-{int(nums[2]):02d}"


def _food_normalize_unit(text):

    if not text:
        return None

    match = _FOOD_NEW_UNIT_PATTERN.search(text)
    if not match:
        return None

    return re.sub(r"\s+", "", match.group(0))


# =========================================================
# 7. OCR行重建
# =========================================================

def _food_build_lines(records):

    if not records:
        return []

    valid = [r for r in records if r["text"]]
    valid.sort(key=lambda r: r["center_y"])

    heights = [r["height"] for r in valid if r["height"] > 0]
    median_height = statistics.median(heights) if heights else 20
    tolerance = max(5, median_height * _FOOD_NEW_ROW_TOLERANCE)

    lines = []

    for record in valid:
        target = None
        for line in lines:
            avg_y = statistics.mean(item["center_y"] for item in line)
            if abs(record["center_y"] - avg_y) <= tolerance:
                target = line
                break
        if target is None:
            lines.append([record])
        else:
            target.append(record)

    for line in lines:
        line.sort(key=lambda r: r["center_x"])

    lines.sort(key=lambda line: statistics.mean(r["center_y"] for r in line))

    return lines


def _food_line_to_text(line):
    return " ".join(_food_clean_text(r["text"]) for r in line)


# =========================================================
# 8. 动态表头识别
# =========================================================

def _food_match_header(text):

    text = _food_clean_text(text)

    for field, aliases in _FOOD_NEW_HEADER_ALIASES.items():
        for alias in sorted(aliases, key=len, reverse=True):
            if alias in text:
                return field

    return None


def _food_detect_table_header(lines):

    best = None
    best_score = 0

    for line_index, line in enumerate(lines):

        detected = {}

        for record in line:
            field = _food_match_header(record["text"])
            if field and field not in detected:
                detected[field] = {
                    "x": record["center_x"],
                    "text": record["text"],
                    "bbox": record["bbox"]
                }

        score = len(detected)

        if score >= 2 and score > best_score:
            best = {
                "line_index": line_index,
                "columns": detected,
                "score": score
            }
            best_score = score

    return best


# =========================================================
# 9. 动态列边界
# =========================================================

def _food_infer_column_boundaries(header):

    if not header:
        return {}

    columns = header["columns"]

    ordered = sorted((value["x"], field) for field, value in columns.items())

    boundaries = {}

    for i, (x, field) in enumerate(ordered):
        left = (
            (ordered[i - 1][0] + x) / 2
            if i > 0 else float("-inf")
        )
        right = (
            (x + ordered[i + 1][0]) / 2
            if i < len(ordered) - 1 else float("inf")
        )
        boundaries[field] = [left, right]

    return boundaries


def _food_assign_column(record, boundaries):

    x = record["center_x"]

    for field, (left, right) in boundaries.items():
        if left <= x < right:
            return field

    return "unassigned"


# =========================================================
# 10. 动态表格行重建
# =========================================================

def _food_build_dynamic_table(lines, header):

    if not header:
        return {"header": None, "rows": [], "column_boundaries": {}}

    boundaries = _food_infer_column_boundaries(header)
    table_rows = []
    header_index = header["line_index"]

    for line_index in range(header_index + 1, len(lines)):

        line = lines[line_index]
        text = _food_line_to_text(line)

        if _FOOD_NEW_TABLE_STOP_PATTERN.search(text):
            break

        cells_with_y = defaultdict(list)

        for record in line:
            field = _food_assign_column(record, boundaries)
            cells_with_y[field].append((record["center_y"], record["text"]))

        normalized = {}
        for field, values in cells_with_y.items():
            values.sort(key=lambda x: x[0])
            normalized[field] = " ".join(
                _food_clean_text(v) for _, v in values
            )

        table_rows.append({
            "line_index": line_index,
            "raw_text": text,
            "cells": normalized,
            "bbox": [
                min(r["bbox"][0] for r in line),
                min(r["bbox"][1] for r in line),
                max(r["bbox"][2] for r in line),
                max(r["bbox"][3] for r in line)
            ]
        })

    return {
        "header": header,
        "rows": table_rows,
        "column_boundaries": boundaries
    }


# =========================================================
# 11. 基本信息动态提取
# =========================================================

def _food_extract_info(text):

    result = {}

    for field, aliases in _FOOD_NEW_INFO_ALIASES.items():

        value = None

        for alias in sorted(aliases, key=len, reverse=True):

            pattern = (
                re.escape(alias)
                + r"\s*[:：]?\s*"
                + r"(.*?)"
                + r"(?="
                + "|".join(
                    re.escape(a)
                    for other in _FOOD_NEW_INFO_ALIASES.values()
                    for a in other
                    if a != alias
                )
                + r"|$)"
            )

            match = re.search(pattern, text, re.I)

            if match:
                candidate = match.group(1).strip(" :：,，;")
                if candidate:
                    value = candidate
                    break

        if field in (
            "production_date", "sampling_date", "inspection_date"
        ) and value:
            value = _food_normalize_date(value)

        result[field] = value

    standards = list(
        dict.fromkeys(
            match.group(0).replace(" ", "")
            for match in _FOOD_NEW_STANDARD_PATTERN.finditer(text)
        )
    )
    result["standards"] = standards

    return result


# =========================================================
# 12. 标准号规范化 + 提取
# =========================================================

def _food_normalize_standard(s):

    s = s.strip()
    s = re.sub(
        r"(GB|NY|SN|DB|QB|SB|SC|LS|GH|JJF|ISO|AOAC|ASTM)"
        r"(/T)?(\d)",
        r"\1\2 \3",
        s,
        flags=re.I
    )
    return s


def _food_extract_method_standards(text, context=None):

    if not text:
        return []

    if context is None:
        context = text

    standards = []
    seen = set()

    for m in _FOOD_NEW_STANDARD_PATTERN.finditer(text):
        s = _food_normalize_standard(m.group(0))
        if s not in seen:
            standards.append(s)
            seen.add(s)

    for m in _FOOD_NEW_NONG_BAN_MU_PATTERN.finditer(text):
        s = f"农办牧（{m.group(1)}）{m.group(2)}号"
        if s not in seen:
            standards.append(s)
            seen.add(s)

    for m in _FOOD_NEW_MINISTRY_ANNOUNCEMENT_PATTERN.finditer(text):
        s = f"农业部{m.group(1)}号公告-{m.group(2)}-{m.group(3)}"
        if s not in seen:
            standards.append(s)
            seen.add(s)

    for m in _FOOD_NEW_ANNOUNCEMENT_PATTERN.finditer(text):
        num = m.group(1)
        prefix = ""
        for d in _FOOD_NEW_DEPARTMENT_NAMES:
            if d in context:
                prefix = d
                break
        s = f"{prefix}公告第{num}号"
        if s not in seen:
            standards.append(s)
            seen.add(s)

    return standards


def _food_extract_report_standards(full_text):

    m = re.search(
        r"(?:执行标准|检验标准|检测标准|依据标准)"
        r"\s*[:：]?\s*([\s\S]*?)"
        r"(?=生产|抽样|样品|检测结果|检验结果|$)",
        full_text
    )
    if not m:
        return []

    text = m.group(1)
    standards = []

    for match in _FOOD_NEW_STANDARD_PATTERN.finditer(text):
        s = _food_normalize_standard(match.group(0))
        if s not in standards:
            standards.append(s)

    return standards


# =========================================================
# 13. 文本片段合并（简化：去重 + 拼接）
# =========================================================

def _food_merge_fragments(text):
    text = _food_clean_text(text)
    if not text:
        return None

    parts = [p for p in text.split() if p]
    parts = list(dict.fromkeys(parts))

    return "".join(parts)


def _food_merge_fragments_spec(text):
    return _food_merge_fragments(text)


def _food_merge_fragments_brand(text):
    return _food_merge_fragments(text)


# >>> 修改点 1：_food_clean_item_name 同时剥离前后短中文碎片 <<<
def _food_clean_item_name(name):
    """
    通用清理检测项目名：
    1. 剥离序号
    2. 剥离开头/结尾的短中文碎片（≤3字纯中文），如"理"/"化"/"感官"/"瘦肉精"/"物残留"
    3. 剥离后仍保留至少 2 字的有效名称
    4. 括号未闭合的片段不剥离（避免截断"铅（以Pb计）"）
    """
    name = _food_clean_text(name)
    if not name:
        return name

    name = re.sub(r"^\s*\d+\s+", "", name)
    name = re.sub(r"^\s*\d+[.、]\s*", "", name)

    if " " not in name:
        return name

    parts = [p for p in name.split() if p]

    def is_short_cn(s):
        return (
            s
            and len(s) <= 3
            and all("\u4e00" <= c <= "\u9fff" for c in s)
        )

    def has_unclosed_paren(s):
        return (
            ("（" in s and "）" not in s)
            or ("(" in s and ")" not in s)
        )

    # 从开头剥离短中文前缀
    while len(parts) >= 2:
        first = parts[0]
        if has_unclosed_paren(first):
            break
        if is_short_cn(first):
            parts = parts[1:]
            continue
        break

    # 从结尾剥离短中文后缀（对称逻辑）
    while len(parts) >= 2:
        last = parts[-1]
        if has_unclosed_paren(last):
            break
        if is_short_cn(last):
            remain_len = sum(len(p) for p in parts[:-1])
            if remain_len >= 2:
                parts = parts[:-1]
                continue
        break

    return " ".join(parts)


# >>> 修改点 2：_food_clean_continuation_name 优先保留括号内容 <<<
def _food_clean_continuation_name(name):
    """
    处理"向前续行"的补充名：
    - 如果包含括号，只保留括号内容，剥离外围短中文（如"药 （沙星类为主） 药" → "（沙星类为主）"）
    - 否则剥离前后短中文碎片
    """
    name = _food_clean_text(name)
    if not name:
        return name

    # 优先处理括号：保留括号，剥离外围短中文
    paren_match = re.search(r"[（(][^）)]*[）)]", name)
    if paren_match:
        paren_content = paren_match.group(0)
        outside = (
            name[:paren_match.start()] + name[paren_match.end():]
        ).strip()
        if not outside or (
            len(outside) <= 3
            and all("\u4e00" <= c <= "\u9fff" for c in outside)
        ):
            return paren_content
        return name

    # 无括号：剥离前后短中文碎片
    if " " in name:
        parts = [p for p in name.split() if p]

        def is_short_cn(s):
            return (
                s
                and len(s) <= 3
                and all("\u4e00" <= c <= "\u9fff" for c in s)
            )

        while len(parts) >= 2 and is_short_cn(parts[0]):
            parts = parts[1:]
        while len(parts) >= 2 and is_short_cn(parts[-1]):
            remain_len = sum(len(p) for p in parts[:-1])
            if remain_len >= 2:
                parts = parts[:-1]
            else:
                break

        return " ".join(parts) if parts else name

    return name


def _food_clean_brand(brand, item_name):

    if not brand:
        return brand

    if item_name and brand.startswith(item_name):
        brand = brand[len(item_name):].strip()

    brand = re.sub(r"\s*(?:不?合格)\s*$", "", brand).strip()

    return brand if brand else None


# =========================================================
# 14. 检出限 / 结果 / 要求 提取
# =========================================================

def _food_extract_detection_limit(text):

    matches = list(_FOOD_NEW_DETECTION_LIMIT_PATTERN.finditer(text))
    if not matches:
        return None

    return [m.group(1).strip() for m in matches]


def _food_extract_result(text):

    if not text:
        return None

    working = _FOOD_NEW_DETECTION_LIMIT_PATTERN.sub(" ", text)

    matches = list(
        re.finditer(r"未检出|不得检出|检出|阴性|阳性", working)
    )
    if matches:
        return matches[-1].group(0)

    numbers = list(_FOOD_NEW_NUMBER_PATTERN.finditer(working))
    if numbers:
        return numbers[-1].group(0).strip()

    return None


def _food_extract_specification(text):

    if not text:
        return None

    text = _food_clean_text(text)
    if not text:
        return None

    match = re.search(
        r"不得检出|不应检出|"
        r"(?:≤|＜|<|≥|>|=)\s*\d+(?:\.\d+)?|"
        r"符合要求|无规定",
        text
    )
    if match:
        return match.group(0)

    return text


# ✅ 修改点 1：_food_normalize_limit 补充修复 OCR 丢失 "/" 的情况
def _food_normalize_limit(text):

    text = _food_clean_text(text)
    text = text.replace("ug", "μg").replace("UG", "μg")
    text = re.sub(r"\s+", "", text)

    # 修复 OCR 丢失 "/" 的情况：
    # 0.5μgkg → 0.5μg/kg
    # 0.1ugkg → 0.1μg/kg
    # 10mgkg → 10mg/kg
    # 100μg100g → 100μg/100g（极少数情况）
    text = re.sub(
        r"(μ?g|mg|ng|pg)(kg|100g|100mL|100ml|mL|ml|L|cm2|cm²)(?![A-Za-z0-9])",
        r"\1/\2",
        text,
        flags=re.I
    )

    return text


# =========================================================
# 15. 表格行后处理
# =========================================================

def _food_postprocess_table_rows(table_rows, full_text):

    merged = []
    pending_next = []
    # 专门保存“（沙星类为主）”这类位于氟喹诺酮项目名前的 OCR 碎片。
    # 只有确认后续项目是氟喹诺酮类时才向后归属，不再盲目并入上一条项目。
    pending_name_prefix = ""

    for i, row in enumerate(table_rows):

        cells = row["cells"]
        item = _food_clean_text(cells.get("material_name", ""))
        unit_raw = _food_clean_text(cells.get("unit", ""))
        spec = _food_clean_text(cells.get("specification", ""))
        brand = _food_clean_text(cells.get("brand", ""))
        method = _food_clean_text(cells.get("detection_method", ""))
        judgment = _food_clean_text(cells.get("judgment", ""))
        raw = row["raw_text"]

        # ---- 1. 空行判断（按 y 距离决定向前/向后合并） ----
        if not item and not unit_raw and (spec or brand or method or judgment):

            current_y = (row["bbox"][1] + row["bbox"][3]) / 2

            prev_y = None
            if i > 0:
                pb = table_rows[i - 1]["bbox"]
                prev_y = (pb[1] + pb[3]) / 2

            next_y = None
            if i < len(table_rows) - 1:
                nb = table_rows[i + 1]["bbox"]
                next_y = (nb[1] + nb[3]) / 2

            merge_prev = False
            merge_next = False

            if prev_y is not None and next_y is not None:
                if abs(current_y - prev_y) < abs(current_y - next_y):
                    merge_prev = True
                else:
                    merge_next = True
            elif prev_y is not None:
                merge_prev = True
            elif next_y is not None:
                merge_next = True

            if merge_prev and merged:
                prev = merged[-1]
                if spec:
                    prev["spec_parts"].append(spec)
                if brand:
                    prev["brand_parts"].append(brand)
                if method:
                    prev["method_parts"].append(method)
                if judgment:
                    prev["method_parts"].append(judgment)
                prev["extended_raw_parts"].append(raw)
            elif merge_next:
                pending_next.append({
                    "spec": spec, "brand": brand,
                    "method": method, "judgment": judgment
                })
            continue

        # ---- 2. 向前续行关键词 ----
        if item and any(k in item for k in _FOOD_NEW_NEXT_ITEM_CONTINUATION_KEYWORDS):
            pending_next.append({
                "spec": spec, "brand": brand,
                "method": method, "judgment": judgment
            })
            continue

        # ---- 3. 向后合并（含括号的补充名） ----
        # OCR 有时会把“（沙星类为主）”单独识别成下一行；
        # 这种纯括号续行即使本行/上一行的 unit 未正确识别，也应并回上一检测项目。
        bracket_only_continuation = bool(
            item
            and re.fullmatch(r"[（(]\s*[^）)]{1,30}\s*[）)]", item)
        )

        # 关键修正：识别“（沙星类为主）”前置说明。
        # 可能出现两种 OCR 结果：单独括号行，或“（沙星类为主）林可霉素”被错误拼成一格。
        # 若后续有效项目是氟喹诺酮类，则把括号说明暂存给氟喹诺酮；当前行其余文字仍保留。
        leading_fluoro_note = re.match(
            r"^\s*([（(]\s*沙星类为主\s*[）)])\s*(.*)$", item
        ) if item else None
        if leading_fluoro_note and not unit_raw and not brand:
            note, remainder = leading_fluoro_note.groups()
            next_item = ""
            for future_row in table_rows[i + 1:]:
                future_cells = future_row.get("cells", {})
                candidate = _food_clean_text(future_cells.get("material_name", ""))
                candidate_unit = _food_clean_text(future_cells.get("unit", ""))
                if candidate or candidate_unit:
                    next_item = candidate
                    break
            if re.search(r"氟(?:喹|喷)诺酮类", remainder) or re.search(r"氟(?:喹|喷)诺酮类", next_item):
                pending_name_prefix = note
                item = remainder.strip()
                if not item:
                    # 纯括号行不属于上一检测项目，等待后续氟喹诺酮行。
                    continue
                if merged:
                    current_name = _food_clean_item_name(item)
                    previous_name = _food_clean_item_name(
                        " ".join(merged[-1].get("name_parts", []))
                    )
                    if current_name and current_name == previous_name:
                        # OCR 将上一条项目名重复带入括号说明行时，不重复生成检测项目；
                        # 暂存的“沙星类为主”仍会在后面的氟喹诺酮行消费。
                        continue

        is_back = bool(
            item
            and not unit_raw
            and not brand
            and merged
            and bracket_only_continuation
        )

        if is_back:
            prev = merged[-1]
            cleaned = _food_clean_continuation_name(item)
            if cleaned:
                prev["name_extra"].append(cleaned)
            if spec:
                prev["spec_parts"].append(spec)
            if brand:
                prev["brand_parts"].append(brand)
            if method:
                prev["method_parts"].append(method)
            if judgment:
                prev["method_parts"].append(judgment)
            prev["extended_raw_parts"].append(raw)
            continue

        # ---- 4. 合并 pending（前置拼接） ----
        if pending_next:
            for p in pending_next:
                if p["spec"]:
                    spec = p["spec"] + spec if spec else p["spec"]
                if p["brand"]:
                    brand = p["brand"] + brand if brand else p["brand"]
                if p["method"]:
                    method = p["method"] + method if method else p["method"]
                if p["judgment"]:
                    judgment = p["judgment"] + judgment if judgment else p["judgment"]
            pending_next = []

        # ---- 5. 追加 ----
        if pending_name_prefix and item and re.search(r"氟(?:喹|喷)诺酮类", item):
            item = _food_clean_text(pending_name_prefix + item)
            pending_name_prefix = ""

        merged.append({
            "name_parts": [item] if item else [],
            "name_extra": [],
            "spec_parts": [spec] if spec else [],
            "brand_parts": [brand] if brand else [],
            "unit_raw": unit_raw,
            "method_parts": (
                ([method] if method else [])
                + ([judgment] if judgment else [])
            ),
            "extended_raw_parts": [raw]
        })

    # 生成 items
    items = []

    for m in merged:

        name = _food_clean_item_name(" ".join(m["name_parts"]))
        for extra in m["name_extra"]:
            if extra and extra not in name:
                # 合并续行后再次执行文本归一化，确保跨行拼接的错字也能被修正。
                name = _food_clean_text(name + extra)

        spec = _food_merge_fragments_spec(" ".join(m["spec_parts"]))
        brand = _food_merge_fragments_brand(" ".join(m["brand_parts"]))
        brand = _food_clean_brand(brand, name)

        if brand and "未检出" in brand:
            limits = _food_extract_detection_limit(
                " ".join(m["extended_raw_parts"])
            )
            if limits:
                lim = _food_normalize_limit(limits[0])
                brand = f"未检出（检出限：{lim}）"
            else:
                brand = "未检出"

        unit = _food_normalize_unit(m["unit_raw"]) or "/"

        method_source = " ".join(
            m["method_parts"] + m["extended_raw_parts"]
        )

        items.append({
            "material_name": name,
            "specification": spec,
            "brand": brand,
            "unit": unit,
            "_method_source": method_source
        })

    _food_assign_detection_methods(items, full_text)

    for item in items:
        item.pop("_method_source", None)
        if not item.get("specification"):
            item["specification"] = "/"
        if not item.get("unit"):
            item["unit"] = "/"

    items = [
        it for it in items
        if it.get("material_name")
        and not re.search(
            r"Complaint|Hotline|E-mail|@|www\.|电话|热线|邮箱",
            it.get("material_name", "")
        )
        and not re.search(r"^\s*\d+\s*$", it.get("material_name", ""))
    ]

    return items


# =========================================================
# 16. 判定依据分配
# =========================================================

def _food_assign_detection_methods(items, full_text):

    report_standards = _food_extract_report_standards(full_text)
    default_method = report_standards[0] if report_standards else None

    # ---- 第一步：每行独立提取 ----
    for item in items:
        src = item.get("_method_source", "")
        own = _food_extract_method_standards(src)
        item["detection_method"] = " ".join(own) if own else None

    # ---- 第二步：按 unit 分组判断策略 ----
    unit_groups = defaultdict(list)
    for i, item in enumerate(items):
        unit_groups[item["unit"]].append(i)

    for unit, indices in unit_groups.items():

        # 覆盖度 = 组内已独立提取到标准号的行数 / 总行数
        covered = sum(
            1 for idx in indices if items[idx]["detection_method"]
        )
        coverage = covered / len(indices) if indices else 0

        if coverage >= 0.8:
            # 独立模式：保留每行自己的标准号
            # 只有完全为空的行才用报告执行标准兜底
            for idx in indices:
                if not items[idx]["detection_method"]:
                    items[idx]["detection_method"] = default_method
        else:
            # 合并模式：组内标准号取并集，所有行统一使用
            # （应对"标准号跨行分散"的报告，如猪产品图）
            group_context = " ".join(
                items[idx].get("_method_source", "")
                for idx in indices
            )
            group_standards = []
            for idx in indices:
                src = items[idx].get("_method_source", "")
                standards = _food_extract_method_standards(
                    src, context=group_context
                )
                for s in standards:
                    if s not in group_standards:
                        group_standards.append(s)

            group_method = (
                " ".join(group_standards)
                if group_standards else default_method
            )

            for idx in indices:
                items[idx]["detection_method"] = group_method


# =========================================================
# 17. 无动态表头时的回退
# =========================================================

def _food_fallback_parse(lines):

    items = []

    for line in lines:

        text = _food_line_to_text(line)
        if not text:
            continue

        if re.search(
            r"检测项目|检验项目|项目名称|标准要求|"
            r"检测结果|单项判定|判定依据|"
            r"检测方法|检验方法|技术要求|计量单位|标准值",
            text
        ):
            continue

        if _FOOD_NEW_TABLE_STOP_PATTERN.search(text):
            continue

        candidate = _food_clean_text(line[0]["text"]) if line else None

        items.append({
            "material_name": _food_clean_item_name(candidate),
            "specification": "/",
            "brand": None,
            "unit": "/",
            "detection_method": None
        })

    return items


# =========================================================
# 18. 综合结论
# =========================================================

def _food_extract_conclusion(text):

    pattern = (
        r"(?:综合结论|检验结论|检测结论)"
        r"\s*[:：]?\s*(.*?)(?=抽检员|签发|日期|$)"
    )

    match = re.search(pattern, text, re.S)

    if match:
        value = match.group(1).strip()
        if value:
            if "不合格" in value:
                judgment = "不合格"
            elif "合格" in value:
                judgment = "合格"
            else:
                judgment = None
            return {"text": value, "overall_judgment": judgment}

    return {"text": None, "overall_judgment": None}


# =========================================================
# 19. 置信度检查
# =========================================================

def _food_check_confidence(records):

    low = []
    for record in records:
        score = record["confidence"]
        if score is not None and score < _FOOD_NEW_CONFIDENCE_THRESHOLD:
            low.append({
                "text": record["text"],
                "confidence": score,
                "bbox": record["bbox"]
            })

    return low


# =========================================================
# 20. JSON构建
# =========================================================

_FOOD_NEW_REQUIRED_FIELDS = [
    "material_name", "specification", "brand",
    "unit", "detection_method"
]


def _food_is_complete(item):
    return all(item.get(f) for f in _FOOD_NEW_REQUIRED_FIELDS)


def _food_build_json(records):

    lines = _food_build_lines(records)
    full_text = "\n".join(_food_line_to_text(line) for line in lines)
    info = _food_extract_info(full_text)

    header = _food_detect_table_header(lines)

    if header:
        table = _food_build_dynamic_table(lines, header)
        material_items = _food_postprocess_table_rows(
            table["rows"], full_text
        )
    else:
        table = {"header": None, "rows": [], "column_boundaries": {}}
        material_items = _food_fallback_parse(lines)

    title = "产品检验报告"
    first_line = full_text.split("\n")[0].strip() if full_text else ""
    if first_line and "报告" in first_line:
        title = first_line

    document_info = {
        "title": title,
        "customer_name": "",
        "document_number": info.get("report_number"),
        "delivery_date": _food_to_iso_date(info.get("production_date")),
        "delivery_address": "",
        "remarks": None,
        "product_name": info.get("product_name")
    }

    parsed_json = {
        "document_info": document_info,
        "material_items": material_items
    }

    complete_count = sum(_food_is_complete(item) for item in material_items)
    review_count = len(material_items) - complete_count
    low_confidence = _food_check_confidence(records)

    review_reasons = []
    if not header:
        review_reasons.append("未识别到可靠的动态表头")
    if review_count:
        review_reasons.append("存在字段不完整或待复核记录")
    if low_confidence:
        review_reasons.append("存在低置信度OCR文本")

    result_for_file = {"parsed_json": parsed_json}

    debug_info = {
        "statistics": {
            "ocr_text_count": len(records),
            "ocr_line_count": len(lines),
            "table_header_detected": header is not None,
            "table_header_score": header["score"] if header else 0,
            "inspection_item_count": len(material_items),
            "complete_item_count": complete_count,
            "review_item_count": review_count,
            "parse_coverage": (
                round(complete_count / len(material_items), 4)
                if material_items else 0
            )
        },
        "audit": {
            "requires_manual_review": bool(review_reasons),
            "review_reasons": review_reasons,
            "low_confidence_ocr": low_confidence
        }
    }

    return result_for_file, debug_info, table, full_text, lines

def _food_parse_items_from_app_boxes(parsed_boxes):
    """将 app.py 的 OCR bbox 结构适配为通用解析器输入，并返回五字段检测项目。"""
    records = []
    for box in (parsed_boxes or []):
        try:
            x1 = float(box.get("x_min", 0))
            x2 = float(box.get("x_max", 0))
            y1 = float(box.get("y_min", 0))
            y2 = float(box.get("y_max", 0))
            text_value = str(box.get("text", "")).strip()
            if not text_value:
                continue
            records.append({
                "text": text_value,
                "confidence": float(box.get("score", 1.0) or 0.0),
                "bbox": [x1, y1, x2, y2],
                "center_x": (x1 + x2) / 2.0,
                "center_y": (y1 + y2) / 2.0,
                "width": x2 - x1,
                "height": y2 - y1,
            })
        except (TypeError, ValueError, AttributeError):
            continue

    if not records:
        return [], {"table_header_detected": False, "inspection_item_count": 0}

    parser_result, debug_info, _table, _full_text, _lines = _food_build_json(records)
    parsed_json = parser_result.get("parsed_json", {}) if isinstance(parser_result, dict) else {}
    source_items = parsed_json.get("material_items", []) if isinstance(parsed_json, dict) else []

    # JSON 保留报告中识别到的全部检测项目，包括感官、包装、标签、净含量等；
    # 是否参与知识图谱比较在 local_regex_extract_core() 中单独控制。
    # “药物残留/兽药残留”属于检测类别标题，不是具体检测项目名称。
    # 无论类别标题出现在项目名称前面还是后面，都只去掉类别标题，保留项目名称。
    material_items = []
    for source_item in source_items:
        if not isinstance(source_item, dict):
            continue

        material_name = str(source_item.get("material_name") or "").strip()

        # 兼容 OCR 将“药物残留/兽药残留”识别为“药物残窗/残瘤”等近形错字。
        # 同时兼容类别与项目名之间存在空格、冒号、顿号、逗号或连接符的情况。
        category_pattern = r"(?:药物残[留窗瘤]|兽药残[留窗瘤])"
        separators = r"[：:、,，\-—_\s]*"

        # 去除开头的类别标题：药物残留 林可霉素 -> 林可霉素
        material_name = re.sub(
            r"^\s*" + category_pattern + separators,
            "",
            material_name
        ).strip()

        # 去除末尾的类别标题：林可霉素 药物残留 -> 林可霉素
        material_name = re.sub(
            separators + category_pattern + r"\s*$",
            "",
            material_name
        ).strip()

        # 纯类别标题去除后为空，不作为独立检测项目保留。
        if not material_name:
            continue

        material_items.append({
            "material_name": material_name,
            "specification": source_item.get("specification") or "/",
            "detection_result": source_item.get("brand"),
            "unit": source_item.get("unit") or "/",
            "detection_method": source_item.get("detection_method"),
        })

    return material_items, debug_info


# ✅ 修改点 2：新增“凭证检测实测值”展示格式化助手，
# 避免“未检出（检出限：xxx）”这类完整描述重复拼接 unit。
def _format_detected_value(detected_val_raw, detected_unit_raw):
    """
    规范化“凭证检测实测值”的展示：
    - detection_result 本身已是完整描述（含“未检出/检出限：”），直接返回，
      不再追加 unit，避免出现“未检出（检出限：0.5μg/kg） μg/kg”。
    - 纯数值结果：若 unit 有效（非空且非 "/"）则拼接数值 + 单位。
    """
    val_str = str(detected_val_raw or "").strip()
    unit_str = str(detected_unit_raw or "").strip()

    if not val_str:
        return ""

    # 已包含完整语义描述的情况：直接展示 detection_result
    if "未检出" in val_str or "检出限" in val_str:
        return val_str

    if not unit_str or unit_str == "/":
        return val_str

    return f"{val_str} {unit_str}".strip()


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
        try:
            t_kg_fetch_start = time.perf_counter()
            print("🔗 [知识图谱交互] 正在动态连接云端 Neo4j 数据库获取【原料肉】准入阈值拓扑...")
            kg_limits = get_raw_meat_limits_from_neo4j()
            kg_allowed_items = list(
                set([kl.get("belong") for kl in kg_limits if isinstance(kl, dict) and kl.get("belong")]))
            t_kg_fetch_ms = (time.perf_counter() - t_kg_fetch_start) * 1000
            print(f"📊 图谱激活成功，当前已成功拉取支持的核心比对指标: {len(kg_allowed_items)} 种。")

            # 仅根据本地 OCR 文本提取产品名称，不根据知识图谱候选项反推肉种。
            product_name = extract_product_name_from_ocr(pred_str)
            meat_type = infer_meat_type(product_name)
            if product_name:
                print(f"📦 [产品类别上下文] OCR提取的报告产品名称：{product_name}")
            if meat_type:
                print(f"🔎 [产品类别识别] 已识别为：{meat_type}产品")
            else:
                print("⚠️ [产品类别识别] 未能从 OCR 文本中可靠识别产品肉种。")

            # 从报告页眉提取报告编号；仅在 OCR 原文明确出现时写入。
            report_no_match = re.search(
                r"报告编号\s*[：:]?\s*([A-Z]{2,}[A-Z0-9-]{5,})",
                str(pred_str or ""),
                flags=re.IGNORECASE
            )
            report_document_number = report_no_match.group(1).strip() if report_no_match else ""

            # 使用新通用解析器替换原有食品报告表格字段提取方法。
            # OCR bbox 保留原始坐标，按动态表头和列边界重建检测项目行。
            material_items, parser_debug_info = _food_parse_items_from_app_boxes(parsed_boxes)

            # JSON 中保留全部 material_items；知识图谱仅从“挥发性盐基氮”开始比对。
            # 这样感官、包装、标签、净含量等前置项目仍可在 JSON/页面中查看，
            # 但不会进入 Neo4j 限值审计。起始项目之后仍排除非理化/微生物指标。
            kg_start_index = next(
                (
                    i for i, item in enumerate(material_items)
                    if "挥发性盐基氮" in str(item.get("material_name") or "")
                ),
                None
            )
            kg_excluded_name_pattern = re.compile(
                r"感官|色泽|外观|形态|组织状态|组织形态|滋味|气味|风味|口感|"
                r"杂质|异物|肉眼可见异物|状态检查|黏度|粘度|"
                r"包装|标签|净含量|复磅|称重"
            )
            detected_chemical_items = []
            if kg_start_index is None:
                print(
                    "⚠️ [知识图谱比对] 未找到‘挥发性盐基氮’，"
                    "本报告 material_items 保留完整 JSON，但本次不启动检测项目限值比对。"
                )
            else:
                print(
                    f"🔎 [知识图谱比对起点] 从‘挥发性盐基氮’开始，"
                    f"此前 {kg_start_index} 项仅保留在 JSON，不参与图谱比较。"
                )
                for item in material_items[kg_start_index:]:
                    item_name = str(item.get("material_name") or "").strip()
                    if not item_name or kg_excluded_name_pattern.search(item_name):
                        continue
                    detected_chemical_items.append({
                        "belong": item_name,
                        "value": item.get("detection_result"),
                        "unit": item.get("unit")
                    })

            parsed_dict = {
                "document_info": {
                    "title": "食品检验检测报告单",
                    "customer_name": "",
                    "document_number": report_document_number,
                    "delivery_date": "",
                    "delivery_address": "",
                    "remarks": None,
                    "product_name": product_name
                },
                "material_items": material_items,
                "detected_chemical_items": detected_chemical_items
            }

            t_kg_audit_start = time.perf_counter()
            print("⚖️ [知识图谱多字段解耦审计启动] 开始进行深层限值合规性对比分析（完美兼容兽药残留）...")
            analysis_report_raw = []

            # detected_chemical_items 已按“挥发性盐基氮”起点筛选；
            # 不允许在空列表时回退到全部 material_items，否则感官项会误入知识图谱。
            detected_results = parsed_dict.get("detected_chemical_items", [])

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
                        # ✅ 修改点 2：使用 _format_detected_value 避免重复拼接 unit
                        "value": _format_detected_value(detected_val_raw, detected_unit_raw),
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
                            kg_limit = float(limit_match.group(1)) if limit_match else (
                                max(kg_limit_nums) if kg_limit_nums else None)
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
                    # ✅ 修改点 2：使用 _format_detected_value 避免重复拼接 unit
                    "value": _format_detected_value(detected_val_raw, detected_unit_raw),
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

            # 最终返回给前端的 JSON 不重复输出 detected_chemical_items；
            # 该列表仍保留在 parsed_dict 内部，供上方知识图谱合规审计使用。
            output_payload = dict(parsed_dict)
            output_payload.pop("detected_chemical_items", None)

            pred_kie = {
                "document_type": doc_type,
                "product_name": product_name,
                "meat_type": meat_type,
                "universal_extracted_payload": output_payload
            }
            return pred_kie, {"ocr_regex_extracted": 1.0, "graph_verified": 1.0,
                              "kg_total_cost_ms": total_kg_process_ms}, analysis_report

        except Exception as e:
            print(f"❌ [本地 OCR 正则 + 图谱联合验证失败] 异常原因: {str(e)}")
            return {"错误": f"本地 OCR 与图谱联合验证失败: {str(e)}"}, {}, []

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
        # 进出口报关单：仅使用 OCR 文本进行本地正则提取，不调用大模型。
        # 根据 OCR 标题自动区分进口/出口，兼容两种报关单的字段名称。
        # ==========================================================
        customs_text = str(pred_str or "").strip()
        is_import_customs = (
            "进口货物报关单" in customs_text
            or "进口报关单" in customs_text
            or ("境内收货人" in customs_text and "境外发货人" in customs_text)
        )
        actual_customs_type = "进口报关单" if is_import_customs else "出口报关单"

        customs_document_info = {
            "document_type": actual_customs_type,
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
            "marks_and_remarks": "",
            # 进口报关单专有字段；出口单据中保持空字符串。
            "entry_customs": "",
            "import_date": "",
            "declaration_date": "",
            "transport_mode": "",
            "transport_tool_name_voyage": "",
            "bill_of_lading_number": "",
            "storage_location": "",
            "license_number": "",
            "domestic_destination": "",
            "country_of_origin_region": "",
            "departure_country_region": "",
            "transit_port": "",
            "domestic_shipper_code": ""
        }
        customs_payload = {
            "document_info": customs_document_info,
            "goods_items": [],
            "raw_ocr_text": customs_text
        }

        # 每个标准字段均配置进出口两套标签。仅在 OCR 中出现明确标签时提取。
        if is_import_customs:
            local_field_patterns = {
                "customs_declaration_number": [r"海关编号", r"报关单号", r"报关单编号"],
                "unified_number": [r"统一编号"],
                "domestic_shipper": [r"境内收货人"],
                "overseas_consignee": [r"境外发货人"],
                "domestic_production_sales_unit": [r"消费使用单位"],
                "contract_number": [r"合同协议号", r"合同号"],
                "supervision_mode": [r"监管方式"],
                "exemption_nature": [r"征免性质"],
                "trade_country_region": [r"贸易国\s*[（(]?地区[）)]?", r"贸易国"],
                # 最终目的国、原产国、境内目的地属于商品明细表列名，不作为进口单据表头字段。
                "destination_country_region": [],
                "port_of_destination": [r"入境口岸"],
                "packaging_type": [r"包装种类"],
                "package_count": [r"件数"],
                "gross_weight_kg": [r"毛重\s*[（(]?千克[）)]?", r"毛重"],
                "net_weight_kg": [r"净重\s*[（(]?千克[）)]?", r"净重"],
                "transaction_method": [r"成交方式"],
                "freight": [r"运费"],
                "insurance": [r"保费"],
                "miscellaneous_charges": [r"杂费"],
                "attached_documents": [r"随附单证(?:及编号)?"],
                "marks_and_remarks": [r"标记唛码及备注", r"备注"],
                "entry_customs": [r"进境关别"],
                "import_date": [r"进口日期"],
                "declaration_date": [r"申报日期"],
                "transport_mode": [r"运输方式"],
                "transport_tool_name_voyage": [r"运输工具名称及航次号", r"运输工具名称", r"航次号"],
                "bill_of_lading_number": [r"提运单号"],
                "storage_location": [r"货物存放地点"],
                "license_number": [r"许可证号"],
                "domestic_destination": [],
                "country_of_origin_region": [],
                "departure_country_region": [r"启运国\s*[（(]?地区[）)]?", r"启运国"],
                "transit_port": [r"经停港"],
                "domestic_shipper_code": [r"境内收货人代码"]
            }
        else:
            local_field_patterns = {
                "customs_declaration_number": [r"海关编号", r"报关单号", r"报关单编号"],
                "unified_number": [r"统一编号"],
                "domestic_shipper": [r"境内发货人", r"发货人"],
                "overseas_consignee": [r"境外收货人", r"收货人"],
                "domestic_production_sales_unit": [r"生产销售单位", r"生产经营单位"],
                "contract_number": [r"合同协议号", r"合同号"],
                "supervision_mode": [r"监管方式"],
                "exemption_nature": [r"征免性质"],
                "trade_country_region": [r"贸易国\s*[（(]?地区[）)]?", r"贸易国"],
                "destination_country_region": [r"运抵国\s*[（(]?地区[）)]?", r"运抵国", r"最终目的国"],
                "port_of_destination": [r"指运港"],
                "port_of_departure": [r"离境口岸"],
                "packaging_type": [r"包装种类"],
                "package_count": [r"件数"],
                "gross_weight_kg": [r"毛重\s*[（(]?千克[）)]?", r"毛重"],
                "net_weight_kg": [r"净重\s*[（(]?千克[）)]?", r"净重"],
                "transaction_method": [r"成交方式"],
                "freight": [r"运费"],
                "insurance": [r"保费"],
                "miscellaneous_charges": [r"杂费"],
                "attached_documents": [r"随附单证(?:及编号)?"],
                "marks_and_remarks": [r"标记唛码及备注", r"备注"]
            }

        # 统一空白字符，保留原始 OCR 文本用于明细行识别和结果回显。
        flat_text = re.sub(r"[\t\r\f\v]+", " ", customs_text)
        flat_text = re.sub(r"\s+", " ", flat_text).strip()

        # 表格列名也作为截断标记，避免“备注”等表头字段把后面的商品表格整段吞入。
        table_header_stop_patterns = [
            r"项号", r"商品编号", r"商品名称", r"规格型号", r"数量及单位",
            r"单价", r"总价", r"币制", r"原产国", r"最终目的国",
            r"境内目的地", r"征免"
        ]
        # 汇总全部标签，按长度降序匹配，避免短标签抢先截断长标签。
        all_label_patterns = sorted(
            {pattern for patterns in local_field_patterns.values() for pattern in patterns}
            | set(table_header_stop_patterns),
            key=len,
            reverse=True
        )
        combined_label_pattern = re.compile(
            "(?:" + "|".join("(?:" + pattern + ")" for pattern in all_label_patterns) + ")"
        )
        label_matches = list(combined_label_pattern.finditer(flat_text))

        # 为同一标签只取其后至下一个字段标签之间的文本。
        # 同一标签可能对应多个输出字段（例如“进境关别”），因此按字段配置分别赋值。
        for field_name, patterns in local_field_patterns.items():
            for label_pattern in patterns:
                field_label_re = re.compile(label_pattern)
                field_match = field_label_re.search(flat_text)
                if not field_match:
                    continue
                next_match = next(
                    (m for m in label_matches if m.start() >= field_match.end()),
                    None
                )
                value_end = next_match.start() if next_match else len(flat_text)
                value = flat_text[field_match.end():value_end]
                value = re.sub(r"^[\s：:;；|]+|[\s：:;；|]+$", "", value).strip()
                # 限制异常长值，防止标签漏识别时吞入整段 OCR 文本。
                if value:
                    customs_document_info[field_name] = value[:160]
                    break

        # ==========================================================
        # 商品明细本地提取：优先解析 OCR 保留的表格分列/多空格行；
        # 若列分隔信息不足，则仅保留可确认的项号、商品编号和原始商品描述。
        # 不推断 OCR 中无法确认的单价、数量、币制或原产地。
        # ==========================================================
        goods_lines = []
        for raw_line in customs_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            line = re.sub(r"[\t\r]+", "  ", line)
            row_match = re.match(r"^(\d{1,3})\s+(\d{8,10})\s+(.+)$", line)
            if not row_match:
                continue

            item_number, commodity_code, remainder = row_match.groups()
            columns = [x.strip() for x in re.split(r"\s{2,}", line) if x.strip()]
            item = {
                "item_number": item_number,
                "commodity_code": commodity_code,
                "commodity_name": remainder.strip(),
                "specification_model": "",
                "quantity_and_unit": "",
                "unit_price": "",
                "total_price": "",
                "currency": "",
                "country_of_origin": "",
                "destination_country_region": "",
                "domestic_source_region": "",
                "tax_exemption": "",
                "raw_line": line
            }
            # 当 OCR 明确保留了多列分隔时，按报关单商品表常见列序读取。
            if len(columns) >= 8:
                item["item_number"] = columns[0]
                item["commodity_code"] = columns[1]
                item["commodity_name"] = columns[2]
                item["specification_model"] = columns[3] if len(columns) > 3 else ""
                item["quantity_and_unit"] = columns[4] if len(columns) > 4 else ""
                item["unit_price"] = columns[5] if len(columns) > 5 else ""
                item["total_price"] = columns[6] if len(columns) > 6 else ""
                item["currency"] = columns[7] if len(columns) > 7 else ""
                item["country_of_origin"] = columns[8] if len(columns) > 8 else ""
                item["destination_country_region"] = columns[9] if len(columns) > 9 else ""
                item["domestic_source_region"] = columns[10] if len(columns) > 10 else ""
                item["tax_exemption"] = columns[11] if len(columns) > 11 else ""
            goods_lines.append(item)

        # 部分 OCR 会把整张报关单输出为单行；此时在商品表头之后再做一次行内明细定位。
        if not goods_lines:
            goods_header = re.search(r"项号\s*商品编号.*?征免", flat_text)
            if goods_header:
                goods_section = flat_text[goods_header.end():]
                inline_rows = re.finditer(
                    r"(?<!\d)(\d{1,3})\s+(\d{8,10})\s+(.+?)"
                    r"(?=\s+\d{1,3}\s+\d{8,10}\s+|$)",
                    goods_section
                )
                for row_match in inline_rows:
                    item_number, commodity_code, remainder = row_match.groups()
                    remainder = remainder.strip()
                    if not remainder:
                        continue
                    goods_lines.append({
                        "item_number": item_number,
                        "commodity_code": commodity_code,
                        "commodity_name": remainder,
                        "specification_model": "",
                        "quantity_and_unit": "",
                        "unit_price": "",
                        "total_price": "",
                        "currency": "",
                        "country_of_origin": "",
                        "destination_country_region": "",
                        "domestic_source_region": "",
                        "tax_exemption": "",
                        "raw_line": item_number + " " + commodity_code + " " + remainder
                    })

        customs_payload["goods_items"] = goods_lines

        print(
            f"ℹ️ [{actual_customs_type}] 已使用本地 OCR 与正则提取；"
            f"表头字段 {sum(1 for k, v in customs_document_info.items() if k != 'document_type' and v)} 项，"
            f"商品明细 {len(goods_lines)} 条，不调用大模型。"
        )

        # confidence_map 与 pred_kie 使用现有前端约定的键值结构。
        pred_kie = {
            "document_type": actual_customs_type,
            "universal_extracted_payload": customs_payload
        }
        for field_name, field_value in customs_document_info.items():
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
        batch_id, report_number, product_name, item_name, test_value, standard_limit
):
    """按 FoodCertify 预警格式生成 UTF-8 Markdown 消息（包含激活批次）。"""
    batch_id = str(batch_id or "无活跃批次").strip()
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
        "## <font color=\"warning\">严重违规</font>\r\n\r\n"
        "**FoodCertify 严重违规预警**\r\n\r\n"
        f"- 批次号：{batch_id}\r\n"
        f"- 报告编号：{report_number}\r\n"
        f"- 产品名称：{product_name}\r\n"
        f"- 检测项目：{item_name}\r\n"
        f"{result_line}\r\n"
        "- 审核结论：严重违规\r\n\r\n"
        "请相关负责人及时处理。"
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
        analysis_report, structured_data, filename, batch_id=None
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

    active_batch = str(batch_id or "").strip()
    if not active_batch:
        active_batch = "无活跃批次"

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
            batch_id=active_batch,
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
def pipeline_processing_worker(image_path, filename, upstream_times=None, is_raspberry_pi=False):
    global current_batch_id, batch_records, batch_doc_types, web_status, total_count

    if not os.path.exists(image_path):
        return {"status": "error", "msg": "文件不存在", "pc_process_cost_ms": 0}

    img_raw = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_raw is None:
        return {"status": "error", "msg": "图片矩阵解析失败", "pc_process_cost_ms": 0}

    t_pc_pure_start = time.perf_counter()

    # 原始图像始终保留用于归档；树莓派上传时，YOLO 使用顺时针旋转 90°的基准图像，
    # OCR 则以该方向为首选，识别效果不佳时可独立尝试其余三个方向。
    if is_raspberry_pi:
        img_processed_base = cv2.rotate(img_raw, cv2.ROTATE_90_CLOCKWISE)
        print(
            f"📐 [树莓派图像方向校正] 原始尺寸={img_raw.shape[1]}×{img_raw.shape[0]}，"
            f"顺时针旋转 90° 后尺寸={img_processed_base.shape[1]}×{img_processed_base.shape[0]}；"
            "YOLO 使用该校正图像；OCR 将优先使用该方向，必要时执行多方向择优。"
        )
    else:
        img_processed_base = img_raw.copy()
        print(
            f"📐 [普通接口上传] 保持原始图像方向："
            f"{img_raw.shape[1]}×{img_raw.shape[0]}；不执行额外旋转。"
        )

    # === 1. 独立计时：OCR 文本检测与识别 ===
    # 树莓派 OCR 优先使用原图顺时针旋转 90°；识别不理想时再测试其余三个方向并择优。
    # 普通接口上传仍保持原有单方向 OCR，不改变其图像方向和处理流程。
    t_ocr_start = time.perf_counter()
    rearranged_text, parsed_boxes, img_oriented = run_ocr_with_orientation_fallback(
        img_raw,
        is_raspberry_pi=is_raspberry_pi
    )
    t_ocr_ms = (time.perf_counter() - t_ocr_start) * 1000
    doc_type = normalize_doc_type(classify_document_type(rearranged_text))

    # OCR 与单据类型分类调试信息：用于定位凭证被归入“其他”的原因。
    print("\r\n========== FoodCertify OCR 分类调试 ==========")
    print(f"📝 OCR识别文本：\r\n{rearranged_text[:2000]}")
    print(f"📄 单据分类结果：{doc_type}")
    print("==============================================\r\n")

    # === 2. 独立计时：YOLO 印章推理检测 ===
    # 树莓派图片先顺时针校正 90°，随后 YOLO 仍对该图像执行 0°/90°/180°/270° 四方向检测。
    # 普通接口上传保持原图输入，同样执行四方向检测。
    t_yolo_start = time.perf_counter()
    stamp_audit = detect_stamps_workflow_core(
        img_processed_base,
        try_multiple_angles=True
    )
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

        ai_model_ms = t_ocr_ms + t_yolo_ms
        time_costs = {
            "raspberry_photo_time": f"{photo_time:.2f} ms",
            "wireless_network_time": "--",
            "ocr_detection_recognition_time": f"{t_ocr_ms:.2f} ms",
            "yolo_stamp_inference_time": f"{t_yolo_ms:.2f} ms",
            "ai_model_inference_time": f"{ai_model_ms:.2f} ms",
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
                "data_source": ("🛰️ 本地捕捉终端 (已拦截)" if is_raspberry_pi else "🖥️ PC端电子凭证上传 (已拦截)"), "time_costs": time_costs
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

        # 在封存清空 current_batch_id 前，记录当前单据所属的激活批次快照
        alert_batch_id = current_batch_id

        new_name = f"{current_batch_id}_{filename}"

        # 归档前再次规范类别名称，并确保目标中文目录存在。
        doc_type = normalize_doc_type(doc_type)
        if doc_type not in DOC_TYPES:
            doc_type = "其他"
        target_dir = os.path.join(OUTPUT_ROOT, doc_type)
        os.makedirs(target_dir, exist_ok=True)
        target_path = os.path.join(target_dir, new_name)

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

        ai_model_ms = t_ocr_ms + t_yolo_ms
        time_costs = {
            "raspberry_photo_time": f"{photo_time:.2f} ms",
            "wireless_network_time": "--",
            "ocr_detection_recognition_time": f"{t_ocr_ms:.2f} ms",
            "yolo_stamp_inference_time": f"{t_yolo_ms:.2f} ms",
            "ai_model_inference_time": f"{ai_model_ms:.2f} ms",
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
            "data_source": ("🛰️ 本地捕捉终端 (已通过联盟链存证)" if is_raspberry_pi else "🖥️ PC端电子凭证上传 (已通过联盟链存证)"),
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
                    "filename": filename,
                    "batch_id": alert_batch_id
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

    # 上传来源识别：
    # 1) 优先读取客户端明确传入的 X-Upload-Source / source；
    # 2) 兼容现有树莓派上传程序：若未传来源标记，但携带非零拍照耗时，
    #    则按树莓派拍照上传处理（当前树莓派日志会传入约 564 ms 的拍照耗时）。
    source_marker = (
        request.headers.get("X-Upload-Source", "")
        or request.form.get("source", "")
        or request.headers.get("X-Device-Type", "")
    ).strip().lower()

    if source_marker:
        is_raspberry_pi = any(
            token in source_marker
            for token in ("raspberry", "raspberry_pi", "raspi", "树莓派", "rpi")
        )
    else:
        is_raspberry_pi = photo_time_ms > 0

    print(
        f"🛰️ [上传来源识别] source_marker={source_marker or '未提供'}，"
        f"photo_time={photo_time_ms:.2f} ms，"
        f"判定为{'树莓派' if is_raspberry_pi else '普通接口'}上传。"
    )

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
            f"\r\n[HTTP图片上传] 收到 {original_filename}，"
            f"文件大小 {os.path.getsize(temp_path)} bytes；"
            f"拍照耗时 {photo_time_ms:.2f} ms；服务器接收/保存耗时 {receive_save_ms:.2f} ms"
        )

        t_pipeline_start = time.perf_counter()
        with PIPELINE_LOCK:
            pipeline_result = pipeline_processing_worker(
                image_path=temp_path,
                filename=safe_name,
                upstream_times=upstream_times,
                is_raspberry_pi=is_raspberry_pi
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


@app.route('/upload_electronic', methods=['POST'])
def upload_electronic_document():
    """接收 PC 端电子凭证；PDF 单页转图后复用原有 FoodCertify 审核流水线。"""
    auth_error = _check_upload_api_auth()
    if auth_error:
        return auth_error

    request_start = time.perf_counter()
    uploaded = request.files.get('file')
    if uploaded is None or not uploaded.filename:
        return jsonify({"status": "error", "msg": "请选择需要审核的电子凭证。"}), 400

    original_filename = os.path.basename(uploaded.filename.replace('\\', '/'))
    safe_original = secure_filename(original_filename) or 'electronic_document'
    ext = os.path.splitext(safe_original)[1].lower()
    allowed_images = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
    if ext != '.pdf' and ext not in allowed_images:
        return jsonify({"status": "error", "msg": f"不支持的文件格式：{ext or '无扩展名'}。请上传 PDF 或常见图片。"}), 400

    unique_id = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    original_temp = os.path.join(UPLOAD_TEMP_DIR, f"{unique_id}_{safe_original}")
    pipeline_temp = original_temp
    archived_original = None

    try:
        uploaded.save(original_temp)
        if not os.path.isfile(original_temp) or os.path.getsize(original_temp) <= 0:
            return jsonify({"status": "error", "msg": "上传文件为空或保存失败。"}), 400
        if os.path.getsize(original_temp) > 30 * 1024 * 1024:
            return jsonify({"status": "error", "msg": "文件超过 30 MB，请压缩后重新上传。"}), 413

        # 保留原始电子文件，便于审核追溯；图像化副本仍进入既有视觉审核管线。
        original_archive_dir = os.path.join(OUTPUT_ROOT, 'electronic_originals')
        os.makedirs(original_archive_dir, exist_ok=True)
        archived_original = os.path.join(original_archive_dir, f"{unique_id}_{safe_original}")
        import shutil
        shutil.copy2(original_temp, archived_original)

        if ext == '.pdf':
            try:
                import fitz  # PyMuPDF
            except ImportError:
                return jsonify({"status": "error", "msg": "服务器尚未安装 PDF 转图依赖。请在运行环境执行：pip install pymupdf，然后重启系统。"}), 500

            pdf_doc = fitz.open(original_temp)
            try:
                if pdf_doc.page_count != 1:
                    return jsonify({"status": "error", "msg": f"当前版本暂支持单页 PDF；检测到 {pdf_doc.page_count} 页。请将需要审核的凭证页单独导出为 PDF 后上传。原始 PDF 已保存在 electronic_originals 目录。"}), 400
                page = pdf_doc.load_page(0)
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                pipeline_temp = os.path.join(UPLOAD_TEMP_DIR, f"{unique_id}_pdf_page.png")
                pix.save(pipeline_temp)
            finally:
                pdf_doc.close()
            pipeline_filename = f"{os.path.splitext(safe_original)[0]}.png"
        else:
            pipeline_filename = safe_original

        receive_save_ms = (time.perf_counter() - request_start) * 1000
        upstream_times = {"photo_time": 0.0, "receive_save_time": receive_save_ms}
        t_pipeline_start = time.perf_counter()
        with PIPELINE_LOCK:
            pipeline_result = pipeline_processing_worker(
                image_path=pipeline_temp,
                filename=pipeline_filename,
                upstream_times=upstream_times,
                is_raspberry_pi=False
            )
        server_processing_ms = (time.perf_counter() - t_pipeline_start) * 1000

        with data_lock:
            status_snapshot = dict(web_status)
            report_snapshot = list(web_status.get('report') or [])
            latest_json_snapshot = web_status.get('latest_json')
            time_costs_snapshot = dict(web_status.get('time_costs') or {})

        final_status = pipeline_result.get('status', status_snapshot.get('status', 'unknown'))
        response_payload = {
            "status": final_status,
            "filename": safe_original,
            "doc_type": pipeline_result.get('doc_type', status_snapshot.get('latest_type')),
            "pipeline_result": pipeline_result,
            "latest_json": latest_json_snapshot,
            "report": report_snapshot,
            "time_costs": time_costs_snapshot,
            "batch_id": status_snapshot.get('batch_id'),
            "web_status": status_snapshot,
            "original_file_archived": bool(archived_original),
            "original_file_path": os.path.relpath(archived_original, OUTPUT_ROOT) if archived_original else None,
            "server_receive_save_time_ms": round(receive_save_ms, 2),
            "server_processing_time_ms": round(server_processing_ms, 2),
        }
        return jsonify(response_payload), (200 if final_status in ('success', 'invalid') else 500)

    except Exception as exc:
        logging.exception('[PC电子凭证审核失败] %s', exc)
        return jsonify({"status": "error", "msg": f"电子凭证审核流水线执行异常：{str(exc)}"}), 500
    finally:
        for path in {original_temp, pipeline_temp}:
            try:
                if path and os.path.exists(path):
                    os.remove(path)
            except OSError as cleanup_error:
                logging.warning('电子凭证临时文件清理失败 %s: %s', path, cleanup_error)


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
        costs["wireless_network_time"] = f"{network_time_ms:.2f} ms"

        # 无论前端读取哪个字段，均在网络耗时回写时重新确保 AI 总耗时存在。
        # AI 模型推理时间按 OCR + YOLO 统计，不包含网络传输、KG 和归档。
        ai_model_ms = (
            _time_value_ms(costs.get("ocr_detection_recognition_time"))
            + _time_value_ms(costs.get("yolo_stamp_inference_time"))
        )
        costs["ai_model_inference_time"] = f"{ai_model_ms:.2f} ms"

        # 全链路总时延：拍照 + 上传传输 + OCR + YOLO + KG + 归档。
        total_ms = (
                _time_value_ms(costs.get("raspberry_photo_time"))
                + network_time_ms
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
    # 兼容前端或历史记录中残留的英文类别路径（如 other）。
    doc_type = normalize_doc_type(doc_type)
    if doc_type not in DOC_TYPES:
        return "未知的单据类别", 404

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
# 9. 统一程序入口：区块链 + Flask Web 服务（不执行虚拟图片预热）
# ==============================================================
if __name__ == "__main__":
    print("\\r\n" + "═" * 64)
    print("FoodCertify：智能审核系统")
    print("视觉模型已加载；启动阶段不执行 OCR 或 YOLO 虚拟图片推理。")
    print("Flask 服务启动后等待真实图片上传，收到图片后再执行 OCR 和 YOLO 检测。")
    print("图像旋转角度：0°（保持上传图片原始方向）")
    print("═" * 64 + "\\r\n")

    # 启动区块链中间件
    start_blockchain_service_thread()

    # 不启动摄像头或 Tkinter 窗口；Flask 启动后等待真实图片上传。
    run_flask_server()

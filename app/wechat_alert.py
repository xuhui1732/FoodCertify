
# -*- coding: utf-8 -*-
"""
FoodCertify 企业微信群严重违规预警模块

正式运行版本：

触发规则：
1. 仅当审核结论包含“严重违规”或“不合格”时发送。
2. 合格、临界合格、无法评估等情况不发送。
3. 每个严重违规检测项目发送一条 Markdown 消息。
4. 使用 UTF-8 编码发送中文消息。
5. 报告编号、产品名称、检测项目、检测结果和标准限值
   均从 FoodCertify 实际审核结果中提取。
"""

import os
import json
import logging
import requests


# ============================================================
# 1. 企业微信群机器人配置
# ============================================================

# 从环境变量读取 Webhook
# Windows/Linux 均可通过环境变量 WECOM_WEBHOOK 配置
WECOM_WEBHOOK = os.getenv("WECOM_WEBHOOK", "").strip()

REQUEST_TIMEOUT = 10


# ============================================================
# 2. 严重违规判断
# ============================================================

def is_serious_violation(conclusion):
    """
    严格判断是否属于严重违规或不合格。

    触发：
        严重违规
        不合格

    不触发：
        合格
        临界合格
        无法评估
        人工确认
    """

    if not conclusion:
        return False

    conclusion = str(conclusion).strip()

    return (
        "严重违规" in conclusion
        or "不合格" in conclusion
    )


# ============================================================
# 3. 提取报告编号
# ============================================================

def get_report_number(structured_data, filename):
    """
    优先读取实际单据编号。
    如果没有提取到，则使用原始文件名作为追溯编号。
    不凭空生成报告编号。
    """

    if isinstance(structured_data, dict):

        payload = structured_data.get(
            "universal_extracted_payload", {}
        )

        if isinstance(payload, dict):

            document_info = payload.get(
                "document_info", {}
            )

            if isinstance(document_info, dict):

                for key in (
                    "document_number",
                    "report_number",
                    "检验报告编号",
                    "报告编号",
                    "单据编号"
                ):

                    value = document_info.get(key)

                    if value:
                        return str(value).strip()

    return os.path.splitext(
        os.path.basename(filename or "未知文件")
    )[0]


# ============================================================
# 4. 生成 Markdown 预警消息
# ============================================================

def generate_violation_message(
    report_number,
    product_name,
    item_name,
    test_value,
    kg_standard,
    conclusion
):
    """
    根据实际审核结果生成企业微信群 Markdown 预警消息。
    """

    report_number = str(report_number or "未知")
    product_name = str(product_name or "未知产品")
    item_name = str(item_name or "未知检测项目")
    test_value = str(test_value or "未获取")
    kg_standard = str(kg_standard or "未获取")
    conclusion = str(conclusion or "严重违规")

    content = (
        "## <font color=\"warning\">严重违规预警</font>\n\n"
        "**FoodCertify 食品安全审核预警**\n\n"
        f"- 报告编号：{report_number}\n"
        f"- 产品名称：{product_name}\n"
        f"- 检测项目：{item_name}\n"
        f"- 实际检测结果：{test_value}\n"
        f"- 知识图谱标准限值：{kg_standard}\n"
        f"- 审核结论：{conclusion}\n\n"
        "请相关质检人员及时核查并处理。"
    )

    return content


# ============================================================
# 5. 发送企业微信群 Markdown 消息
# ============================================================

def send_wechat_markdown(content):
    """
    通过企业微信群机器人发送 Markdown 消息。
    """

    if not WECOM_WEBHOOK:
        logging.error(
            "[FoodCertify预警] 未配置 WECOM_WEBHOOK，消息未发送。"
        )
        return False

    payload = {
        "msgtype": "markdown",
        "markdown": {
            "content": content
        }
    }

    try:

        # 显式使用 UTF-8 编码，避免中文乱码
        request_data = json.dumps(
            payload,
            ensure_ascii=False
        ).encode("utf-8")

        response = requests.post(
            WECOM_WEBHOOK,
            data=request_data,
            headers={
                "Content-Type": "application/json; charset=utf-8"
            },
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        if result.get("errcode") == 0:

            logging.info(
                "[FoodCertify预警] 企业微信群消息发送成功。"
            )

            return True

        logging.error(
            "[FoodCertify预警] 企业微信返回错误：%s",
            result
        )

        return False

    except requests.RequestException as exc:

        logging.exception(
            "[FoodCertify预警] 网络发送失败：%s",
            exc
        )

        return False

    except ValueError as exc:

        logging.exception(
            "[FoodCertify预警] 返回内容解析失败：%s",
            exc
        )

        return False


# ============================================================
# 6. FoodCertify 实际审核结果预警入口
# ============================================================

def send_foodcertify_violation_alerts(
    analysis_report,
    structured_data,
    filename
):
    """
    接收 FoodCertify 中 local_regex_extract_core()
    返回的真实审核结果。

    参数：
        analysis_report:
            实际检测项目审核结果列表。

        structured_data:
            实际结构化提取结果，包含产品名称及报告信息。

        filename:
            当前审核文件名。

    返回：
        成功发送的预警消息数量。
    """

    if not isinstance(analysis_report, list):
        logging.warning(
            "[FoodCertify预警] analysis_report 格式不正确。"
        )
        return 0

    if not analysis_report:
        logging.info(
            "[FoodCertify预警] 当前没有检测项目审核结果。"
        )
        return 0

    # --------------------------------------------------------
    # 读取真实产品名称
    # --------------------------------------------------------

    product_name = "未知产品"

    if isinstance(structured_data, dict):

        product_name = str(
            structured_data.get("product_name")
            or "未知产品"
        ).strip()

    # --------------------------------------------------------
    # 读取真实报告编号
    # --------------------------------------------------------

    report_number = get_report_number(
        structured_data,
        filename
    )

    sent_count = 0
    violation_count = 0

    # --------------------------------------------------------
    # 遍历实际审核结果
    # --------------------------------------------------------

    for item in analysis_report:

        if not isinstance(item, dict):
            continue

        conclusion = item.get("conclusion", "")

        # 仅严重违规或不合格项目触发预警
        if not is_serious_violation(conclusion):
            continue

        violation_count += 1

        # ----------------------------------------------------
        # 提取真实检测项目
        # ----------------------------------------------------

        item_name = str(
            item.get("item_name") or "未知检测项目"
        ).strip()

        # 去除知识图谱匹配展示后缀
        if " -> [" in item_name:
            item_name = item_name.split(
                " -> [", 1
            )[0].strip()

        # ----------------------------------------------------
        # 提取真实检测值
        # ----------------------------------------------------

        test_value = str(
            item.get("value") or "检测结果异常"
        ).strip()

        # ----------------------------------------------------
        # 提取知识图谱标准限值
        # ----------------------------------------------------

        kg_standard = str(
            item.get("kg_standard") or "未获取"
        ).strip()

        # ----------------------------------------------------
        # 生成预警消息
        # ----------------------------------------------------

        message = generate_violation_message(
            report_number=report_number,
            product_name=product_name,
            item_name=item_name,
            test_value=test_value,
            kg_standard=kg_standard,
            conclusion=conclusion
        )

        # ----------------------------------------------------
        # 发送企业微信群消息
        # ----------------------------------------------------

        if send_wechat_markdown(message):
            sent_count += 1

    logging.info(
        "[FoodCertify预警] 本次发现 %d 个严重违规项目，"
        "成功发送 %d 条预警消息。",
        violation_count,
        sent_count
    )

    return sent_count

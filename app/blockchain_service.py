from flask import Flask, request, jsonify
import requests
import hashlib
import json
import logging
import os
from datetime import datetime
from dotenv import load_dotenv

# 加载.env文件中的环境变量
load_dotenv()

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 创建Flask应用
app = Flask(__name__)

# 区块链相关配置（从.env文件读取或使用默认值）
WEBASE_FRONT_URL = os.getenv("WEBASE_FRONT_URL")
GROUP_ID = os.getenv("GROUP_ID")
USER1 = os.getenv("USER1")
CONTRACT_ADDRESS = os.getenv("CONTRACT_ADDRESS")
CONTRACT_NAME = os.getenv("CONTRACT_NAME")

# 尝试从环境变量中解析ABI，如果失败则使用默认值
try:
    CONTRACT_ABI = json.loads(os.getenv("CONTRACT_ABI", "[]"))
except json.JSONDecodeError:
    logger.warning("从环境变量解析ABI失败，使用默认ABI")
    CONTRACT_ABI = [
        {"inputs": [{"internalType": "string", "name": "hashData", "type": "string"}], "name": "addRecord",
         "outputs": [], "stateMutability": "nonpayable", "type": "function"},
        {"inputs": [], "name": "getRecordCount",
         "outputs": [{"internalType": "uint256", "name": "", "type": "uint256"}], "stateMutability": "view",
         "type": "function"},
        {"inputs": [{"internalType": "uint256", "name": "index", "type": "uint256"}], "name": "getRecord",
         "outputs": [{"internalType": "string", "name": "", "type": "string"}], "stateMutability": "view",
         "type": "function"}
    ]


# 计算数据哈希的函数
def calculate_hash(data):
    """
    计算数据的哈希值
    """
    try:
        # 将数据转换为JSON字符串
        if isinstance(data, dict):
            data_str = json.dumps(data, sort_keys=True)  # 排序确保一致性
        else:
            data_str = str(data)

        # 计算SHA-256哈希
        hash_object = hashlib.sha256(data_str.encode())
        hash_hex = "0x" + hash_object.hexdigest()

        logger.info(f"计算哈希成功: {hash_hex}")
        return hash_hex
    except Exception as e:
        logger.error(f"计算哈希失败: {e}")
        raise Exception(f"计算哈希失败: {str(e)}")


# API接口：计算数据哈希
@app.route('/api/calculate_hash', methods=['POST'])
def calculate_hash_api():
    """
    接收数据并计算哈希值
    """
    try:
        data = request.json
        if not data:
            return jsonify({'error': '请提供有效的数据'}), 400

        hash_value = calculate_hash(data)
        return jsonify({
            'success': True,
            'hash': hash_value,
            'message': '哈希计算成功'
        })
    except Exception as e:
        logger.error(f"计算哈希API错误: {e}")
        return jsonify({'error': str(e)}), 500


# API接口：将哈希上链
@app.route('/api/record_hash', methods=['POST'])
def record_hash_api():
    """
    将数据哈希记录到区块链
    """
    try:
        # 验证必要的配置
        if not all([CONTRACT_ADDRESS, USER1, CONTRACT_ABI]):
            logger.error("区块链配置不完整")
            return jsonify({'error': '区块链配置不完整，无法执行上链操作'}), 500

        # 从请求中获取数据或哈希
        data = request.json
        if not data:
            return jsonify({'error': '请提供有效的数据'}), 400

        # 如果直接提供了hash，使用它；否则计算哈希
        hash_value = data.get('hash', calculate_hash(data))

        # 准备上链请求
        url = f"{WEBASE_FRONT_URL}/trans/handle"
        payload = {
            "groupId": GROUP_ID,
            "user": USER1,
            "contractName": CONTRACT_NAME,
            "contractAddress": CONTRACT_ADDRESS,
            "funcName": "recordHash",
            "funcParam": [hash_value],
            "contractAbi": CONTRACT_ABI,
            "useCns": False
        }

        headers = {'Content-Type': 'application/json'}

        # 发送上链请求
        response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=10)
        response_data = response.json()
        logger.info(f"WeBASE响应状态码: {response.status_code}")
        logger.info(f"WeBASE完整响应: {json.dumps(response_data, ensure_ascii=False, indent=2)}")
        # 处理响应
        if isinstance(response_data, dict):
            # 检查多种成功情况：code=0 或 message="Success"
            message_value = response_data.get("message", "")
            if response_data.get("code") == 0 or message_value.lower() == "success":
                # 获取原始交易回执信息
                raw_receipt = response_data.get("data", {})

                # 构建基础交易回执
                transaction_receipt = {
                    "status": "SUCCESS",
                    "message": "Transaction executed successfully",
                    "timestamp": datetime.now().isoformat()
                }

                # 更全面地提取区块链返回的交易信息
                if isinstance(raw_receipt, dict):
                    # 提取所有可能的交易信息字段，包括嵌套结构
                    for key in raw_receipt:
                        transaction_receipt[key] = raw_receipt[key]

                # 特殊处理：如果响应中直接包含交易哈希等信息
                if "transactionHash" not in transaction_receipt and "transactionHash" in response_data:
                    transaction_receipt["transactionHash"] = response_data["transactionHash"]

                logger.info(f"哈希上链成功: {hash_value}")
                logger.info(f"交易回执: {json.dumps(transaction_receipt, ensure_ascii=False)}")
                return jsonify({
                    'success': True,
                    'hash': hash_value,
                    'transaction_receipt': transaction_receipt,
                    'message': '哈希上链成功'
                })
            else:
                # 只有当明确不是Success消息时才认为失败
                if message_value.lower() != "success":
                    error_msg = message_value or "上链失败"
                    logger.error(f"哈希上链失败: {error_msg}")
                    return jsonify({'error': error_msg}), 500
                else:
                    # 这种情况理论上不会发生，因为上面已经处理了Success
                    logger.error(f"未预期的响应状态: {str(response_data)}")
                    return jsonify({'error': '处理上链响应时出现问题'}), 500
        # 处理数组格式响应
        elif isinstance(response_data, list):
            # 尝试从数组中提取有用信息
            logger.info(f"收到数组格式响应: {str(response_data)}")
            # 对于数组响应，包含原始响应数据
            transaction_receipt = {
                "status": "SUCCESS",
                "message": "Transaction executed successfully",
                "timestamp": datetime.now().isoformat(),
                "response_data": response_data
            }
            return jsonify({
                'success': True,
                'hash': hash_value,
                'transaction_receipt': transaction_receipt,
                'message': '哈希上链成功'
            })
        else:
            logger.error(f"收到非标准响应格式: {str(response_data)}")
            return jsonify({'error': '收到非标准响应格式'}), 500

    except requests.RequestException as e:
        logger.error(f"上链网络错误: {e}")
        return jsonify({'error': f'网络连接问题: {str(e)}'}), 500
    except Exception as e:
        logger.error(f"记录哈希API错误: {e}")
        return jsonify({'error': str(e)}), 500


# API接口：获取链上记录
@app.route('/api/blockchain_records', methods=['GET'])
def get_blockchain_records():
    """
    获取区块链上的所有记录
    """
    try:
        # 验证必要的配置
        if not all([CONTRACT_ADDRESS, USER1, CONTRACT_ABI]):
            logger.error("区块链配置不完整")
            return jsonify({'error': '区块链配置不完整，无法查询记录'}), 500

        # 获取记录总数
        count_url = f"{WEBASE_FRONT_URL}/trans/handle"
        count_payload = {
            "groupId": GROUP_ID,
            "user": USER1,
            "contractName": CONTRACT_NAME,
            "contractAddress": CONTRACT_ADDRESS,
            "funcName": "getRecordCount",
            "funcParam": [],
            "contractAbi": CONTRACT_ABI,
            "useCns": False
        }
        headers = {'Content-Type': 'application/json'}
        count_response = requests.post(count_url, headers=headers, data=json.dumps(count_payload), timeout=10)
        count_data = count_response.json()

        # 处理类型错误
        record_count = 0
        # 首先检查是否是数组格式的响应 ['1']
        if isinstance(count_data, list) and len(count_data) > 0:
            try:
                record_count = int(str(count_data[0]))
                logger.info(f"成功解析数组格式响应: {record_count}")
            except (ValueError, TypeError):
                logger.error(f"数组格式响应解析失败: {str(count_data)}")
                return jsonify({'error': '解析记录总数失败'}), 500
        # 然后检查是否是字典格式的响应
        elif isinstance(count_data, dict):
            if count_data.get("code") != 0:
                error_msg = count_data.get("message", "获取记录总数失败")
                error_detail = f"获取记录总数失败: 错误码={count_data.get('code')}, 错误信息={error_msg}"
                logger.error(error_detail)
                return jsonify({
                    'error': '获取记录总数失败',
                    'error_detail': error_detail,
                    'code': count_data.get('code'),
                    'message': error_msg
                }), 500

            data_result = count_data.get("data", {})
            # 处理不同可能的响应格式
            if isinstance(data_result, dict):
                record_count = int(data_result.get("result", "0"))
            elif isinstance(data_result, str):
                record_count = int(data_result)
            elif isinstance(data_result, int):
                record_count = data_result
            else:
                error_detail = f"无法解析数据格式: {type(data_result)}, 数据={str(data_result)}"
                logger.error(error_detail)
                return jsonify({
                    'error': '无法解析记录总数格式',
                    'error_detail': error_detail,
                    'data_type': str(type(data_result)),
                    'raw_data': str(data_result)
                }), 500
        else:
            error_detail = f"获取记录总数失败，非预期响应格式: {type(count_data)}, 数据={str(count_data)}"
            logger.error(error_detail)
            return jsonify({
                'error': '获取记录总数失败',
                'error_detail': error_detail,
                'response_type': str(type(count_data)),
                'raw_response': str(count_data)
            }), 500

        records = []

        # 获取每条记录（移除数量限制，返回所有记录）
        for i in range(record_count):
            try:
                record_url = f"{WEBASE_FRONT_URL}/trans/handle"
                record_payload = {
                    "groupId": GROUP_ID,
                    "user": USER1,
                    "contractName": CONTRACT_NAME,
                    "contractAddress": CONTRACT_ADDRESS,
                    "funcName": "getRecord",
                    "funcParam": [str(i)],
                    "contractAbi": CONTRACT_ABI,
                    "useCns": False
                }
                record_response = requests.post(record_url, headers=headers, data=json.dumps(record_payload), timeout=3)
                record_data = record_response.json()

                # 处理响应
                # 首先检查是否是数组格式的响应
                if isinstance(record_data, list) and len(record_data) > 0:
                    try:
                        hash_value = str(record_data[0])
                        logger.info(f"成功解析数组格式响应，索引 {i}: {hash_value}")
                        records.append({
                            "index": i,
                            "hash": hash_value
                        })
                    except Exception as e:
                        logger.warning(f"数组格式响应解析失败，索引 {i}: {str(record_data)}, 错误: {e}")
                        continue
                # 然后检查是否是字典格式的响应
                elif isinstance(record_data, dict):
                    if record_data.get("code") != 0:
                        error_msg = record_data.get("message", "获取记录失败")
                        logger.warning(f"获取记录 {i} 失败: {error_msg}")
                        continue

                    data_result = record_data.get("data", {})
                    # 处理不同可能的响应格式
                    hash_value = ""
                    if isinstance(data_result, dict):
                        hash_value = data_result.get("result", "")
                    elif isinstance(data_result, str):
                        hash_value = data_result
                    elif isinstance(data_result, list) and len(data_result) > 0:
                        hash_value = str(data_result[0])

                    if hash_value:
                        records.append({
                            "index": i,
                            "hash": hash_value
                        })
                else:
                    logger.warning(f"获取记录 {i} 失败，非预期响应格式: {str(record_data)}")
            except Exception as record_error:
                logger.warning(f"获取记录 {i} 异常: {record_error}")
                continue

        # 构建返回结果，包含总数信息和索引说明
        return jsonify({
            'total_count': record_count,
            'index_note': '链上索引从0开始，如果总数是1，实际对应的是记录0',
            'records': records
        })
    except requests.RequestException as e:
        error_detail = f"区块链请求错误: {str(e)}"
        logger.error(error_detail)
        return jsonify({
            'error': '网络连接问题',
            'error_detail': error_detail,
            'message': '与区块链服务通信时发生错误'
        }), 500
    except Exception as e:
        error_detail = f"查询区块链记录异常: {str(e)}"
        logger.error(error_detail)
        return jsonify({
            'error': '内部服务器错误',
            'error_detail': error_detail,
            'message': '获取区块链记录时发生异常'
        }), 500


# API接口：根据索引获取单个链上记录
@app.route('/api/blockchain_record/<int:index>', methods=['GET'])
def get_blockchain_record_by_index(index):
    """
    根据索引获取单个区块链记录
    """
    try:
        # 验证必要的配置
        if not all([CONTRACT_ADDRESS, USER1, CONTRACT_ABI]):
            logger.error("区块链配置不完整")
            return jsonify({'error': '区块链配置不完整，无法查询记录'}), 500

        # 准备获取单条记录的请求
        record_url = f"{WEBASE_FRONT_URL}/trans/handle"
        record_payload = {
            "groupId": GROUP_ID,
            "user": USER1,
            "contractName": CONTRACT_NAME,
            "contractAddress": CONTRACT_ADDRESS,
            "funcName": "getRecord",
            "funcParam": [str(index)],
            "contractAbi": CONTRACT_ABI,
            "useCns": False
        }
        headers = {'Content-Type': 'application/json'}

        # 发送请求
        record_response = requests.post(record_url, headers=headers, data=json.dumps(record_payload), timeout=3)
        record_data = record_response.json()

        # 处理响应
        # 首先检查是否是数组格式的响应
        if isinstance(record_data, list) and len(record_data) > 0:
            try:
                hash_value = str(record_data[0])
                logger.info(f"成功解析数组格式响应: {hash_value}")
                return jsonify({
                    'index': index,
                    'hash': hash_value,
                    'message': '获取记录成功'
                })
            except Exception as e:
                error_detail = f"数组格式响应解析失败: {str(record_data)}, 错误: {str(e)}"
                logger.error(error_detail)
                return jsonify({
                    'error': '解析记录失败',
                    'error_detail': error_detail,
                    'raw_data': str(record_data),
                    'index': index
                }), 500
        # 然后检查是否是字典格式的响应
        elif isinstance(record_data, dict):
            if record_data.get("code") != 0:
                error_msg = record_data.get("message", "获取记录失败")
                error_detail = f"获取索引 {index} 的记录失败: 错误码={record_data.get('code')}, 错误信息={error_msg}"
                logger.error(error_detail)
                return jsonify({
                    'error': '获取记录失败',
                    'error_detail': error_detail,
                    'code': record_data.get('code'),
                    'message': error_msg,
                    'index': index
                }), 500

            data_result = record_data.get("data", {})
            # 处理不同可能的响应格式
            hash_value = ""
            if isinstance(data_result, dict):
                hash_value = data_result.get("result", "")
            elif isinstance(data_result, str):
                hash_value = data_result
            elif isinstance(data_result, list) and len(data_result) > 0:
                hash_value = str(data_result[0])

            if hash_value:
                return jsonify({
                    'index': index,
                    'hash': hash_value,
                    'message': '获取记录成功'
                })
            else:
                return jsonify({'error': '未找到记录或记录为空'}), 404
        else:
            error_detail = f"获取记录失败，非预期响应格式: {type(record_data)}, 数据={str(record_data)}"
            logger.error(error_detail)
            return jsonify({
                'error': '获取记录失败',
                'error_detail': error_detail,
                'response_type': str(type(record_data)),
                'raw_response': str(record_data),
                'index': index
            }), 500

    except requests.RequestException as e:
        error_detail = f"区块链请求错误: {str(e)}"
        logger.error(error_detail)
        return jsonify({
            'error': '网络连接问题',
            'error_detail': error_detail,
            'message': '与区块链服务通信时发生错误'
        }), 500
    except Exception as e:
        error_detail = f"查询单个区块链记录异常: {str(e)}"
        logger.error(error_detail)
        return jsonify({
            'error': '内部服务器错误',
            'error_detail': error_detail,
            'message': '获取单个区块链记录时发生异常'
        }), 500


# API接口：验证哈希数据
@app.route('/api/verify_hash', methods=['POST'])
def verify_hash_api():
    """
    验证数据与哈希值是否匹配
    """
    try:
        data = request.json
        if not data or 'data' not in data or 'hash' not in data:
            return jsonify({'error': '请提供数据和哈希值'}), 400

        # 计算提供数据的哈希
        calculated_hash = calculate_hash(data['data'])

        # 比较哈希值
        is_valid = calculated_hash.lower() == data['hash'].lower()

        return jsonify({
            'success': True,
            'is_valid': is_valid,
            'calculated_hash': calculated_hash,
            'provided_hash': data['hash'],
            'message': '哈希验证成功' if is_valid else '哈希验证失败'
        })
    except Exception as e:
        logger.error(f"验证哈希API错误: {e}")
        return jsonify({'error': str(e)}), 500


# 根路径
@app.route('/')
def index():
    return jsonify({
        'message': '区块链哈希服务',
        'available_endpoints': [
            {
                'url': '/api/calculate_hash',
                'method': 'POST',
                'description': '计算数据哈希',
                'test_example': {
                    'json': '{"temperature": 25.5, "timestamp": "2025-10-28T15:10:00", "sensor_id": "temp_sensor_01"}'
                }
            },
            {
                'url': '/api/record_hash',
                'method': 'POST',
                'description': '将哈希上链',
                'test_example': {
                    'json': '{"temperature": 25.5, "timestamp": "2025-10-28T15:10:00", "sensor_id": "temp_sensor_01"}'
                }
            },
            {
                'url': '/api/blockchain_records',
                'method': 'GET',
                'description': '获取链上所有记录'
            },
            {
                'url': '/api/blockchain_record/<index>',
                'method': 'GET',
                'description': '根据索引获取单个记录',
                'example': '/api/blockchain_record/0'
            },
            {
                'url': '/api/verify_hash',
                'method': 'POST',
                'description': '验证数据与哈希值是否匹配',
                'test_example': {
                    'json': '{"data": {"temperature": 24.5, "timestamp": "2025-10-28T15:10:00", "sensor_id": "temp_sensor_01"}, "hash": "0x12db4acdae59b43adaab8f1c9cbb8efbc45e03c4994d7fe051135024217db83f"}'
                }
            }
        ]
    })


if __name__ == '__main__':
    print("区块链哈希服务启动中...")
    print("服务地址: http://0.0.0.0:8888")
    print("可用接口:")
    print("  POST /api/calculate_hash - 计算数据哈希")
    print("  POST /api/record_hash - 将哈希上链")
    print("  GET /api/blockchain_records - 获取链上记录")
    print("  POST /api/verify_hash - 验证哈希数据")

    # 显示当前区块链配置信息（隐藏敏感信息）
    print("\n区块链配置信息:")
    print(f"  Webase URL: {WEBASE_FRONT_URL}")
    print(f"  Group ID: {GROUP_ID}")
    print(f"  Contract Address: {CONTRACT_ADDRESS}")
    print(f"  Contract Name: {CONTRACT_NAME}")
    print(f"  User Address: {USER1[:8]}...{USER1[-4:]}")
    print(f"USER1: {USER1}")
    print(f"  ABI 加载状态: {'成功' if CONTRACT_ABI else '失败'}")

    # 使用基本的Flask启动方式
    app.run(host='0.0.0.0', port=8888, debug=True)
"""
日志系统 —— 基于标准库 logging
支持控制台 + 文件输出，按天滚动，保留 7 天
"""

import os
import sys
import logging
from logging.handlers import TimedRotatingFileHandler
from config import LOG_LEVEL, LOG_DIR


def setup_logger(name: str = "leukemia_agent") -> logging.Logger:
    """设置并返回一个 logger 实例

    Args:
        name: logger 名称，通常用 __name__

    Returns:
        配置好的 Logger 实例
    """
    # 创建日志目录
    log_dir = os.path.abspath(LOG_DIR)
    os.makedirs(log_dir, exist_ok=True)

    # 获取 logger
    logger = logging.getLogger(name)

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

    # 日志格式
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ---- 控制台 Handler ----
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # ---- 文件 Handler（按天滚动，保留 7 天） ----
    log_file = os.path.join(log_dir, "leukemia_agent.log")
    file_handler = TimedRotatingFileHandler(
        log_file,
        when="midnight",
        interval=1,
        backupCount=7,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# 全局默认 logger
logger = setup_logger()

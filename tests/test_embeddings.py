"""
向量化模块测试
"""

import os
import sys
import tempfile

import numpy as np
import pytest

# 添加项目根目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import patch

from embeddings import (
    TfidfEmbeddingStrategy,
    get_embedding,
    get_embeddings_batch,
    VECTORIZER_FILE,
)


class TestTfidfEmbeddingStrategy:
    """TF-IDF 向量化策略测试"""

    def setup_method(self):
        self.strategy = TfidfEmbeddingStrategy()

    def test_embed_batch_returns_matrix(self):
        """测试批量向量化返回正确形状的矩阵"""
        texts = ["白血病是一种血液系统恶性肿瘤", "化疗是白血病的主要治疗方式之一"]
        matrix = self.strategy.embed_batch(texts)

        assert isinstance(matrix, np.ndarray)
        assert matrix.shape[0] == 2  # 2 个文本
        assert matrix.dtype == np.float32

    def test_embed_returns_vector(self):
        """测试单文本向量化返回正确形状的向量"""
        texts = ["白血病是一种血液系统恶性肿瘤"]
        self.strategy.embed_batch(texts)

        vec = self.strategy.embed("化疗的副作用有哪些")
        assert isinstance(vec, np.ndarray)
        assert vec.dtype == np.float32
        assert len(vec.shape) == 1  # 1D 向量

    def test_dimension_property(self):
        """测试 dimension 属性"""
        texts = ["测试文本 A", "测试文本 B"]
        self.strategy.embed_batch(texts)
        assert self.strategy.dimension > 0

    def test_empty_text_list(self):
        """测试空列表"""
        with pytest.raises(ValueError):
            self.strategy.embed_batch([])

    def test_embed_before_fit_raises_error(self):
        """测试未训练就调用 embed 应报错（向量化器文件不存在时）"""
        strategy = TfidfEmbeddingStrategy()
        with patch("embeddings.os.path.exists", return_value=False):
            with pytest.raises(ValueError):
                strategy.embed("测试")


class TestLegacyFunctions:
    """旧版接口兼容性测试"""

    def test_get_embeddings_batch(self):
        """测试 get_embeddings_batch 函数"""
        texts = ["测试文本一", "测试文本二"]
        matrix = get_embeddings_batch(texts)
        assert matrix.shape[0] == 2

    def test_get_embedding(self):
        """测试 get_embedding 函数"""
        # 先确保向量化器已训练
        get_embeddings_batch(["训练文本"])

        vec = get_embedding("测试查询")
        assert isinstance(vec, np.ndarray)
        assert vec.dtype == np.float32

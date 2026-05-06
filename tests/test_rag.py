"""
RAG 流程测试
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from embeddings import get_embeddings_batch, get_embedding


class TestSimilaritySearch:
    """向量相似度搜索测试"""

    @pytest.fixture(autouse=True)
    def setup_knowledge_base(self):
        """创建小型测试知识库"""
        self.texts = [
            "白血病是造血干细胞的恶性克隆性疾病",
            "化疗是通过化学药物杀死癌细胞",
            "骨髓移植是白血病的重要治疗手段",
            "靶向治疗针对特定基因突变",
            "免疫治疗利用免疫系统攻击癌细胞",
        ]
        self.matrix = get_embeddings_batch(self.texts)
        # 归一化
        self.matrix = self.matrix / np.linalg.norm(self.matrix, axis=1, keepdims=True)

    def test_similar_query_finds_relevant_text(self):
        """测试相关查询能找到对应文本"""
        query = "白血病是什么病"
        query_vec = get_embedding(query)
        query_vec = query_vec / np.linalg.norm(query_vec)

        scores = self.matrix @ query_vec
        top_idx = np.argmax(scores)

        # 最相关的应该是白血病定义
        assert "白血病" in self.texts[top_idx]
        assert scores[top_idx] > 0.1

    def test_search_returns_top_k(self):
        """测试 TOP_K 检索返回正确数量"""
        query = "癌症的治疗方法"
        query_vec = get_embedding(query)
        query_vec = query_vec / np.linalg.norm(query_vec)

        scores = self.matrix @ query_vec
        k = 3
        top_idx = np.argsort(scores)[-k:][::-1]

        assert len(top_idx) == k

    def test_different_queries_give_different_results(self):
        """测试不同查询返回不同结果"""
        query_a = "白血病是什么"
        query_b = "治疗方法"

        vec_a = get_embedding(query_a) / np.linalg.norm(get_embedding(query_a))
        vec_b = get_embedding(query_b) / np.linalg.norm(get_embedding(query_b))

        scores_a = self.matrix @ vec_a
        scores_b = self.matrix @ vec_b

        top_a = np.argmax(scores_a)
        top_b = np.argmax(scores_b)

        # 不同查询应命中不同文档
        result_a = self.texts[top_a]
        result_b = self.texts[top_b]

        assert result_a != result_b or (
            "白血病" in result_a and "治疗" in result_b
        )


class TestKnowledgeBaseIntegration:
    """完整知识库集成测试"""

    def test_embedding_consistency(self):
        """测试向量化的一致性：相同文本返回相同向量"""
        text = "白血病是一种血液疾病"

        # 先训练
        get_embeddings_batch([text, "另一段文本"])

        vec1 = get_embedding(text)
        vec2 = get_embedding(text)

        assert np.allclose(vec1, vec2), "相同文本的向量应一致"

    def test_different_texts_different_vectors(self):
        """测试不同文本返回不同向量"""
        get_embeddings_batch(["白血病是一种血液疾病", "化疗通过化学药物杀死癌细胞"])
        vec_a = get_embedding("白血病诊断")
        vec_b = get_embedding("化疗方案")

        distance = np.linalg.norm(vec_a - vec_b)
        assert distance > 0.01, "不同文本的向量应有差异"

"""
嵌入模块 —— 策略模式
支持 TF-IDF 本地向量化和 API 远程向量化两种策略
"""

import os
import pickle
import abc
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from config import EMBEDDING_MODEL
from logger import logger

VECTORIZER_FILE = "./tfidf_vectorizer.pkl"


class EmbeddingStrategy(abc.ABC):
    """向量化策略基类"""

    @abc.abstractmethod
    def embed(self, text: str) -> np.ndarray:
        """将单段文本转为向量"""
        ...

    @abc.abstractmethod
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """批量将文本转为向量"""
        ...

    @property
    @abc.abstractmethod
    def dimension(self) -> int:
        """返回向量维度"""
        ...


class TfidfEmbeddingStrategy(EmbeddingStrategy):
    """TF-IDF 本地向量化策略"""

    def __init__(self):
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._dimension: int = 0

    def embed(self, text: str) -> np.ndarray:
        self._ensure_loaded()
        vec = self._vectorizer.transform([text]).toarray().astype(np.float32)
        return vec[0]

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        if self._vectorizer is None:
            # 首次调用：训练并保存向量化器
            self._vectorizer = TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 6),
                max_features=5000,
                sublinear_tf=True,
                dtype=np.float32,
            )
            matrix = self._vectorizer.fit_transform(texts).toarray().astype(np.float32)
            self._dimension = matrix.shape[1]
            logger.info(f"TF-IDF 向量维度: {self._dimension}")

            with open(VECTORIZER_FILE, "wb") as f:
                pickle.dump(self._vectorizer, f)
            logger.info(f"向量化器已保存到 {VECTORIZER_FILE}")
        else:
            # 已有训练好的向量化器，直接转换
            matrix = self._vectorizer.transform(texts).toarray().astype(np.float32)

        return matrix

    def _ensure_loaded(self):
        """确保向量化器已加载"""
        if self._vectorizer is not None:
            return
        if not os.path.exists(VECTORIZER_FILE):
            raise ValueError(
                f"未找到向量化器文件 {VECTORIZER_FILE}，"
                "请先运行 build_knowledge.py 构建知识库"
            )
        with open(VECTORIZER_FILE, "rb") as f:
            self._vectorizer = pickle.load(f)
        self._dimension = len(self._vectorizer.get_feature_names_out())

    @property
    def dimension(self) -> int:
        return self._dimension


class ApiEmbeddingStrategy(EmbeddingStrategy):
    """API 远程向量化策略（兼容 OpenAI API 格式）"""

    def __init__(self, model: str = None):
        self.model = model or EMBEDDING_MODEL
        self._dimension: int = 0
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        from openai import OpenAI
        # 从 config 中读取 API 配置
        from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL
        self._client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        return self._client

    def embed(self, text: str) -> np.ndarray:
        client = self._get_client()
        resp = client.embeddings.create(model=self.model, input=text)
        vec = np.array(resp.data[0].embedding, dtype=np.float32)
        self._dimension = len(vec)
        return vec

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        client = self._get_client()
        resp = client.embeddings.create(model=self.model, input=texts)
        # API 返回的顺序与输入一致
        sorted_data = sorted(resp.data, key=lambda x: x.index)
        matrix = np.array([d.embedding for d in sorted_data], dtype=np.float32)
        self._dimension = matrix.shape[1]
        logger.info(f"API 向量维度: {self._dimension}")
        return matrix

    @property
    def dimension(self) -> int:
        return self._dimension


# ========== 全局策略实例 & 工厂函数 ==========

_strategy: Optional[EmbeddingStrategy] = None


def get_embedding_strategy(strategy: str = "tfidf") -> EmbeddingStrategy:
    """获取向量化策略实例

    Args:
        strategy: "tfidf" 或 "api"
    """
    global _strategy
    if _strategy is not None:
        return _strategy

    if strategy == "api":
        _strategy = ApiEmbeddingStrategy()
        logger.info("使用 API 向量化策略")
    else:
        _strategy = TfidfEmbeddingStrategy()
        logger.info("使用 TF-IDF 本地向量化策略")

    return _strategy


def get_embeddings_batch(texts: List[str]) -> np.ndarray:
    """批量计算向量（兼容旧版接口）"""
    strategy = get_embedding_strategy("tfidf")
    return strategy.embed_batch(texts)


def get_embedding(text: str) -> np.ndarray:
    """计算单段文本向量（兼容旧版接口）"""
    strategy = get_embedding_strategy("tfidf")
    return strategy.embed(text)

-- ========================================
-- 白血病健康顾问 - MySQL 数据库初始化脚本
-- 用法：mysql -u root -p < init_db.sql
-- ========================================

CREATE DATABASE IF NOT EXISTS leukemia_agent
    DEFAULT CHARACTER SET utf8mb4
    DEFAULT COLLATE utf8mb4_unicode_ci;

USE leukemia_agent;

-- ---------------------------
-- 知识库文档片段表
-- ---------------------------
CREATE TABLE IF NOT EXISTS doc_chunks (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    file_name   VARCHAR(255)    NOT NULL COMMENT '来源文件名',
    chunk_index INT             NOT NULL COMMENT '片段序号',
    content     TEXT            NOT NULL COMMENT '文本内容',
    embedding   BLOB            COMMENT '向量嵌入 (numpy float32 bytes)',
    created_at  DATETIME        DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_file (file_name),
    INDEX idx_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='知识库文档片段';

-- ---------------------------
-- 对话历史表
-- ---------------------------
CREATE TABLE IF NOT EXISTS chat_history (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    session_id  VARCHAR(64)     NOT NULL COMMENT '会话ID',
    role        ENUM('user','assistant','system') NOT NULL,
    content     TEXT            NOT NULL,
    created_at  DATETIME        DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_session (session_id, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='对话历史';

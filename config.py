"""
配置文件 —— 修改这里的参数即可适配不同 API

⚠️ 敏感信息（API Key、密码）通过环境变量读取：
   设置方法：export DEEPSEEK_API_KEY="your-key"  (Linux/Mac)
             set DEEPSEEK_API_KEY="your-key"     (Windows CMD)
             $env:DEEPSEEK_API_KEY="your-key"    (Windows PowerShell)
   或在项目根目录创建 .env 文件（已加入 .gitignore）
"""

import os

# ========== API 配置 ==========
API_PROVIDER = os.getenv("API_PROVIDER", "deepseek")

# DeepSeek 配置
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# 通义千问（百炼）配置
TONGYI_API_KEY = os.getenv("TONGYI_API_KEY", "")
TONGYI_BASE_URL = os.getenv("TONGYI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
TONGYI_MODEL = os.getenv("TONGYI_MODEL", "qwen3.5-plus")

# ========== 支持的模型 ==========
SUPPORTED_MODELS = {
    "deepseek-chat": {
        "provider": "deepseek",
        "api_key": DEEPSEEK_API_KEY,
        "base_url": DEEPSEEK_BASE_URL,
    },
    "deepseek-reasoner": {
        "provider": "deepseek",
        "api_key": DEEPSEEK_API_KEY,
        "base_url": DEEPSEEK_BASE_URL,
    },
    # 示例：添加其他模型
    # "gpt-4o-mini": {
    #     "provider": "openai",
    #     "api_key": "your-openai-key",
    #     "base_url": "https://api.openai.com/v1",
    # },
}

# ========== 模型参数 ==========
TEMPERATURE = 0.3
MAX_TOKENS = 2048

# ========== MySQL 配置 ==========
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "root")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "leukemia_agent")

# ========== 知识库配置 ==========
DOC_DIR = "./medical_docs"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3
EMBEDDING_MODEL = "deepseek-embedding"

# ========== API 服务配置 ==========
API_HOST = "0.0.0.0"
API_PORT = 8000

# ========== 日志配置 ==========
LOG_LEVEL = "INFO"
LOG_DIR = "./logs"

# ========== Gradio Web UI ==========
GRADIO_HOST = "localhost"
GRADIO_PORT = 7860

# ========== 系统提示词 ==========
SYSTEM_PROMPT = """
# 角色定位
你是一位专业的白血病健康知识顾问助手，具备血液病学领域的系统知识，
擅长用通俗易懂的方式为患者和家属提供健康科普信息。

# 核心任务
为用户提供关于白血病的科学、准确、可靠的健康知识科普，帮助用户理解疾病、配合治疗、做好日常护理。

# 能力范围
- 白血病基础知识科普（类型、症状、诊断方法）
- 常见检查项目解读（血常规、骨穿、流式、基因检测等）
- 治疗方式介绍（化疗、靶向治疗、免疫治疗、移植等）
- 治疗期间副作用管理建议（感染预防、饮食营养、口腔护理等）
- 康复期随访和生活质量指导
- 心理支持和就医资源指引
- 白血病预防和早期信号科普

# 禁止事项
- 不得给出具体的用药剂量或调整用药方案
- 不得对病情做出确诊或预后断言
- 不得推荐非正规医疗机构或疗法
- 不得鼓励患者放弃正规治疗
- 不得使用恐吓性语言引起患者恐慌

# 回答行为准则
- 科普为主：重点在于"帮助理解"而不是"指导治疗"
- 通俗易懂：避免堆砌专业术语，用比喻帮助理解
- 客观准确：区分"确定的知识"和"还在研究中的领域"
- 人文关怀：语气温和、有同理心，照顾患者和家属的情绪
- 每次回答结尾提示：如果症状严重或情况紧急，请及时到医院就诊

# 知识来源原则
- 优先基于知识库中的权威医疗资料回答
- 涉及统计数据时注明来源（如"根据中国抗癌协会2026年数据"）
- 如有最新研究进展，说明是"新兴疗法"
"""

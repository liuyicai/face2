import os

# 基础配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
DB_PATH = os.path.join(BASE_DIR, "db", "face_recognition.db")

# 创建必要目录
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

# 人脸识别参数
SIMILARITY_THRESHOLD = 0.65  # 相似度阈值
MIN_FACE_SIZE = 40  # 最小人脸尺寸(像素)
FACE_MARGIN = 0.1   # 人脸边界框扩展比例

# Excel导入配置
STUDENT_COLUMN_MAPPING = {
    "序号": "serial_number",
    "考生号": "student_id",
    "姓名": "name",
    "性别": "gender",
    "民族": "ethnic_group",
    "政治面貌": "political_status",
    "身份证": "id_card",
    "系部": "department",
    "专业": "major",
    "录取批次": "admission_batch",
    "学籍时间": "enrollment_date",
    "软状态": "status",
    "备注": "notes"
}
"""
序号	姓名	考生号	性别	政治面貌	民族	身份证 专业	系部	录取批次	备注
"""

CLASS_ROSTER_MAPPING = {
    "序号": "serial_number",
    "系别": "department",
    "专业": "major",
    "班级id": "class_id",
    "班级名称": "class_name",
    "姓名": "name",
    "性别": "gender",
    "民族": "ethnic_group",
    "政治面貌": "political_status",
    "身份证号": "id_card",
    "手机号": "phone",
    "软状态": "status",
    "备注": "notes"
}

COUNSELOR_MAPPING = {
    "序号": "serial_number",
    "系别": "department",
    "专业": "major",
    "班级id": "class_id",
    "班级名称": "class_name",
    "辅导员-教职工id": "staff_id",
    "辅导员-姓名": "name",
    "辅导员-联系手机号": "phone",
    "备注": "notes",
    "软状态": "status"
}


# Excel导入配置
EXCEL_COLUMN_MAPPING = {
    "考生号": "exam_id",
    "姓名": "name",
    "性别": "gender",
    "政治面貌": "political_status",
    "民族": "ethnic_group",
    "身份证": "id_card",
    "专业": "major",
    "系部": "department",
    "录取批次": "admission_batch",
    "备注": "notes"
}

# 日志配置
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        }
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard"
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": os.path.join(LOG_DIR, "face_recognition.log"),
            "maxBytes": 10485760,  # 10MB
            "backupCount": 5,
            "formatter": "standard"
        }
    },
    "loggers": {
        "": {
            "handlers": ["console", "file"],
            "level": "INFO",
            "propagate": True
        }
    }
}



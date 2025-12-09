"""
설정 및 상수 정의
"""

import os


class Config:
    """애플리케이션 설정"""
    
    # 앱 정보
    APP_TITLE = "🏀 AI 농구 슛폼 교정기"
    APP_VERSION = "v3.0"
    APP_DESCRIPTION = "YOLO11-Pose와 Streamlit 기반 AI 슛폼 분석기"
    
    # 디렉토리 설정
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
    OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
    TEMP_DIR = os.path.join(BASE_DIR, "temp")
    
    # YOLO11 모델 설정
    # n(nano) < s(small) < m(medium) < l(large) < x(xlarge)
    # 정확도를 위해 가장 무거운 모델(x) 사용
    YOLO_MODEL = "yolo11x-pose.pt"
    POSE_CONFIDENCE = 0.5
    
    # 공 감지 설정 (HSV)
    # 갈색 가죽 농구공 포함을 위해 명도(Value)와 채도(Saturation) 하한을 낮춤
    BALL_COLOR_LOWER = (0, 60, 40)      # 갈색/짙은 주황색 포함
    BALL_COLOR_UPPER = (30, 255, 255)   # 밝은 주황색/노란색 포함
    BALL_MIN_RADIUS = 10
    BALL_MAX_RADIUS = 100
    
    # 슛 분석 기준
    IDEAL_SETUP_ELBOW = 95      # 준비 자세 팔꿈치 각도
    IDEAL_RELEASE_ELBOW = 160   # 발사 시 팔꿈치 각도
    IDEAL_KNEE_ANGLE = 100      # 무릎 각도
    
    # 비디오 처리 설정
    MAX_VIDEO_SIZE_MB = 100     # 최대 업로드 크기 (MB)
    SUPPORTED_FORMATS = ['.mp4', '.avi', '.mov', '.mkv']
    
    # UI 설정
    PAGE_ICON = "🏀"
    LAYOUT = "wide"
    SIDEBAR_STATE = "expanded"
    
    @classmethod
    def create_directories(cls):
        """필요한 디렉토리 생성"""
        for directory in [cls.UPLOAD_DIR, cls.OUTPUT_DIR, cls.TEMP_DIR]:
            os.makedirs(directory, exist_ok=True)


# 상수
KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

# 색상 (BGR)
COLOR_GREEN = (0, 255, 0)
COLOR_RED = (0, 0, 255)
COLOR_BLUE = (255, 0, 0)
COLOR_YELLOW = (0, 255, 255)
COLOR_CYAN = (255, 255, 0)
COLOR_MAGENTA = (255, 0, 255)
COLOR_WHITE = (255, 255, 255)

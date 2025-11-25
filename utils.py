"""
공통 유틸리티 함수
"""

import cv2
import numpy as np
import os
from typing import Tuple, Optional
from PIL import Image


def resize_frame(frame: np.ndarray, max_width: int = 1280, max_height: int = 720) -> np.ndarray:
    """
    프레임 크기 조정
    
    Args:
        frame: 원본 프레임
        max_width: 최대 너비
        max_height: 최대 높이
        
    Returns:
        리사이즈된 프레임
    """
    height, width = frame.shape[:2]
    
    if width <= max_width and height <= max_height:
        return frame
    
    # 비율 유지하며 리사이즈
    scale = min(max_width / width, max_height / height)
    new_width = int(width * scale)
    new_height = int(height * scale)
    
    return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """BGR을 RGB로 변환 (OpenCV -> PIL/Streamlit)"""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(frame: np.ndarray) -> np.ndarray:
    """RGB를 BGR로 변환 (PIL/Streamlit -> OpenCV)"""
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def save_frame(frame: np.ndarray, filepath: str) -> bool:
    """
    프레임을 이미지 파일로 저장
    
    Args:
        frame: 저장할 프레임
        filepath: 저장 경로
        
    Returns:
        성공 여부
    """
    try:
        # 디렉토리 생성
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # 저장
        cv2.imwrite(filepath, frame)
        return True
    except Exception as e:
        print(f"프레임 저장 실패: {e}")
        return False


def get_video_info(video_path: str) -> Optional[dict]:
    """
    비디오 정보 추출
    
    Args:
        video_path: 비디오 파일 경로
        
    Returns:
        비디오 정보 딕셔너리 또는 None
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return None
    
    info = {
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 0 else 0
    }
    
    cap.release()
    return info


def format_time(seconds: float) -> str:
    """
    초를 MM:SS.ms 형식으로 변환
    
    Args:
        seconds: 시간 (초)
        
    Returns:
        포맷된 시간 문자열
    """
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    ms = int((seconds % 1) * 100)
    
    return f"{minutes:02d}:{secs:02d}.{ms:02d}"


def calculate_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    두 점 사이의 유클리드 거리 계산
    
    Args:
        p1, p2: (x, y) 좌표
        
    Returns:
        거리
    """
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def get_file_size_mb(filepath: str) -> float:
    """
    파일 크기를 MB 단위로 반환
    
    Args:
        filepath: 파일 경로
        
    Returns:
        파일 크기 (MB)
    """
    size_bytes = os.path.getsize(filepath)
    return size_bytes / (1024 * 1024)


def is_valid_video_file(filepath: str, supported_formats: list) -> bool:
    """
    유효한 비디오 파일인지 확인
    
    Args:
        filepath: 파일 경로
        supported_formats: 지원하는 확장자 리스트
        
    Returns:
        유효 여부
    """
    _, ext = os.path.splitext(filepath)
    return ext.lower() in supported_formats


def create_side_by_side(img1: np.ndarray, img2: np.ndarray, labels: Tuple[str, str] = None) -> np.ndarray:
    """
    두 이미지를 나란히 배치
    
    Args:
        img1, img2: 이미지 배열
        labels: (label1, label2) 라벨 튜플
        
    Returns:
        결합된 이미지
    """
    # 높이 맞추기
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    if h1 != h2:
        # 더 작은 높이에 맞춰 리사이즈
        target_height = min(h1, h2)
        if h1 > h2:
            scale = target_height / h1
            img1 = cv2.resize(img1, (int(w1 * scale), target_height))
        else:
            scale = target_height / h2
            img2 = cv2.resize(img2, (int(w2 * scale), target_height))
    
    # 라벨 추가
    if labels:
        label1, label2 = labels
        
        # 라벨 배경
        label_height = 40
        img1_with_label = np.zeros((img1.shape[0] + label_height, img1.shape[1], 3), dtype=np.uint8)
        img1_with_label[label_height:, :] = img1
        cv2.putText(img1_with_label, label1, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        img2_with_label = np.zeros((img2.shape[0] + label_height, img2.shape[1], 3), dtype=np.uint8)
        img2_with_label[label_height:, :] = img2
        cv2.putText(img2_with_label, label2, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        img1 = img1_with_label
        img2 = img2_with_label
    
    # 가로로 결합
    combined = np.hstack([img1, img2])
    
    return combined


def add_watermark(frame: np.ndarray, text: str = "AI Shot Analyzer") -> np.ndarray:
    """
    프레임에 워터마크 추가
    
    Args:
        frame: 원본 프레임
        text: 워터마크 텍스트
        
    Returns:
        워터마크가 추가된 프레임
    """
    frame_copy = frame.copy()
    h, w = frame.shape[:2]
    
    # 오른쪽 하단에 워터마크
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    
    # 텍스트 크기 계산
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
    
    # 배경 사각형
    padding = 10
    cv2.rectangle(frame_copy, 
                 (w - text_width - padding * 2, h - text_height - padding * 2),
                 (w, h),
                 (0, 0, 0), -1)
    
    # 텍스트
    cv2.putText(frame_copy, text, 
               (w - text_width - padding, h - padding),
               font, font_scale, (255, 255, 255), thickness)
    
    return frame_copy

"""
농구공 감지 모듈

OpenCV의 HSV 색상 공간 분석을 사용하여
영상에서 주황색 농구공을 감지합니다.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List


class BallDetector:
    """농구공 감지 클래스"""
    
    def __init__(self, 
                 lower_orange: Tuple[int, int, int] = (5, 100, 100),
                 upper_orange: Tuple[int, int, int] = (20, 255, 255),
                 min_radius: int = 10,
                 max_radius: int = 100):
        """
        농구공 감지기 초기화
        
        Args:
            lower_orange: HSV 하한값 (주황색 범위)
            upper_orange: HSV 상한값 (주황색 범위)
            min_radius: 최소 반지름 (픽셀)
            max_radius: 최대 반지름 (픽셀)
        """
        self.lower_orange = np.array(lower_orange)
        self.upper_orange = np.array(upper_orange)
        self.min_radius = min_radius
        self.max_radius = max_radius
        
    def detect_ball(self, frame: np.ndarray) -> Optional[Tuple[int, int, int]]:
        """
        프레임에서 농구공 감지
        
        Args:
            frame: BGR 이미지 프레임
            
        Returns:
            (x, y, radius) 튜플 또는 None (감지 실패 시)
        """
        # BGR을 HSV로 변환
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # 주황색 범위로 마스크 생성
        mask = cv2.inRange(hsv, self.lower_orange, self.upper_orange)
        
        # 노이즈 제거
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # 윤곽선 찾기
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return None
        
        # 가장 큰 윤곽선 선택 (공일 가능성이 가장 높음)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # 최소 면적 체크
        area = cv2.contourArea(largest_contour)
        if area < 100:  # 너무 작은 영역 제외
            return None
        
        # 최소 외접원 계산
        ((x, y), radius) = cv2.minEnclosingCircle(largest_contour)
        
        # 반지름 범위 체크
        if radius < self.min_radius or radius > self.max_radius:
            return None
        
        # 원형도 체크 (원에 가까운지 확인)
        circularity = self._calculate_circularity(largest_contour)
        if circularity < 0.6:  # 0.6 미만이면 원형이 아님
            return None
        
        return (int(x), int(y), int(radius))
    
    def _calculate_circularity(self, contour: np.ndarray) -> float:
        """
        윤곽선의 원형도 계산
        
        Args:
            contour: 윤곽선
            
        Returns:
            원형도 (0~1, 1에 가까울수록 완벽한 원)
        """
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        if perimeter == 0:
            return 0
        
        circularity = 4 * np.pi * area / (perimeter ** 2)
        return min(circularity, 1.0)
    
    def detect_ball_with_mask(self, frame: np.ndarray) -> Tuple[Optional[Tuple[int, int, int]], np.ndarray]:
        """
        공 감지 + 마스크 이미지 반환 (디버깅용)
        
        Args:
            frame: BGR 이미지 프레임
            
        Returns:
            (ball_info, mask) 튜플
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_orange, self.upper_orange)
        
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        ball_info = self.detect_ball(frame)
        
        return ball_info, mask
    
    def draw_ball(self, frame: np.ndarray, ball_info: Optional[Tuple[int, int, int]]) -> np.ndarray:
        """
        프레임에 감지된 공 표시
        
        Args:
            frame: 원본 프레임
            ball_info: detect_ball()의 결과
            
        Returns:
            공이 표시된 프레임
        """
        if ball_info is None:
            return frame
        
        frame_copy = frame.copy()
        x, y, radius = ball_info
        
        # 원 그리기
        cv2.circle(frame_copy, (x, y), radius, (0, 255, 255), 2)
        # 중심점 그리기
        cv2.circle(frame_copy, (x, y), 5, (0, 0, 255), -1)
        # 텍스트 표시
        cv2.putText(frame_copy, "Ball", (x - 20, y - radius - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        return frame_copy
    
    def get_ball_position(self, ball_info: Optional[Tuple[int, int, int]]) -> Optional[Tuple[int, int]]:
        """
        공의 중심 좌표만 반환
        
        Args:
            ball_info: detect_ball()의 결과
            
        Returns:
            (x, y) 튜플 또는 None
        """
        if ball_info is None:
            return None
        
        x, y, _ = ball_info
        return (x, y)
    
    def is_ball_moving_up(self, 
                          prev_position: Optional[Tuple[int, int]], 
                          curr_position: Optional[Tuple[int, int]],
                          threshold: int = 5) -> bool:
        """
        공이 위로 움직이는지 확인
        
        Args:
            prev_position: 이전 프레임의 공 위치
            curr_position: 현재 프레임의 공 위치
            threshold: 최소 이동 거리 (픽셀)
            
        Returns:
            위로 움직이면 True
        """
        if prev_position is None or curr_position is None:
            return False
        
        _, prev_y = prev_position
        _, curr_y = curr_position
        
        # y 좌표가 작아지면 위로 이동 (이미지 좌표계)
        return (prev_y - curr_y) > threshold
    
    def is_ball_moving_down(self, 
                           prev_position: Optional[Tuple[int, int]], 
                           curr_position: Optional[Tuple[int, int]],
                           threshold: int = 5) -> bool:
        """
        공이 아래로 움직이는지 확인
        
        Args:
            prev_position: 이전 프레임의 공 위치
            curr_position: 현재 프레임의 공 위치
            threshold: 최소 이동 거리 (픽셀)
            
        Returns:
            아래로 움직이면 True
        """
        if prev_position is None or curr_position is None:
            return False
        
        _, prev_y = prev_position
        _, curr_y = curr_position
        
        # y 좌표가 커지면 아래로 이동
        return (curr_y - prev_y) > threshold
    
    def calibrate_color_range(self, frame: np.ndarray, x: int, y: int, window_size: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        """
        특정 위치의 색상을 기반으로 HSV 범위 자동 보정
        (사용자가 공을 클릭하면 해당 색상 범위를 자동으로 설정)
        
        Args:
            frame: BGR 이미지 프레임
            x, y: 공의 중심 좌표 (사용자 클릭 위치)
            window_size: 샘플링 윈도우 크기
            
        Returns:
            (lower_bound, upper_bound) HSV 범위
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # 클릭한 위치 주변의 색상 샘플링
        y_start = max(0, y - window_size // 2)
        y_end = min(hsv.shape[0], y + window_size // 2)
        x_start = max(0, x - window_size // 2)
        x_end = min(hsv.shape[1], x + window_size // 2)
        
        roi = hsv[y_start:y_end, x_start:x_end]
        
        # 평균과 표준편차 계산
        mean = np.mean(roi, axis=(0, 1))
        std = np.std(roi, axis=(0, 1))
        
        # 범위 설정 (평균 ± 2*표준편차)
        lower_bound = np.maximum(mean - 2 * std, [0, 50, 50]).astype(np.uint8)
        upper_bound = np.minimum(mean + 2 * std, [180, 255, 255]).astype(np.uint8)
        
        return lower_bound, upper_bound

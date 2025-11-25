"""
포물선 궤적 분석 모듈

공의 궤적을 물리학적으로 분석하여 최적의 슛 각도와 속도를 평가합니다.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import math


class TrajectoryAnalyzer:
    """포물선 궤적 분석 클래스"""
    
    # 자유투 물리 상수
    GRAVITY = 9.81  # 중력 가속도 (m/s²)
    RIM_HEIGHT = 3.05  # 림 높이 (m)
    FREE_THROW_DISTANCE = 4.191  # 자유투 거리 (m)
    RIM_DIAMETER = 0.45  # 림 지름 (m)
    BALL_DIAMETER = 0.24  # 공 지름 (m)
    
    # 최적 발사 각도 (도)
    OPTIMAL_RELEASE_ANGLE_MIN = 48  # 최소 권장 각도
    OPTIMAL_RELEASE_ANGLE_MAX = 55  # 최대 권장 각도
    IDEAL_RELEASE_ANGLE = 52  # 이상적인 각도
    
    # 최적 발사 속도 (m/s)
    OPTIMAL_VELOCITY_MIN = 6.5
    OPTIMAL_VELOCITY_MAX = 7.5
    IDEAL_VELOCITY = 7.0
    
    # 최적 입사 각도 (공이 림에 들어갈 때의 각도)
    OPTIMAL_ENTRY_ANGLE_MIN = 40  # 도
    OPTIMAL_ENTRY_ANGLE_MAX = 50
    
    def __init__(self):
        """궤적 분석기 초기화"""
        pass
    
    def calculate_release_velocity(self, ball_positions: List[Optional[Tuple[int, int]]], 
                                   fps: float, 
                                   release_idx: int,
                                   pixel_to_meter_ratio: float = 0.002) -> Optional[float]:
        """
        공의 발사 속도 계산
        
        Args:
            ball_positions: 공의 위치 히스토리
            fps: 프레임 레이트
            release_idx: 릴리즈 프레임 인덱스
            pixel_to_meter_ratio: 픽셀을 미터로 변환하는 비율
            
        Returns:
            발사 속도 (m/s) 또는 None
        """
        if release_idx >= len(ball_positions) - 2:
            return None
        
        # 릴리즈 직후 2-3프레임의 속도 계산
        velocities = []
        
        for i in range(release_idx, min(release_idx + 3, len(ball_positions) - 1)):
            pos1 = ball_positions[i]
            pos2 = ball_positions[i + 1]
            
            if pos1 is None or pos2 is None:
                continue
            
            # 픽셀 거리 계산
            dx = pos2[0] - pos1[0]
            dy = pos2[1] - pos1[1]
            distance_pixels = math.sqrt(dx**2 + dy**2)
            
            # 미터로 변환
            distance_meters = distance_pixels * pixel_to_meter_ratio
            
            # 속도 계산 (거리 / 시간)
            time_interval = 1.0 / fps
            velocity = distance_meters / time_interval
            
            velocities.append(velocity)
        
        if len(velocities) == 0:
            return None
        
        # 평균 속도 반환
        return np.mean(velocities)
    
    def calculate_release_angle(self, ball_positions: List[Optional[Tuple[int, int]]], 
                                release_idx: int) -> Optional[float]:
        """
        공의 발사 각도 계산 (수평선 기준)
        
        Args:
            ball_positions: 공의 위치 히스토리
            release_idx: 릴리즈 프레임 인덱스
            
        Returns:
            발사 각도 (도) 또는 None
        """
        if release_idx >= len(ball_positions) - 2:
            return None
        
        pos1 = ball_positions[release_idx]
        pos2 = ball_positions[release_idx + 2]
        
        if pos1 is None or pos2 is None:
            return None
        
        # 수평 및 수직 변위
        dx = pos2[0] - pos1[0]
        dy = pos1[1] - pos2[1]  # Y좌표는 반대 (위로 갈수록 감소)
        
        if dx == 0:
            return 90.0  # 수직
        
        # 각도 계산 (라디안 -> 도)
        angle_rad = math.atan2(dy, dx)
        angle_deg = math.degrees(angle_rad)
        
        return max(0, min(90, angle_deg))  # 0-90도 범위로 제한
    
    def predict_trajectory(self, velocity: float, angle_deg: float, 
                          release_height: float = 2.1) -> Dict:
        """
        포물선 궤적 예측
        
        Args:
            velocity: 발사 속도 (m/s)
            angle_deg: 발사 각도 (도)
            release_height: 발사 높이 (m)
            
        Returns:
            궤적 정보 딕셔너리
        """
        angle_rad = math.radians(angle_deg)
        
        # 초기 속도 성분
        v_x = velocity * math.cos(angle_rad)
        v_y = velocity * math.sin(angle_rad)
        
        # 최고 높이 도달 시간
        t_peak = v_y / self.GRAVITY
        
        # 최고 높이
        peak_height = release_height + (v_y**2) / (2 * self.GRAVITY)
        
        # 자유투 거리에 도달하는 시간 계산
        # x = v_x * t → t = x / v_x
        if v_x == 0:
            return {'success': False, 'reason': '수평 속도가 0입니다'}
        
        t_target = self.FREE_THROW_DISTANCE / v_x
        
        # 그 시간에서의 높이
        height_at_target = release_height + v_y * t_target - 0.5 * self.GRAVITY * t_target**2
        
        # 림에 도달할 때의 수직 속도
        v_y_at_target = v_y - self.GRAVITY * t_target
        
        # 입사 각도 (공이 림에 들어가는 각도)
        entry_angle_rad = math.atan2(-v_y_at_target, v_x)  # 음수: 하강
        entry_angle_deg = math.degrees(entry_angle_rad)
        
        # 림 통과 여부
        rim_clearance = height_at_target - self.RIM_HEIGHT
        
        # 성공 판정
        will_score = (
            height_at_target > self.RIM_HEIGHT - 0.1 and  # 림 높이보다 약간 높거나 같아야 함
            height_at_target < self.RIM_HEIGHT + 1.5 and   # 너무 높지 않아야 함
            abs(rim_clearance) < 1.0  # 림 근처를 통과
        )
        
        return {
            'success': will_score,
            'peak_height': peak_height,
            'height_at_target': height_at_target,
            'rim_clearance': rim_clearance,
            'entry_angle': entry_angle_deg,
            't_peak': t_peak,
            't_target': t_target,
            'flight_time': t_target
        }
    
    def analyze_shot_physics(self, 
                            elbow_angle: Optional[float],
                            knee_angle: Optional[float],
                            ball_velocity: Optional[float],
                            release_angle: Optional[float]) -> Dict:
        """
        슛의 물리적 특성 종합 분석
        
        Args:
            elbow_angle: 팔꿈치 각도 (도)
            knee_angle: 무릎 각도 (도)
            ball_velocity: 공의 속도 (m/s)
            release_angle: 발사 각도 (도)
            
        Returns:
            분석 결과 딕셔너리
        """
        analysis = {
            'is_good_form': True,
            'problems': [],
            'recommendations': [],
            'physics_score': 100,
            'trajectory_quality': 'excellent'
        }
        
        score = 100
        
        # 1. 발사 각도 평가
        if release_angle is not None:
            if self.OPTIMAL_RELEASE_ANGLE_MIN <= release_angle <= self.OPTIMAL_RELEASE_ANGLE_MAX:
                analysis['recommendations'].append(
                    f"✓ 발사 각도({release_angle:.1f}°)가 최적 범위입니다! "
                    f"(권장: {self.OPTIMAL_RELEASE_ANGLE_MIN}-{self.OPTIMAL_RELEASE_ANGLE_MAX}°)"
                )
            elif release_angle < self.OPTIMAL_RELEASE_ANGLE_MIN:
                deviation = self.OPTIMAL_RELEASE_ANGLE_MIN - release_angle
                score -= min(deviation * 2, 20)
                analysis['is_good_form'] = False
                analysis['problems'].append(
                    f"발사 각도가 너무 낮습니다 ({release_angle:.1f}°, 권장: {self.OPTIMAL_RELEASE_ANGLE_MIN}° 이상). "
                    f"각도가 낮으면 공이 림 앞쪽에 맞기 쉽습니다."
                )
                analysis['recommendations'].append(
                    "💡 공을 더 높은 궤도로 쏘세요. 팔꿈치를 위로 더 올리고, "
                    "손목 스냅을 위쪽으로 향하게 하세요."
                )
            else:
                deviation = release_angle - self.OPTIMAL_RELEASE_ANGLE_MAX
                score -= min(deviation * 1.5, 15)
                analysis['problems'].append(
                    f"발사 각도가 너무 높습니다 ({release_angle:.1f}°, 권장: {self.OPTIMAL_RELEASE_ANGLE_MAX}° 이하). "
                    f"각도가 너무 높으면 공이 림 뒤쪽에 맞거나 에어볼이 됩니다."
                )
                analysis['recommendations'].append(
                    "💡 공을 더 직선적으로 쏘세요. 발사 지점을 약간 낮추고, "
                    "앞으로 밀어내는 느낌으로 슛하세요."
                )
        
        # 2. 발사 속도 평가
        if ball_velocity is not None:
            if self.OPTIMAL_VELOCITY_MIN <= ball_velocity <= self.OPTIMAL_VELOCITY_MAX:
                analysis['recommendations'].append(
                    f"✓ 발사 속도({ball_velocity:.2f}m/s)가 적절합니다!"
                )
            elif ball_velocity < self.OPTIMAL_VELOCITY_MIN:
                deficit = self.OPTIMAL_VELOCITY_MIN - ball_velocity
                score -= min(deficit * 10, 25)
                analysis['is_good_form'] = False
                analysis['problems'].append(
                    f"발사 속도가 너무 느립니다 ({ball_velocity:.2f}m/s, 권장: {self.OPTIMAL_VELOCITY_MIN}m/s 이상). "
                    f"공이 림에 도달하기 전에 떨어질 수 있습니다."
                )
                analysis['recommendations'].append(
                    "💡 다리 힘을 더 활용하세요. 무릎을 더 굽혔다가 펴면서 "
                    "하체의 에너지를 팔로 전달하세요. 팔 힘만으로 던지지 마세요."
                )
            else:
                excess = ball_velocity - self.OPTIMAL_VELOCITY_MAX
                score -= min(excess * 8, 20)
                analysis['problems'].append(
                    f"발사 속도가 너무 빠릅니다 ({ball_velocity:.2f}m/s, 권장: {self.OPTIMAL_VELOCITY_MAX}m/s 이하). "
                    f"공이 림을 강하게 맞고 튕겨나갈 수 있습니다."
                )
                analysis['recommendations'].append(
                    "💡 부드럽게 쏘세요. 힘을 빼고 손가락 끝으로 공을 부드럽게 릴리즈하세요. "
                    "'던지기'보다 '올리기'에 가까워야 합니다."
                )
        
        # 3. 포물선 궤적 시뮬레이션
        if ball_velocity is not None and release_angle is not None:
            trajectory = self.predict_trajectory(ball_velocity, release_angle)
            
            if trajectory['success']:
                analysis['recommendations'].append(
                    f"✓ 포물선 궤적이 완벽합니다! 림 높이에서 {trajectory['rim_clearance']:.2f}m 여유로 통과합니다."
                )
            else:
                score -= 15
                analysis['is_good_form'] = False
                if trajectory['height_at_target'] < self.RIM_HEIGHT:
                    analysis['problems'].append(
                        f"궤적이 너무 낮아 림에 도달하지 못합니다 "
                        f"(예상 높이: {trajectory['height_at_target']:.2f}m, 림 높이: {self.RIM_HEIGHT}m)."
                    )
                else:
                    analysis['problems'].append(
                        f"궤적이 너무 높습니다 "
                        f"(예상 높이: {trajectory['height_at_target']:.2f}m, 림 높이: {self.RIM_HEIGHT}m)."
                    )
            
            # 입사 각도 평가
            entry_angle = trajectory['entry_angle']
            if self.OPTIMAL_ENTRY_ANGLE_MIN <= entry_angle <= self.OPTIMAL_ENTRY_ANGLE_MAX:
                analysis['recommendations'].append(
                    f"✓ 입사 각도({entry_angle:.1f}°)가 이상적입니다! 공이 부드럽게 림을 통과합니다."
                )
            elif entry_angle < self.OPTIMAL_ENTRY_ANGLE_MIN:
                analysis['problems'].append(
                    f"입사 각도가 너무 낮습니다 ({entry_angle:.1f}°). "
                    "공이 림 앞쪽에 강하게 맞을 수 있습니다."
                )
            else:
                analysis['problems'].append(
                    f"입사 각도가 너무 가파릅니다 ({entry_angle:.1f}°). "
                    "공이 림을 수직으로 맞고 튕겨나올 수 있습니다."
                )
            
            analysis['trajectory'] = trajectory
        
        # 4. 팔꿈치-무릎 각도와 공 속도의 상관관계
        if elbow_angle is not None and knee_angle is not None and ball_velocity is not None:
            # 무릎이 충분히 굽혀졌는지 확인
            if knee_angle > 120 and ball_velocity < self.OPTIMAL_VELOCITY_MIN:
                analysis['problems'].append(
                    f"무릎 각도({knee_angle:.1f}°)가 너무 펴져 있어 하체 힘을 활용하지 못하고 있습니다. "
                    f"이것이 발사 속도가 느린({ball_velocity:.2f}m/s) 원인입니다."
                )
                analysis['recommendations'].append(
                    "💡 무릎을 더 굽히세요 (90-110도). 하체의 힘을 사용하면 "
                    "팔에 부담을 주지 않고도 충분한 속도를 낼 수 있습니다."
                )
            
            # 팔꿈치 각도와 속도의 관계
            if elbow_angle < 140 and ball_velocity > self.OPTIMAL_VELOCITY_MAX:
                analysis['problems'].append(
                    f"팔꿈치가 충분히 펴지지 않았는데({elbow_angle:.1f}°) 속도가 빠릅니다({ball_velocity:.2f}m/s). "
                    f"팔에 무리를 주고 있을 수 있습니다."
                )
                analysis['recommendations'].append(
                    "💡 팔꿈치를 완전히 펴서 자연스럽게 릴리즈하세요. "
                    "힘으로 밀어내지 말고 부드러운 동작으로 쏘세요."
                )
        
        # 최종 점수 및 등급
        analysis['physics_score'] = max(0, min(100, int(score)))
        
        if score >= 90:
            analysis['trajectory_quality'] = 'excellent'
        elif score >= 75:
            analysis['trajectory_quality'] = 'good'
        elif score >= 60:
            analysis['trajectory_quality'] = 'fair'
        else:
            analysis['trajectory_quality'] = 'poor'
        
        return analysis
    
    def get_physics_grade(self, score: int) -> str:
        """
        물리 점수에 따른 등급 반환
        
        Args:
            score: 점수 (0-100)
            
        Returns:
            등급 문자열
        """
        if score >= 90:
            return "완벽 🎯 (공이 정확히 림 중심으로 들어갑니다)"
        elif score >= 75:
            return "우수 ✅ (안정적으로 득점 가능합니다)"
        elif score >= 60:
            return "양호 ⚠️ (개선이 필요하지만 득점 가능합니다)"
        else:
            return "개선 필요 ❌ (득점 확률이 낮습니다)"

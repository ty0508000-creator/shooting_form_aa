"""
슛 순간 감지 모듈 (State Machine 방식)

Setup(준비 자세)와 Release(발사 순간)를 상태 기반으로 자동 감지합니다.
포즈와 공의 움직임을 종합적으로 분석합니다.
"""

import cv2
import numpy as np
from typing import Optional, Dict, List, Tuple
from enum import Enum
from pose_analyzer import PoseAnalyzer
from ball_detector import BallDetector
from trajectory_analyzer import TrajectoryAnalyzer


class ShotState(Enum):
    """슛 감지 상태"""
    IDLE = 0            # 대기 (손목 < 어깨)
    RISING = 1          # 상승 (손목 > 어깨)
    SETUP_FOUND = 2     # 셋업 감지 (팔꿈치 각도 최소)
    RELEASE_FOUND = 3   # 릴리즈 감지 (팔꿈치 각도 최대)


class ShotDetector:
    """슛 순간 감지 클래스 (상태 기반)"""
    
    def __init__(self, pose_analyzer: PoseAnalyzer, ball_detector: BallDetector):
        """
        슛 감지기 초기화
        
        Args:
            pose_analyzer: 포즈 분석기 인스턴스
            ball_detector: 공 감지기 인스턴스
        """
        self.pose_analyzer = pose_analyzer
        self.ball_detector = ball_detector
        self.trajectory_analyzer = TrajectoryAnalyzer()
        
        # 상태 머신
        self.current_state = ShotState.IDLE
        
        # 상태 추적
        self.ball_positions = []  # 공의 위치 히스토리
        self.elbow_angles = []     # 팔꿈치 각도 히스토리
        self.wrist_y_positions = [] # 손목 Y 좌표 히스토리
        self.shoulder_y_positions = [] # 어깨 Y 좌표 히스토리
        self.frames_data = []      # 각 프레임의 상세 데이터
        
        self.setup_frame_idx = None    # Setup 프레임 인덱스
        self.release_frame_idx = None  # Release 프레임 인덱스
        
    def _calculate_ball_hand_distance(self, ball_pos: Optional[Tuple[int, int]], 
                                       pose_data: Optional[Dict]) -> Optional[float]:
        """
        공과 손의 거리 계산
        
        Args:
            ball_pos: 공의 위치 (x, y)
            pose_data: 포즈 데이터
            
        Returns:
            거리 (픽셀) 또는 None
        """
        if ball_pos is None or pose_data is None:
            return None
        
        keypoints = pose_data['keypoints']
        
        # 오른손 손목 (슈팅 핸드)
        right_wrist = keypoints[self.pose_analyzer.KEYPOINTS['right_wrist']]
        
        # 왼손 손목 (가이드 핸드)
        left_wrist = keypoints[self.pose_analyzer.KEYPOINTS['left_wrist']]
        
        # 두 손 중 더 가까운 거리 사용
        distances = []
        
        if not np.all(right_wrist == 0):
            dist_right = np.sqrt((ball_pos[0] - right_wrist[0])**2 + 
                                (ball_pos[1] - right_wrist[1])**2)
            distances.append(dist_right)
        
        if not np.all(left_wrist == 0):
            dist_left = np.sqrt((ball_pos[0] - left_wrist[0])**2 + 
                               (ball_pos[1] - left_wrist[1])**2)
            distances.append(dist_left)
        
        if len(distances) == 0:
            return None
        
        return min(distances)
    
    def _get_hip_y_position(self, pose_data: Optional[Dict]) -> Optional[float]:
        """
        엉덩이(골반) Y 좌표 계산
        
        Args:
            pose_data: 포즈 데이터
            
        Returns:
            Y 좌표 또는 None
        """
        if pose_data is None:
            return None
        
        keypoints = pose_data['keypoints']
        
        left_hip = keypoints[self.pose_analyzer.KEYPOINTS['left_hip']]
        right_hip = keypoints[self.pose_analyzer.KEYPOINTS['right_hip']]
        
        # 양쪽 엉덩이의 평균 Y 좌표
        valid_hips = []
        
        if not np.all(left_hip == 0):
            valid_hips.append(left_hip[1])
        
        if not np.all(right_hip == 0):
            valid_hips.append(right_hip[1])
        
        if len(valid_hips) == 0:
            return None
        
        return np.mean(valid_hips)
    
    def _detect_inflection_point(self, start_idx: int, current_idx: int) -> Optional[int]:
        """
        Y 좌표의 변곡점 감지 (하강 -> 상승 전환)
        
        Args:
            start_idx: 시작 프레임 인덱스
            current_idx: 현재 프레임 인덱스
            
        Returns:
            변곡점 프레임 인덱스 또는 None
        """
        if current_idx - start_idx < 3:
            return None
        
        # 최근 몇 프레임의 Y 좌표 변화 확인
        window_size = min(5, current_idx - start_idx)
        recent_y_positions = self.hip_y_positions[-window_size:]
        
        if len(recent_y_positions) < 3:
            return None
        
        # 속도 계산 (Y 좌표 차이)
        velocities = []
        for i in range(1, len(recent_y_positions)):
            if recent_y_positions[i] is not None and recent_y_positions[i-1] is not None:
                # Y 좌표 증가 = 아래로 이동 (양수)
                # Y 좌표 감소 = 위로 이동 (음수)
                velocity = recent_y_positions[i] - recent_y_positions[i-1]
                velocities.append(velocity)
        
        if len(velocities) < 2:
            return None
        
        # 속도가 양수(하강) -> 음수(상승)로 바뀌는 지점 찾기
        for i in range(1, len(velocities)):
            if velocities[i-1] > 0 and velocities[i] < 0:
                # 변곡점 발견!
                inflection_idx = current_idx - (len(velocities) - i)
                return inflection_idx
        
        # 또는 가장 낮은 지점 (Y 좌표 최대값)
        max_y = max([y for y in recent_y_positions if y is not None], default=None)
        if max_y is not None:
            for i, y in enumerate(self.hip_y_positions[start_idx:current_idx+1]):
                if y == max_y:
                    return start_idx + i
        
        return None
    
    def analyze_video(self, video_path: str, target_id: Optional[int] = None, shooting_hand: str = 'right') -> Dict:
        """
        비디오 전체를 분석하여 Setup과 Release 프레임 찾기
        
        Args:
            video_path: 비디오 파일 경로
            target_id: 추적할 대상의 ID (None이면 자동 선택)
            shooting_hand: 'right' 또는 'left'
            
        Returns:
            분석 결과 딕셔너리
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"비디오를 열 수 없습니다: {video_path}")
        
        self.ball_positions = []
        self.elbow_angles = []
        self.frames_data = []
        
        frame_idx = 0
        # 추적을 위해 모든 프레임 처리 (SKIP 제거)
        last_bbox = None
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 포즈 감지 (매 프레임 수행하여 추적 유지)
            # ID가 바뀌어도 위치 기반으로 추적 시도
            pose_data = self.pose_analyzer.detect_pose(frame, target_id=target_id, last_bbox=last_bbox)
            
            if pose_data:
                last_bbox = pose_data['bbox']
                # ID가 변경되었을 수 있으므로 업데이트 (선택 사항, 하지만 추적 안정성을 위해)
                if pose_data.get('track_id') is not None and pose_data['track_id'] != -1:
                    target_id = int(pose_data['track_id'])
            
            # 공 감지
            ball_info = self.ball_detector.detect_ball(frame)
            ball_pos = self.ball_detector.get_ball_position(ball_info)
            
            # 팔꿈치 각도 계산
            elbow_angle = None
            wrist_y = None
            shoulder_y = None
            
            if pose_data:
                elbow_angle = self.pose_analyzer.get_elbow_angle(pose_data, shooting_hand)
                
                # 손목과 어깨 Y 좌표 추출 (선택된 손 기준)
                keypoints = pose_data['keypoints']
                wrist_idx = self.pose_analyzer.KEYPOINTS[f'{shooting_hand}_wrist']
                shoulder_idx = self.pose_analyzer.KEYPOINTS[f'{shooting_hand}_shoulder']
                
                if keypoints[wrist_idx][1] > 0:
                    wrist_y = keypoints[wrist_idx][1]
                if keypoints[shoulder_idx][1] > 0:
                    shoulder_y = keypoints[shoulder_idx][1]
            
            # 데이터 저장
            self.ball_positions.append(ball_pos)
            self.elbow_angles.append(elbow_angle)
            self.wrist_y_positions.append(wrist_y)
            self.shoulder_y_positions.append(shoulder_y)
            
            self.frames_data.append({
                'frame_idx': frame_idx,
                'frame': frame.copy(),
                'pose_data': pose_data,
                'ball_info': ball_info,
                'ball_pos': ball_pos,
                'elbow_angle': elbow_angle,
                'wrist_y': wrist_y,
                'shoulder_y': shoulder_y
            })
            
            frame_idx += 1
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:    
            fps = 30.0
            
        cap.release()
        
        # 상태 기반 분석 실행
        self._analyze_shot_states()
        
        setup_frame_idx = self.setup_frame_idx
        release_frame_idx = self.release_frame_idx
        
        result = {
            'setup_frame_idx': setup_frame_idx,
            'release_frame_idx': release_frame_idx,
            'setup_frame': self.frames_data[setup_frame_idx]['frame'] if setup_frame_idx is not None else None,
            'release_frame': self.frames_data[release_frame_idx]['frame'] if release_frame_idx is not None else None,
            'setup_pose': self.frames_data[setup_frame_idx]['pose_data'] if setup_frame_idx is not None else None,
            'release_pose': self.frames_data[release_frame_idx]['pose_data'] if release_frame_idx is not None else None,
            'total_frames': len(self.frames_data),
            'fps': fps
        }
        
        return result
    
    def _find_setup_frame(self) -> Optional[int]:
        """
        (Deprecated) _analyze_shot_states 사용
        """
        return self.setup_frame_idx
    
    def _find_release_frame(self) -> Optional[int]:
        """
        (Deprecated) _analyze_shot_states 사용
        """
        return self.release_frame_idx
    
    def get_shot_summary(self, result: Dict) -> Dict:
        """
        슛 분석 요약 정보 생성
        
        Args:
            result: analyze_video()의 결과
            
        Returns:
            요약 정보 딕셔너리
        """
        summary = {
            'setup_detected': result['setup_frame_idx'] is not None,
            'release_detected': result['release_frame_idx'] is not None,
        }
        
        if result['setup_frame_idx'] is not None:
            setup_data = self.frames_data[result['setup_frame_idx']]
            setup_analysis = self.pose_analyzer.analyze_shooting_form(setup_data['pose_data'])
            
            summary['setup_analysis'] = setup_analysis
            summary['setup_time'] = result['setup_frame_idx'] / result['fps'] if result['fps'] > 0 else 0
        
        if result['release_frame_idx'] is not None:
            release_data = self.frames_data[result['release_frame_idx']]
            release_analysis = self.pose_analyzer.analyze_shooting_form(release_data['pose_data'])
            
            summary['release_analysis'] = release_analysis
            summary['release_time'] = result['release_frame_idx'] / result['fps'] if result['fps'] > 0 else 0
        
        # Setup과 Release 간의 변화
        if result['setup_frame_idx'] is not None and result['release_frame_idx'] is not None:
            setup_elbow = self.elbow_angles[result['setup_frame_idx']]
            release_elbow = self.elbow_angles[result['release_frame_idx']]
            
            if setup_elbow is not None and release_elbow is not None:
                summary['elbow_angle_change'] = release_elbow - setup_elbow
                summary['shot_duration'] = (result['release_frame_idx'] - result['setup_frame_idx']) / result['fps']
            
            # 공의 궤적 분석 추가
            ball_velocity = self.trajectory_analyzer.calculate_release_velocity(
                self.ball_positions,
                result['fps'],
                result['release_frame_idx']
            )
            
            release_angle = self.trajectory_analyzer.calculate_release_angle(
                self.ball_positions,
                result['release_frame_idx']
            )
            
            summary['ball_velocity'] = ball_velocity
            summary['release_angle'] = release_angle
        
        return summary
    
    def create_annotated_frame(self, frame_idx: int, label: str = "") -> np.ndarray:
        """
        분석 결과가 표시된 프레임 생성
        
        Args:
            frame_idx: 프레임 인덱스
            label: 프레임 라벨 (예: "Setup", "Release")
            
        Returns:
            주석이 추가된 프레임
        """
        if frame_idx >= len(self.frames_data):
            return None
        
        data = self.frames_data[frame_idx]
        frame = data['frame'].copy()
        
        # 포즈 그리기
        if data['pose_data'] is not None:
            frame = self.pose_analyzer.draw_pose(frame, data['pose_data'])
        
        # 공 그리기
        if data['ball_info'] is not None:
            frame = self.ball_detector.draw_ball(frame, data['ball_info'])
        
        # 라벨 표시
        if label:
            cv2.putText(frame, label, (30, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        
        # 팔꿈치 각도 표시
        if data['elbow_angle'] is not None:
            angle_text = f"Elbow: {data['elbow_angle']:.1f} deg"
            cv2.putText(frame, angle_text, (30, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        return frame
    
    def create_annotated_video(self, output_path: str, fps: float = 30.0) -> str:
        """
        전체 슛 과정에 주석이 달린 영상 생성
        
        Args:
            output_path: 출력 비디오 경로
            fps: 프레임 레이트
            
        Returns:
            생성된 비디오 파일 경로
        """
        if len(self.frames_data) == 0:
            return None
        
        # 첫 프레임으로 비디오 설정
        first_frame = self.frames_data[0]['frame']
        height, width = first_frame.shape[:2]
        
        # H.264 코덱 사용 (더 호환성 좋음)
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        effective_fps = fps if fps > 0 else 30.0 # 모든 프레임 처리
        out = cv2.VideoWriter(output_path, fourcc, effective_fps, (width, height))
        
        if not out.isOpened():
            # 코덱 실패시 대체 시도
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, effective_fps, (width, height))
        
        # setup_frame_idx와 release_frame_idx를 frames_data 인덱스로 변환
        setup_data_idx = None
        release_data_idx = None
        
        if self.setup_frame_idx is not None:
            for i, data in enumerate(self.frames_data):
                if data['frame_idx'] == self.setup_frame_idx:
                    setup_data_idx = i
                    break
        
        if self.release_frame_idx is not None:
            for i, data in enumerate(self.frames_data):
                if data['frame_idx'] == self.release_frame_idx:
                    release_data_idx = i
                    break
        
        for i, data in enumerate(self.frames_data):
            frame = data['frame'].copy()
            
            # 포즈 그리기
            if data['pose_data'] is not None:
                frame = self.pose_analyzer.draw_pose(frame, data['pose_data'])
            
            # 공 그리기
            if data['ball_info'] is not None:
                frame = self.ball_detector.draw_ball(frame, data['ball_info'])
            
            # Setup 프레임 표시
            if setup_data_idx is not None and i == setup_data_idx:
                cv2.putText(frame, "SETUP", (30, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            
            # Release 프레임 표시
            if release_data_idx is not None and i == release_data_idx:
                cv2.putText(frame, "RELEASE", (30, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 255), 3)
            
            # 팔꿈치 각도 표시
            if data['elbow_angle'] is not None:
                angle_text = f"Elbow: {data['elbow_angle']:.1f} deg"
                cv2.putText(frame, angle_text, (30, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            
            # 프레임 번호 표시
            frame_text = f"Frame: {data['frame_idx']}"
            cv2.putText(frame, frame_text, (30, height - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            
            out.write(frame)
        
        out.release()
        return output_path
    
    def _analyze_shot_states(self):
        """
        전체 프레임 데이터를 순회하며 상태 머신 기반으로 Setup과 Release를 찾습니다.
        
        상태 0 (대기): 손목이 어깨보다 아래에 있음 (드리블 중).
        상태 1 (상승): 손목이 어깨 위로 올라감 (슛 시작).
        상태 2 (셋업 감지): 팔꿈치 각도가 줄어들다가 다시 펴지기 직전의 최소값(Valley).
        상태 3 (릴리즈 감지): 공이 손에서 떠나는 순간 (거리가 멀어짐).
        """
        
        # 1. 상승 구간(Rising Phase) 찾기
        # 손목이 어깨 위로 올라가는 시점부터 슛 동작으로 간주
        rising_start_idx = -1
        
        for i in range(len(self.frames_data)):
            wrist_y = self.wrist_y_positions[i]
            shoulder_y = self.shoulder_y_positions[i]
            
            if wrist_y is not None and shoulder_y is not None:
                # Y좌표는 위로 갈수록 작아짐. wrist_y < shoulder_y 면 손목이 어깨보다 위에 있는 것
                if wrist_y < shoulder_y:
                    rising_start_idx = i
                    break
        
        # 상승 구간을 못 찾았더라도, 릴리즈가 확실하면 릴리즈를 기준으로 역추적 가능
        # 일단 rising_start_idx가 -1이면 0부터 시작
        search_start_idx = rising_start_idx if rising_start_idx != -1 else 0

        # 2. 릴리즈(Release) 찾기
        # 공이 손에서 떠나는 순간 (거리 기반)
        
        release_idx = -1
        is_holding = False
        
        # 동적 임계값 계산을 위한 어깨 너비 측정
        avg_shoulder_width = 0
        width_count = 0
        
        for i in range(search_start_idx, len(self.frames_data)):
            data = self.frames_data[i]
            if data['pose_data'] and data['pose_data']['keypoints'] is not None:
                kp = data['pose_data']['keypoints']
                ls = kp[self.pose_analyzer.KEYPOINTS['left_shoulder']]
                rs = kp[self.pose_analyzer.KEYPOINTS['right_shoulder']]
                if ls[0] > 0 and rs[0] > 0:
                    width = np.sqrt((ls[0] - rs[0])**2 + (ls[1] - rs[1])**2)
                    avg_shoulder_width += width
                    width_count += 1
        
        if width_count > 0:
            avg_shoulder_width /= width_count
            # 어깨 너비의 0.8배를 임계값으로 사용 (손과 공의 거리)
            dynamic_threshold = avg_shoulder_width * 0.8
        else:
            dynamic_threshold = self.CLOSE_DISTANCE_THRESHOLD # 기본값 150
            
        # 상승 시작점부터 탐색
        for i in range(search_start_idx, len(self.frames_data)):
            data = self.frames_data[i]
            # 공과 손의 거리 계산
            dist = self._calculate_ball_hand_distance(data['ball_pos'], data['pose_data'])
            
            if dist is not None:
                # 공이 손 근처에 있음
                if dist < dynamic_threshold:
                    is_holding = True
                
                # 잡고 있다가(is_holding) 거리가 임계값을 넘어가면 릴리즈로 판단
                if is_holding and dist > dynamic_threshold:
                    # 바로 이 순간이 릴리즈!
                    release_idx = i
                    break
        
        # 거리 기반으로 못 찾았을 경우 (공 인식이 안되거나 등), 기존의 팔꿈치/손목 높이 로직 사용 (Fallback)
        if release_idx == -1:
            max_elbow_angle = -1
            max_elbow_idx = -1
            min_wrist_y = 9999 # Y좌표 최소가 가장 높은 위치
            min_wrist_idx = -1
            
            for i in range(search_start_idx, len(self.frames_data)):
                angle = self.elbow_angles[i]
                wrist_y = self.wrist_y_positions[i]
                
                if angle is not None:
                    if angle > max_elbow_angle:
                        max_elbow_angle = angle
                        max_elbow_idx = i
                
                if wrist_y is not None:
                    if wrist_y < min_wrist_y:
                        min_wrist_y = wrist_y
                        min_wrist_idx = i
            
            if max_elbow_idx != -1:
                release_idx = max_elbow_idx
            elif min_wrist_idx != -1:
                release_idx = min_wrist_idx
        
        if release_idx != -1:
            self.release_frame_idx = release_idx
        else:
            return # 릴리즈 못 찾음

        # 3. 셋업(Setup) 찾기
        # 릴리즈 시점 기준 과거 1.5초(45프레임) ~ 2초(60프레임) 구간 탐색
        # 상승 시작점(rising_start_idx)에 구애받지 않고 릴리즈 기준으로 역추적
        
        min_setup_angle = 180
        min_setup_idx = -1
        
        search_end = max(0, self.release_frame_idx - 2) # 릴리즈 직전
        search_start = max(0, self.release_frame_idx - 60) # 최대 2초 전
            
        for i in range(search_start, search_end):
            angle = self.elbow_angles[i]
            if angle is not None:
                if angle < min_setup_angle:
                    min_setup_angle = angle
                    min_setup_idx = i
        
        if min_setup_idx != -1:
            self.setup_frame_idx = min_setup_idx
        else:
            # 셋업을 못 찾았으면 검색 시작점을 셋업으로 간주 (차선책)
            self.setup_frame_idx = search_start


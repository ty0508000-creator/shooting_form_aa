"""
YOLO11-Pose 기반 포즈 분석 모듈

이 모듈은 Ultralytics의 YOLO11-Pose 모델을 사용하여
농구 슛 영상에서 사람의 17개 관절 포인트를 추적하고
각도 및 거리를 계산합니다.
"""

import cv2
import numpy as np
from ultralytics import YOLO
from typing import Dict, List, Tuple, Optional


class PoseAnalyzer:
    """YOLO11-Pose를 사용한 포즈 분석 클래스"""
    
    # YOLO11-Pose 관절 인덱스 (COCO keypoints format)
    KEYPOINTS = {
        'nose': 0,
        'left_eye': 1,
        'right_eye': 2,
        'left_ear': 3,
        'right_ear': 4,
        'left_shoulder': 5,
        'right_shoulder': 6,
        'left_elbow': 7,
        'right_elbow': 8,
        'left_wrist': 9,
        'right_wrist': 10,
        'left_hip': 11,
        'right_hip': 12,
        'left_knee': 13,
        'right_knee': 14,
        'left_ankle': 15,
        'right_ankle': 16
    }
    
    def __init__(self, model_name: str = 'yolo11x-pose.pt', conf_threshold: float = 0.5):
        """
        포즈 분석기 초기화
        
        Args:
            model_name: YOLO11 모델 이름 (n, s, m, l, x)
            conf_threshold: 신뢰도 임계값
        """
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        
    def _calculate_iou(self, box1, box2):
        """두 박스 간의 IoU(Intersection over Union) 계산"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0

    def detect_pose(self, frame: np.ndarray, target_id: Optional[int] = None, last_bbox: Optional[np.ndarray] = None) -> Optional[Dict]:
        """
        단일 프레임에서 포즈 감지
        
        Args:
            frame: BGR 이미지 프레임
            target_id: 추적할 특정 사람의 ID (None이면 가장 큰 사람 선택)
            last_bbox: 마지막으로 감지된 바운딩 박스 (ID 추적 실패 시 사용)
            
        Returns:
            포즈 데이터 딕셔너리 (keypoints, confidence 등) 또는 None
        """
        # track=True로 설정하여 ID 추적 활성화
        results = self.model.track(frame, conf=self.conf_threshold, persist=True, verbose=False)
        
        if len(results) == 0 or results[0].keypoints is None:
            return None
            
        keypoints_data = results[0].keypoints
        boxes_data = results[0].boxes
        
        if keypoints_data.xy.shape[0] == 0:
            return None
            
        # 감지된 사람들의 ID 확인
        track_ids = boxes_data.id
        if track_ids is None:
            # ID가 없는 경우 (첫 프레임 등) 가장 큰 사람 선택
            track_ids = np.arange(len(boxes_data))
        else:
            track_ids = track_ids.cpu().numpy().astype(int)
            
        selected_idx = 0
        
        if target_id is not None:
            # 지정된 ID의 사람 찾기
            found = False
            for i, tid in enumerate(track_ids):
                if tid == target_id:
                    selected_idx = i
                    found = True
                    break
            
            if not found:
                # ID를 못 찾았지만 마지막 위치가 있다면, 가장 가까운 사람(IoU 높은 사람) 찾기
                if last_bbox is not None:
                    max_iou = 0
                    best_idx = -1
                    
                    for i in range(len(boxes_data)):
                        curr_box = boxes_data.xyxy[i].cpu().numpy()
                        iou = self._calculate_iou(last_bbox, curr_box)
                        if iou > max_iou:
                            max_iou = iou
                            best_idx = i
                    
                    # IoU가 0.3 이상이면 같은 사람으로 간주
                    if max_iou > 0.3:
                        selected_idx = best_idx
                    else:
                        return None
                else:
                    return None  # 지정된 사람이 화면에서 사라짐
        else:
            # 가장 큰 사람 선택 (기본값)
            max_area = 0
            for i in range(len(boxes_data)):
                box = boxes_data.xyxy[i].cpu().numpy()
                area = (box[2] - box[0]) * (box[3] - box[1])
                if area > max_area:
                    max_area = area
                    selected_idx = i
        
        # 선택된 사람의 데이터 반환
        keypoints = keypoints_data.xy[selected_idx].cpu().numpy()
        confidences = keypoints_data.conf[selected_idx].cpu().numpy() if keypoints_data.conf is not None else np.ones(17)
        bbox = boxes_data.xyxy[selected_idx].cpu().numpy()
        current_id = track_ids[selected_idx] if selected_idx < len(track_ids) else -1
        
        return {
            'keypoints': keypoints,
            'confidences': confidences,
            'bbox': bbox,
            'track_id': current_id
        }
    
    def detect_all_poses(self, frame: np.ndarray) -> List[Dict]:
        """
        프레임 내의 모든 사람을 감지하여 반환 (선택용)
        
        Args:
            frame: BGR 이미지 프레임
            
        Returns:
            감지된 모든 사람의 정보 리스트 [{'id': int, 'bbox': [x1,y1,x2,y2], 'confidence': float}, ...]
        """
        # track=True로 설정하여 ID 할당
        results = self.model.track(frame, conf=self.conf_threshold, persist=True, verbose=False)
        
        detected_people = []
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            track_ids = boxes.id
            
            if track_ids is not None:
                track_ids = track_ids.cpu().numpy().astype(int)
                boxes_xyxy = boxes.xyxy.cpu().numpy()
                
                for i, track_id in enumerate(track_ids):
                    bbox = boxes_xyxy[i]
                    detected_people.append({
                        'id': int(track_id),
                        'bbox': bbox,
                        'confidence': float(boxes.conf[i]) if boxes.conf is not None else 1.0
                    })
                    
        return detected_people
    
    def calculate_angle(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """
        세 점으로 이루어진 각도 계산 (p2가 꼭짓점)
        
        Args:
            p1, p2, p3: [x, y] 좌표
            
        Returns:
            각도 (degree)
        """
        v1 = p1 - p2
        v2 = p3 - p2
        
        # 벡터의 크기가 0인 경우 처리
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        cos_angle = np.dot(v1, v2) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)  # 수치 안정성
        
        angle = np.arccos(cos_angle)
        return np.degrees(angle)
    
    def get_elbow_angle(self, pose_data: Dict, side: str = 'right') -> Optional[float]:
        """
        팔꿈치 각도 계산
        
        Args:
            pose_data: detect_pose()의 결과
            side: 'left' 또는 'right'
            
        Returns:
            팔꿈치 각도 (degree) 또는 None
        """
        if pose_data is None:
            return None
        
        keypoints = pose_data['keypoints']
        
        if side == 'right':
            shoulder = keypoints[self.KEYPOINTS['right_shoulder']]
            elbow = keypoints[self.KEYPOINTS['right_elbow']]
            wrist = keypoints[self.KEYPOINTS['right_wrist']]
        else:
            shoulder = keypoints[self.KEYPOINTS['left_shoulder']]
            elbow = keypoints[self.KEYPOINTS['left_elbow']]
            wrist = keypoints[self.KEYPOINTS['left_wrist']]
        
        # 키포인트가 감지되지 않은 경우 (0, 0)
        if np.all(elbow == 0) or np.all(shoulder == 0) or np.all(wrist == 0):
            return None
        
        return self.calculate_angle(shoulder, elbow, wrist)
    
    def get_knee_angle(self, pose_data: Dict, side: str = 'right') -> Optional[float]:
        """
        무릎 각도 계산
        
        Args:
            pose_data: detect_pose()의 결과
            side: 'left' 또는 'right'
            
        Returns:
            무릎 각도 (degree) 또는 None
        """
        if pose_data is None:
            return None
        
        keypoints = pose_data['keypoints']
        
        if side == 'right':
            hip = keypoints[self.KEYPOINTS['right_hip']]
            knee = keypoints[self.KEYPOINTS['right_knee']]
            ankle = keypoints[self.KEYPOINTS['right_ankle']]
        else:
            hip = keypoints[self.KEYPOINTS['left_hip']]
            knee = keypoints[self.KEYPOINTS['left_knee']]
            ankle = keypoints[self.KEYPOINTS['left_ankle']]
        
        if np.all(hip == 0) or np.all(knee == 0) or np.all(ankle == 0):
            return None
        
        return self.calculate_angle(hip, knee, ankle)
    
    def get_arm_extension(self, pose_data: Dict, side: str = 'right') -> Optional[float]:
        """
        팔 신전도 계산 (어깨-팔꿈치-손목이 일직선에 가까운 정도)
        
        Returns:
            180도에 가까울수록 완전히 펴진 상태
        """
        return self.get_elbow_angle(pose_data, side)
    
    def get_wrist_height(self, pose_data: Dict, side: str = 'right') -> Optional[float]:
        """
        손목의 높이 반환 (y 좌표, 낮을수록 위쪽)
        
        Returns:
            손목의 y 좌표
        """
        if pose_data is None:
            return None
        
        keypoints = pose_data['keypoints']
        wrist_idx = self.KEYPOINTS[f'{side}_wrist']
        wrist = keypoints[wrist_idx]
        
        if np.all(wrist == 0):
            return None
        
        return wrist[1]
    
    def draw_pose(self, frame: np.ndarray, pose_data: Dict) -> np.ndarray:
        """
        프레임에 포즈 스켈레톤 그리기
        
        Args:
            frame: 원본 프레임
            pose_data: detect_pose()의 결과
            
        Returns:
            포즈가 그려진 프레임
        """
        if pose_data is None:
            return frame
        
        frame_copy = frame.copy()
        keypoints = pose_data['keypoints']
        confidences = pose_data['confidences']
        
        # 연결선 정의 (COCO skeleton)
        skeleton = [
            [0, 1], [0, 2], [1, 3], [2, 4],  # 얼굴
            [5, 6],  # 어깨
            [5, 7], [7, 9],  # 왼팔
            [6, 8], [8, 10],  # 오른팔
            [5, 11], [6, 12],  # 몸통
            [11, 12],  # 골반
            [11, 13], [13, 15],  # 왼다리
            [12, 14], [14, 16]  # 오른다리
        ]
        
        # 선 그리기
        for connection in skeleton:
            pt1_idx, pt2_idx = connection
            pt1 = keypoints[pt1_idx]
            pt2 = keypoints[pt2_idx]
            
            if (np.all(pt1 != 0) and np.all(pt2 != 0) and 
                confidences[pt1_idx] > 0.5 and confidences[pt2_idx] > 0.5):
                cv2.line(frame_copy, 
                        tuple(pt1.astype(int)), 
                        tuple(pt2.astype(int)), 
                        (0, 255, 0), 2)
        
        # 관절점 그리기
        for i, (kp, conf) in enumerate(zip(keypoints, confidences)):
            if not np.all(kp == 0) and conf > 0.5:
                cv2.circle(frame_copy, tuple(kp.astype(int)), 4, (0, 0, 255), -1)
        
        return frame_copy
    
    def analyze_shooting_form(self, pose_data: Dict, shooting_hand: str = 'right') -> Dict:
        """
        슈팅 폼 종합 분석
        
        Args:
            pose_data: detect_pose()의 결과
            shooting_hand: 'right' 또는 'left'
            
        Returns:
            분석 결과 딕셔너리
        """
        if pose_data is None:
            return {}
        
        # 슈팅팔 설정
        shooting_arm = shooting_hand
        
        analysis = {
            'elbow_angle': self.get_elbow_angle(pose_data, shooting_arm),
            'knee_angle': self.get_knee_angle(pose_data, shooting_arm),
            'arm_extension': self.get_arm_extension(pose_data, shooting_arm),
            'wrist_height': self.get_wrist_height(pose_data, shooting_arm),
            'shooting_arm': shooting_arm
        }
        
        return analysis

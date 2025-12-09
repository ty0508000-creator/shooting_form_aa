"""
AI 코칭 피드백 생성 모듈 (자유투 전용)

자유투 슛 분석 결과를 바탕으로 구체적이고 실용적인 개선점을 제안합니다.
자유투는 수비 압박이 없으므로 일관성, 정확성, 루틴에 집중합니다.
"""

from typing import Dict, List, Optional
from trajectory_analyzer import TrajectoryAnalyzer


class FeedbackGenerator:
    """AI 코칭 피드백 생성 클래스 (자유투 전용)"""
    
    # 이상적인 자유투 폼 기준
    IDEAL_SETUP_ELBOW = 95  # 준비 자세 팔꿈치 각도
    IDEAL_RELEASE_ELBOW = 160  # 발사 시 팔꿈치 각도
    IDEAL_KNEE = 100  # 무릎 각도
    OPTIMAL_SHOT_DURATION = (0.3, 0.5)  # 자유투 최적 동작 시간 (초)
    
    def __init__(self):
        """피드백 생성기 초기화"""
        self.trajectory_analyzer = TrajectoryAnalyzer()
    
    def generate_feedback(self, shot_summary: Dict) -> Dict[str, List[str]]:
        """
        종합 피드백 생성
        
        Args:
            shot_summary: ShotDetector.get_shot_summary()의 결과
            
        Returns:
            피드백 딕셔너리 (good_points, improvements, tips)
        """
        feedback = {
            'good_points': [],      # 잘된 점
            'improvements': [],     # 개선이 필요한 점
            'tips': []             # 연습 팁
        }
        
        # Setup 분석
        if 'setup_analysis' in shot_summary:
            setup_feedback = self._analyze_setup(shot_summary['setup_analysis'])
            feedback['good_points'].extend(setup_feedback['good_points'])
            feedback['improvements'].extend(setup_feedback['improvements'])
        
        # Release 분석
        if 'release_analysis' in shot_summary:
            release_feedback = self._analyze_release(shot_summary['release_analysis'])
            feedback['good_points'].extend(release_feedback['good_points'])
            feedback['improvements'].extend(release_feedback['improvements'])
        
        # Setup과 Release 비교 분석
        if 'elbow_angle_change' in shot_summary:
            transition_feedback = self._analyze_transition(shot_summary)
            feedback['good_points'].extend(transition_feedback['good_points'])
            feedback['improvements'].extend(transition_feedback['improvements'])
        
        # 물리학 기반 궤적 분석
        physics_feedback = self._analyze_physics(shot_summary)
        if physics_feedback:
            feedback['good_points'].extend(physics_feedback['good_points'])
            feedback['improvements'].extend(physics_feedback['improvements'])
        
        # 일반 팁 추가
        feedback['tips'] = self._generate_general_tips(feedback['improvements'])
        
        return feedback
    
    def _analyze_setup(self, setup_analysis: Dict) -> Dict[str, List[str]]:
        """Setup 자세 분석"""
        feedback = {'good_points': [], 'improvements': []}
        
        elbow_angle = setup_analysis.get('elbow_angle')
        knee_angle = setup_analysis.get('knee_angle')
        
        # 팔꿈치 각도 체크 (사용자 요청: 45~60도 또는 80~100도)
        if elbow_angle is not None:
            # Case 1: 딥 셋업 (Deep Set Point) - 45~60도
            if 45 <= elbow_angle <= 60:
                feedback['good_points'].append(
                    f"✓ 준비 자세의 팔꿈치 각도({elbow_angle:.1f}°)가 '딥 셋업(Deep Set)' 범위(45-60°)에 완벽하게 들어옵니다! "
                    "낮은 자세에서 폭발적인 힘을 낼 수 있는 폼입니다."
                )
            # Case 2: 스탠다드 셋업 (Standard Set Point) - 80~100도
            elif 80 <= elbow_angle <= 100:
                feedback['good_points'].append(
                    f"✓ 준비 자세의 팔꿈치 각도({elbow_angle:.1f}°)가 '스탠다드(Standard)' 범위(80-100°)에 완벽하게 들어옵니다! "
                    "가장 안정적이고 교과서적인 폼입니다."
                )
            # Case 3: 너무 굽혀짐 (< 45)
            elif elbow_angle < 45:
                feedback['improvements'].append(
                    f"△ 팔꿈치가 너무 많이 굽혀졌습니다 (현재: {elbow_angle:.1f}°). "
                    "최소 45도 이상으로 펴주세요. 너무 굽히면 슛 동작이 느려질 수 있습니다."
                )
            # Case 4: 애매한 구간 (60 < angle < 80)
            elif 60 < elbow_angle < 80:
                feedback['improvements'].append(
                    f"△ 팔꿈치 각도({elbow_angle:.1f}°)가 다소 애매합니다. "
                    "확실한 '딥 셋업(45-60°)'을 하거나, 안정적인 '스탠다드 셋업(80-100°)' 중 하나를 선택해보세요."
                )
            # Case 5: 너무 펴짐 (> 100)
            else:
                feedback['improvements'].append(
                    f"△ 준비 자세에서 팔꿈치가 너무 펴져 있습니다 (현재: {elbow_angle:.1f}°). "
                    "80-100도 사이로 굽혀서 공을 안정적으로 받치세요."
                )
        
        # 무릎 각도 체크
        if knee_angle is not None:
            if 90 <= knee_angle <= 120:
                feedback['good_points'].append(
                    f"✓ 무릎 각도({knee_angle:.1f}°)가 적절합니다!"
                )
            elif knee_angle < 90:
                feedback['improvements'].append(
                    f"△ 무릎을 덜 굽히세요 (현재: {knee_angle:.1f}°). "
                    "너무 깊이 앉으면 균형을 잃기 쉽습니다."
                )
            else:
                feedback['improvements'].append(
                    f"△ 무릎을 조금 더 굽히세요 (현재: {knee_angle:.1f}°). "
                    "다리의 힘을 활용하면 더 멀리 던질 수 있습니다."
                )
        
        return feedback
    
    def _analyze_release(self, release_analysis: Dict) -> Dict[str, List[str]]:
        """Release 자세 분석"""
        feedback = {'good_points': [], 'improvements': []}
        
        elbow_angle = release_analysis.get('arm_extension')
        
        # 팔 신전도 체크
        if elbow_angle is not None:
            if elbow_angle >= 150:
                feedback['good_points'].append(
                    f"✓ 발사 시 팔을 충분히 폈습니다({elbow_angle:.1f}°)! 완벽한 Follow-through입니다."
                )
            elif elbow_angle >= 140:
                feedback['good_points'].append(
                    f"✓ 발사 시 팔 신전이 양호합니다({elbow_angle:.1f}°)."
                )
            else:
                feedback['improvements'].append(
                    f"△ 공을 놓을 때 팔을 더 펴세요 (현재: {elbow_angle:.1f}°, 권장: 150° 이상). "
                    "팔을 완전히 펴야 공에 충분한 힘과 회전을 줄 수 있습니다."
                )
        
        return feedback
    
    def _analyze_transition(self, shot_summary: Dict) -> Dict[str, List[str]]:
        """Setup에서 Release로의 전환 분석 (자유투 전용)"""
        feedback = {'good_points': [], 'improvements': []}
        
        angle_change = shot_summary.get('elbow_angle_change')
        shot_duration = shot_summary.get('shot_duration')
        
        # 팔꿈치 각도 변화량 체크
        if angle_change is not None:
            if angle_change >= 60:
                feedback['good_points'].append(
                    f"✓ 팔꿈치 각도 변화({angle_change:.1f}°)가 충분하여 공에 좋은 힘을 전달했습니다!"
                )
            elif angle_change >= 40:
                feedback['good_points'].append(
                    f"✓ 적절한 팔 동작입니다({angle_change:.1f}° 변화)."
                )
            else:
                feedback['improvements'].append(
                    f"△ 팔을 더 역동적으로 사용하세요 (각도 변화: {angle_change:.1f}°). "
                    "준비 자세에서 발사까지 팔꿈치를 크게 펴는 동작이 중요합니다."
                )
        
        # 자유투 동작 시간 체크 (일관성 중시)
        if shot_duration is not None:
            if self.OPTIMAL_SHOT_DURATION[0] <= shot_duration <= self.OPTIMAL_SHOT_DURATION[1]:
                feedback['good_points'].append(
                    f"✓ 자유투 동작 타이밍({shot_duration:.2f}초)이 이상적입니다! "
                    "일관된 리듬을 유지하고 있습니다."
                )
            elif shot_duration < self.OPTIMAL_SHOT_DURATION[0]:
                feedback['improvements'].append(
                    f"△ 자유투 동작이 너무 빠릅니다({shot_duration:.2f}초, 권장: {self.OPTIMAL_SHOT_DURATION[0]}-{self.OPTIMAL_SHOT_DURATION[1]}초). "
                    "자유투는 서두를 필요가 없습니다. 자신만의 루틴을 만들고 천천히 집중하세요. "
                    "심호흡 → 자세 잡기 → 목표 응시 → 발사 순서를 지키세요."
                )
            else:
                feedback['improvements'].append(
                    f"△ 자유투 동작이 느립니다({shot_duration:.2f}초, 권장: {self.OPTIMAL_SHOT_DURATION[0]}-{self.OPTIMAL_SHOT_DURATION[1]}초). "
                    "동작이 너무 길어지면 불필요한 생각이 개입될 수 있습니다. "
                    "편안하되 간결한 동작을 유지하세요."
                )
        
        return feedback
    
    def _analyze_physics(self, shot_summary: Dict) -> Dict[str, List[str]]:
        """물리학 기반 궤적 분석"""
        feedback = {'good_points': [], 'improvements': []}
        
        # 필요한 데이터 추출
        setup_analysis = shot_summary.get('setup_analysis', {})
        release_analysis = shot_summary.get('release_analysis', {})
        
        elbow_angle = release_analysis.get('arm_extension')
        knee_angle = setup_analysis.get('knee_angle')
        ball_velocity = shot_summary.get('ball_velocity')
        release_angle = shot_summary.get('release_angle')
        
        # 데이터가 없으면 분석 불가
        if not any([ball_velocity, release_angle]):
            return feedback
        
        # 물리학 분석 수행
        physics_result = self.trajectory_analyzer.analyze_shot_physics(
            elbow_angle=elbow_angle,
            knee_angle=knee_angle,
            ball_velocity=ball_velocity,
            release_angle=release_angle
        )
        
        # 결과를 피드백에 추가
        feedback['good_points'] = physics_result.get('recommendations', [])
        feedback['improvements'] = physics_result.get('problems', [])
        
        return feedback
    
    def _generate_general_tips(self, improvements: List[str]) -> List[str]:
        """개선점에 기반한 자유투 연습 팁 생성"""
        tips = []
        
        # 개선점이 있는 경우에만 팁 제공
        if len(improvements) == 0:
            tips.append("🎯 완벽한 자유투 폼입니다! 이 일관성을 유지하며 매일 100개씩 연습하세요.")
            tips.append("📊 프로 선수들의 자유투 성공률: 스티브 내쉬 90.4%, 스테판 커리 90.8%")
            return tips
        
        # 팔꿈치 관련 개선점
        if any('팔꿈치' in imp for imp in improvements):
            tips.append(
                "💡 팔꿈치 교정 팁: 거울이나 벽 앞에서 슛 동작을 반복하며 팔꿈치가 "
                "바깥쪽(귀 옆)을 향하지 않도록 주의하세요. 팔꿈치는 항상 림을 향해야 합니다."
            )
        
        # 무릎 관련 개선점
        if any('무릎' in imp for imp in improvements):
            tips.append(
                "💡 하체 활용 팁: 자유투는 팔만이 아닌 전신 동작입니다. "
                "무릎 굽히기 → 펴기 동작과 팔 동작의 타이밍을 일치시키세요. "
                "하체에서 시작된 에너지가 손끝까지 자연스럽게 전달되어야 합니다."
            )
        
        # 팔 신전 관련 개선점
        if any('팔을' in imp and '펴' in imp for imp in improvements):
            tips.append(
                "💡 Follow-through 연습: 슛 후 손이 '과자 통에 손 넣는 모양(Goose neck)'이 "
                "되도록 손목을 부드럽게 꺾는 연습을 하세요. 손가락 끝으로 공을 릴리즈하며 "
                "백스핀을 만드는 것이 중요합니다."
            )
        
        # 타이밍 관련 개선점
        if any('동작' in imp and ('빠릅' in imp or '느립' in imp) for imp in improvements):
            tips.append(
                "💡 자유투 루틴 만들기: 자신만의 일관된 루틴을 만드세요. "
                "예시: 공 3번 드리블 → 심호흡 → 림 응시 → 무릎 굽히기 → 발사. "
                "매번 같은 순서, 같은 리듬으로 연습하면 성공률이 크게 향상됩니다."
            )
        
        # 일반 팁 (자유투 특화)
        if len(improvements) >= 3:
            tips.append(
                "💡 자유투는 근육 기억입니다: 너무 많은 것을 한 번에 고치려 하지 마세요. "
                "한 가지 요소를 2주 동안 집중 연습한 후, 다음 요소로 넘어가세요. "
                "자유투는 멘탈이 50%입니다 - 긴장을 풀고 자신감을 가지세요."
            )
        else:
            tips.append(
                "💡 꾸준한 연습: 매일 같은 시간에 자유투 50-100개를 쏘세요. "
                "일관성이 자유투 성공의 핵심입니다."
            )
        
        return tips
    
    def generate_score(self, shot_summary: Dict) -> int:
        """
        슛 폼 점수 계산 (0-100점) - 물리학 점수 포함
        
        Args:
            shot_summary: 슛 분석 요약
            
        Returns:
            점수 (0-100)
        """
        # 기본 폼 점수 (70점 만점)
        form_score = 70
        
        # Setup 팔꿈치 각도 (최대 20점 감점)
        if 'setup_analysis' in shot_summary and shot_summary['setup_analysis'].get('elbow_angle'):
            elbow = shot_summary['setup_analysis']['elbow_angle']
            
            # 두 가지 이상적인 범위 (45-60 또는 80-100)
            # 각 범위와의 거리 계산
            dist_range1 = 0
            if elbow < 45:
                dist_range1 = 45 - elbow
            elif elbow > 60:
                dist_range1 = elbow - 60
                
            dist_range2 = 0
            if elbow < 80:
                dist_range2 = 80 - elbow
            elif elbow > 100:
                dist_range2 = elbow - 100
            
            # 가장 가까운 범위와의 거리 선택
            deviation = min(dist_range1, dist_range2)
            
            # 범위 안에 있으면(deviation=0) 감점 없음
            # 범위 밖이면 1도당 0.5점 감점
            form_score -= min(deviation * 0.5, 20)
        
        # Release 팔 신전 (최대 15점 감점)
        if 'release_analysis' in shot_summary and shot_summary['release_analysis'].get('arm_extension'):
            extension = shot_summary['release_analysis']['arm_extension']
            if extension < 150:
                form_score -= (150 - extension) * 0.3
        
        # 각도 변화량 (최대 10점 감점)
        if 'elbow_angle_change' in shot_summary:
            change = shot_summary['elbow_angle_change']
            if change < 60:
                form_score -= (60 - change) * 0.2
        
        # 타이밍 (최대 10점 감점)
        if 'shot_duration' in shot_summary:
            duration = shot_summary['shot_duration']
            if duration < self.OPTIMAL_SHOT_DURATION[0] or duration > self.OPTIMAL_SHOT_DURATION[1]:
                form_score -= 10
        
        # 물리학 점수 (30점 만점)
        physics_score = 30
        
        setup_analysis = shot_summary.get('setup_analysis', {})
        release_analysis = shot_summary.get('release_analysis', {})
        
        elbow_angle = release_analysis.get('arm_extension')
        knee_angle = setup_analysis.get('knee_angle')
        ball_velocity = shot_summary.get('ball_velocity')
        release_angle = shot_summary.get('release_angle')
        
        if any([ball_velocity, release_angle]):
            physics_result = self.trajectory_analyzer.analyze_shot_physics(
                elbow_angle=elbow_angle,
                knee_angle=knee_angle,
                ball_velocity=ball_velocity,
                release_angle=release_angle
            )
            # 물리학 점수를 30점 만점으로 변환
            physics_score = physics_result['physics_score'] * 0.3
        
        total_score = form_score + physics_score
        
        return max(0, min(100, int(total_score)))
    
    def get_score_grade(self, score: int) -> str:
        """
        점수에 따른 등급 반환
        
        Args:
            score: 점수 (0-100)
            
        Returns:
            등급 문자열
        """
        if score >= 90:
            return "S급 (프로 수준) 🏆"
        elif score >= 80:
            return "A급 (매우 우수) 🥇"
        elif score >= 70:
            return "B급 (우수) 🥈"
        elif score >= 60:
            return "C급 (양호) 🥉"
        elif score >= 50:
            return "D급 (보통) 📊"
        else:
            return "E급 (연습 필요) 💪"

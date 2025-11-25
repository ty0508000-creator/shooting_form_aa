"""
🏀 AI 농구 슛폼 교정기 - 메인 애플리케이션

Streamlit 기반 웹 인터페이스
"""

import streamlit as st
import cv2
import os
import tempfile
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# 로컬 모듈 임포트
from config import Config
from pose_analyzer import PoseAnalyzer
from ball_detector import BallDetector
from shot_detector import ShotDetector
from feedback_generator import FeedbackGenerator
from database import ShotDatabase
from utils import (
    bgr_to_rgb, 
    get_video_info, 
    format_time,
    get_file_size_mb,
    is_valid_video_file
)


# 페이지 설정
st.set_page_config(
    page_title=Config.APP_TITLE,
    page_icon=Config.PAGE_ICON,
    layout=Config.LAYOUT,
    initial_sidebar_state=Config.SIDEBAR_STATE
)


def init_session_state():
    """세션 상태 초기화"""
    if 'analyzed' not in st.session_state:
        st.session_state.analyzed = False
    if 'analysis_result' not in st.session_state:
        st.session_state.analysis_result = None


def load_models():
    """모델 로드 (캐싱)"""
    with st.spinner('🤖 AI 모델 로딩 중... (최초 실행 시 시간이 걸릴 수 있습니다)'):
        pose_analyzer = PoseAnalyzer(
            model_name=Config.YOLO_MODEL,
            conf_threshold=Config.POSE_CONFIDENCE
        )
        ball_detector = BallDetector(
            lower_orange=Config.BALL_COLOR_LOWER,
            upper_orange=Config.BALL_COLOR_UPPER,
            min_radius=Config.BALL_MIN_RADIUS,
            max_radius=Config.BALL_MAX_RADIUS
        )
        feedback_generator = FeedbackGenerator()
    
    return pose_analyzer, ball_detector, feedback_generator


def render_analysis_page(db, selected_model):
    """내 슛 분석 페이지"""
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("🎥 영상 업로드")
        
        uploaded_file = st.file_uploader(
            "자유투 영상을 선택하세요",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help=f"최대 파일 크기: {Config.MAX_VIDEO_SIZE_MB}MB"
        )
        
        if uploaded_file is not None:
            # 파일 정보 표시
            file_size = len(uploaded_file.getvalue()) / (1024 * 1024)
            st.success(f"✅ 업로드 완료: {uploaded_file.name} ({file_size:.2f} MB)")
            
            # 임시 파일로 저장
            temp_dir = tempfile.gettempdir()
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                video_path = tmp_file.name
            
            # 비디오 정보 표시
            video_info = get_video_info(video_path)
            if video_info:
                st.info(f"""
                📊 **비디오 정보**
                - 해상도: {video_info['width']}x{video_info['height']}
                - FPS: {video_info['fps']:.2f}
                - 프레임 수: {video_info['frame_count']}
                - 길이: {format_time(video_info['duration'])}
                """)
            
            # 영상 미리보기
            st.video(uploaded_file)
            
            # --- 사람 선택 로직 ---
            target_id = None
            
            # 첫 프레임에서 사람 감지
            cap = cv2.VideoCapture(video_path)
            ret, first_frame = cap.read()
            cap.release()
            
            if ret:
                # 임시 PoseAnalyzer로 감지
                with st.spinner("사람 감지 중..."):
                    temp_pose_analyzer = PoseAnalyzer(model_name=selected_model)
                    detected_people = temp_pose_analyzer.detect_all_poses(first_frame)
                
                if len(detected_people) > 0:
                    st.subheader("👤 분석할 사람 선택")
                    st.info("영상에서 분석할 사람의 ID를 선택해주세요.")
                    
                    # 감지된 사람들에 ID 표시하여 이미지 생성
                    selection_frame = first_frame.copy()
                    options = {}
                    
                    for person in detected_people:
                        pid = person['id']
                        bbox = person['bbox']
                        x1, y1, x2, y2 = map(int, bbox)
                        
                        # 박스 그리기
                        cv2.rectangle(selection_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        # ID 텍스트
                        label = f"ID: {pid}"
                        cv2.putText(selection_frame, label, (x1, y1 - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                        
                        options[pid] = f"ID {pid}"
                    
                    # 이미지 표시
                    st.image(bgr_to_rgb(selection_frame), caption="감지된 사람 (ID를 확인하세요)", use_container_width=True)
                    
                    # 선택 박스
                    selected_option = st.selectbox(
                        "분석할 사람의 ID를 선택하세요:",
                        options=list(options.keys()),
                        format_func=lambda x: options[x]
                    )
                    target_id = selected_option
                else:
                    st.warning("⚠️ 영상 첫 프레임에서 사람이 감지되지 않았습니다.")
            
            # 분석 시작 버튼
            if st.button("🎯 자유투 분석 시작", type="primary", use_container_width=True):
                with st.spinner('🔄 영상 분석 중... 잠시만 기다려주세요'):
                    try:
                        # 모델 로드
                        pose_analyzer = PoseAnalyzer(
                            model_name=selected_model,
                            conf_threshold=Config.POSE_CONFIDENCE
                        )
                        ball_detector = BallDetector()
                        shot_detector = ShotDetector(pose_analyzer, ball_detector)
                        feedback_gen = FeedbackGenerator()
                        
                        # 영상 분석
                        result = shot_detector.analyze_video(video_path, target_id=target_id)
                        
                        # 요약 정보 생성
                        summary = shot_detector.get_shot_summary(result)
                        
                        # 피드백 생성
                        feedback = feedback_gen.generate_feedback(summary)
                        score = feedback_gen.generate_score(summary)
                        grade = feedback_gen.get_score_grade(score)
                        
                        # 주석이 달린 프레임 생성
                        setup_frame = None
                        release_frame = None
                        annotated_video_path = None
                        
                        if result['setup_frame_idx'] is not None:
                            setup_frame = shot_detector.create_annotated_frame(
                                result['setup_frame_idx'], 
                                "SETUP"
                            )
                        
                        if result['release_frame_idx'] is not None:
                            release_frame = shot_detector.create_annotated_frame(
                                result['release_frame_idx'], 
                                "RELEASE"
                            )
                        
                        # 전체 슛 과정 영상 생성
                        with st.spinner("전체 슛 과정 영상 생성 중..."):
                            annotated_video_path = os.path.join(temp_dir, "annotated_shot.mp4")
                            shot_detector.create_annotated_video(annotated_video_path, result['fps'])
                        
                        # 결과 저장
                        st.session_state.analysis_result = {
                            'result': result,
                            'summary': summary,
                            'feedback': feedback,
                            'score': score,
                            'grade': grade,
                            'setup_frame': setup_frame,
                            'release_frame': release_frame,
                            'annotated_video_path': annotated_video_path
                        }
                        st.session_state.analyzed = True
                        
                        st.success("✅ 분석 완료!")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"❌ 분석 중 오류 발생: {str(e)}")
                        st.exception(e)
                    
                    finally:
                        # 임시 파일 삭제
                        if os.path.exists(video_path):
                            os.unlink(video_path)
    
    with col2:
        st.header("📊 분석 결과")
        
        if st.session_state.analyzed and st.session_state.analysis_result:
            result_data = st.session_state.analysis_result
            summary = result_data['summary']
            
            # 점수 표시
            st.markdown(f"### 🎯 슛폼 점수: {result_data['score']}/100")
            st.markdown(f"**등급: {result_data['grade']}**")
            st.progress(result_data['score'] / 100)
            
            # 물리학 분석 결과
            if 'ball_velocity' in summary or 'release_angle' in summary:
                st.markdown("---")
                st.markdown("### 📐 물리학 분석")
                col_phys1, col_phys2 = st.columns(2)
                with col_phys1:
                    if 'ball_velocity' in summary and summary['ball_velocity']:
                        st.metric("공의 속도", f"{summary['ball_velocity']:.2f} m/s", help="권장: 6.5-7.5 m/s")
                with col_phys2:
                    if 'release_angle' in summary and summary['release_angle']:
                        st.metric("발사 각도", f"{summary['release_angle']:.1f}°", help="권장: 48-55°")
            
            # 프로 선수와 비교 (DB 연동)
            st.markdown("---")
            with st.expander("🏆 프로 선수와 비교하기", expanded=True):
                pro_stats = db.get_player_averages()
                if not pro_stats.empty:
                    # 내 데이터
                    my_data = {
                        'Setup Knee': summary.get('setup_analysis', {}).get('knee_angle', 0),
                        'Setup Elbow': summary.get('setup_analysis', {}).get('elbow_angle', 0),
                        'Release Angle': summary.get('release_angle', 0),
                        'Velocity': summary.get('ball_velocity', 0)
                    }
                    
                    # 프로 평균 (전체 평균)
                    avg_pro = {
                        'Setup Knee': pro_stats['avg_setup_knee'].mean(),
                        'Setup Elbow': pro_stats['avg_setup_elbow'].mean(),
                        'Release Angle': pro_stats['avg_release_angle'].mean(),
                        'Velocity': pro_stats['avg_velocity'].mean()
                    }
                    
                    # 레이더 차트 데이터
                    categories = list(my_data.keys())
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatterpolar(
                        r=list(my_data.values()),
                        theta=categories,
                        fill='toself',
                        name='나의 슛'
                    ))
                    fig.add_trace(go.Scatterpolar(
                        r=list(avg_pro.values()),
                        theta=categories,
                        fill='toself',
                        name='프로 평균'
                    ))
                    
                    fig.update_layout(
                        polar=dict(
                            radialaxis=dict(
                                visible=True,
                                range=[0, 180]
                            )),
                        showlegend=True
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.info(f"DB에 등록된 프로 선수 {len(pro_stats)}명의 평균과 비교했습니다.")
                else:
                    st.warning("비교할 프로 선수 데이터가 없습니다. '프로 선수 DB' 탭에서 데이터를 등록해주세요.")

            st.markdown("---")
            
            # 전체 슛 과정 영상 표시
            if result_data.get('annotated_video_path') and os.path.exists(result_data['annotated_video_path']):
                st.subheader("🎬 전체 슛 과정 분석")
                with open(result_data['annotated_video_path'], 'rb') as video_file:
                    video_bytes = video_file.read()
                    st.video(video_bytes)
            
            st.markdown("---")
            
            # Setup & Release 프레임
            col_setup, col_release = st.columns(2)
            with col_setup:
                if result_data['setup_frame'] is not None:
                    st.subheader("📸 Setup")
                    st.image(bgr_to_rgb(result_data['setup_frame']), use_container_width=True)
            with col_release:
                if result_data['release_frame'] is not None:
                    st.subheader("📸 Release")
                    st.image(bgr_to_rgb(result_data['release_frame']), use_container_width=True)
            
            st.markdown("---")
            
            # 피드백
            feedback = result_data['feedback']
            if feedback['good_points']:
                st.subheader("✅ 잘된 점")
                for point in feedback['good_points']:
                    st.success(point)
            if feedback['improvements']:
                st.subheader("💡 개선이 필요한 점")
                for improvement in feedback['improvements']:
                    st.warning(improvement)
            if feedback['tips']:
                st.subheader("🎓 연습 팁")
                for tip in feedback['tips']:
                    st.info(tip)
            
            # 상세 분석 데이터 (확장 가능)
            with st.expander("📈 상세 분석 데이터"):
                st.json(result_data['summary'])
            
            # 다시 분석하기 버튼
            if st.button("🔄 다른 영상 분석하기", use_container_width=True):
                st.session_state.analyzed = False
                st.session_state.analysis_result = None
                st.rerun()
        
        else:
            st.info("👈 왼쪽에서 자유투 영상을 업로드하고 분석을 시작하세요!")
            st.markdown("""
            ### 🎯 최적의 자유투 폼
            **Setup:** 팔꿈치 90°, 무릎 100°
            **Release:** 팔꿈치 170° 이상, 손목 스냅
            """)


def render_db_page(db, selected_model):
    """프로 선수 DB 관리 페이지"""
    st.header("🏆 프로 선수 데이터베이스 관리")
    
    tab1, tab2 = st.tabs(["📝 데이터 등록", "📋 데이터 목록"])
    
    with tab1:
        st.subheader("프로 선수 영상 분석 및 등록")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            uploaded_file = st.file_uploader("프로 선수 영상 업로드", type=['mp4', 'avi', 'mov'])
            player_name = st.text_input("선수 이름", placeholder="예: Stephen Curry")
            shot_result = st.selectbox("슛 결과", ["Make (성공)", "Miss (실패)"])
            
            target_id = None
            video_path = None
            
            if uploaded_file:
                # 임시 파일 저장 (미리보기 및 분석용)
                temp_dir = tempfile.gettempdir()
                # 파일명 충돌 방지를 위해 고유 이름 사용 권장하지만 여기선 간단히 처리
                temp_path = os.path.join(temp_dir, f"temp_pro_{uploaded_file.name}")
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getvalue())
                video_path = temp_path
                
                # --- 사람 선택 로직 ---
                cap = cv2.VideoCapture(video_path)
                ret, first_frame = cap.read()
                cap.release()
                
                if ret:
                    with st.spinner("사람 감지 중..."):
                        temp_pose_analyzer = PoseAnalyzer(model_name=selected_model)
                        detected_people = temp_pose_analyzer.detect_all_poses(first_frame)
                    
                    if len(detected_people) > 0:
                        st.info("영상에서 분석할 선수의 ID를 선택해주세요.")
                        
                        selection_frame = first_frame.copy()
                        options = {}
                        
                        for person in detected_people:
                            pid = person['id']
                            bbox = person['bbox']
                            x1, y1, x2, y2 = map(int, bbox)
                            
                            cv2.rectangle(selection_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            label = f"ID: {pid}"
                            cv2.putText(selection_frame, label, (x1, y1 - 10), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                            options[pid] = f"ID {pid}"
                        
                        st.image(bgr_to_rgb(selection_frame), caption="감지된 선수", use_container_width=True)
                        
                        selected_option = st.selectbox(
                            "분석할 선수의 ID:",
                            options=list(options.keys()),
                            format_func=lambda x: options[x],
                            key="pro_db_target_select"
                        )
                        target_id = selected_option
                    else:
                        st.warning("⚠️ 영상 첫 프레임에서 사람이 감지되지 않았습니다.")

            if uploaded_file and player_name and video_path:
                if st.button("분석 및 DB 저장", type="primary"):
                    with st.spinner("분석 중..."):
                        try:
                            # 분석 수행
                            pose_analyzer = PoseAnalyzer(model_name=selected_model)
                            ball_detector = BallDetector()
                            shot_detector = ShotDetector(pose_analyzer, ball_detector)
                            
                            # 선택된 ID로 분석
                            result = shot_detector.analyze_video(video_path, target_id=target_id)
                            summary = shot_detector.get_shot_summary(result)
                            
                            # DB 저장
                            is_make = "Make" if "Make" in shot_result else "Miss"
                            db.save_shot(player_name, summary, uploaded_file.name, "Free Throw", is_make)
                            
                            st.success(f"✅ {player_name} 선수의 데이터가 저장되었습니다!")
                            
                            # 분석 결과 요약 표시
                            st.json(summary)
                            
                        except Exception as e:
                            st.error(f"오류 발생: {e}")
                        # finally:
                            # if os.path.exists(video_path):
                            #     os.unlink(video_path)
                                
        with col2:
            st.info("""
            **데이터 등록 가이드**
            1. 프로 선수의 자유투 영상을 업로드하세요.
            2. 선수 이름을 정확히 입력하세요.
            3. 분석 버튼을 누르면 자동으로 폼을 분석하여 DB에 저장합니다.
            4. 저장된 데이터는 '내 슛 분석' 시 비교 데이터로 사용됩니다.
            """)

    with tab2:
        st.subheader("등록된 슛 데이터 목록")
        df = db.get_all_shots()
        if not df.empty:
            st.dataframe(df)
            
            # 통계
            st.markdown("### 📊 선수별 평균 통계")
            stats = db.get_player_averages()
            st.dataframe(stats)
            
            st.markdown("---")
            st.subheader("🛠️ 데이터 관리")
            
            col_m1, col_m2 = st.columns(2)
            
            with col_m1:
                with st.expander("🗑️ 개별 데이터 삭제"):
                    # 삭제할 ID 선택
                    shot_ids = df['id'].tolist()
                    # ID와 선수 이름을 같이 보여주기 위한 딕셔너리
                    id_map = {row['id']: f"ID {row['id']} - {row['player_name']} ({row['created_at']})" for _, row in df.iterrows()}
                    
                    selected_id = st.selectbox(
                        "삭제할 데이터 선택", 
                        options=shot_ids,
                        format_func=lambda x: id_map[x]
                    )
                    
                    if st.button("선택한 데이터 삭제", type="secondary"):
                        db.delete_shot(selected_id)
                        st.success("삭제되었습니다.")
                        st.rerun()
            
            with col_m2:
                with st.expander("⚠️ 전체 데이터 초기화"):
                    st.warning("모든 프로 선수 데이터가 영구적으로 삭제됩니다.")
                    if st.button("🔥 모든 데이터 삭제", type="primary"):
                        db.clear_pro_data()
                        st.success("모든 데이터가 초기화되었습니다.")
                        st.rerun()
                        
        else:
            st.info("아직 등록된 데이터가 없습니다.")


def main():
    """메인 애플리케이션"""
    
    # 세션 상태 초기화
    init_session_state()
    
    # 필요한 디렉토리 생성
    Config.create_directories()
    
    # DB 초기화
    db = ShotDatabase()
    
    # 헤더
    st.title(f"{Config.APP_TITLE} {Config.APP_VERSION}")
    
    # 사이드바 설정
    with st.sidebar:
        st.header("메뉴")
        page = st.radio("이동", ["🏀 내 슛 분석", "🏆 프로 선수 DB"])
        
        st.markdown("---")
        st.header("⚙️ 설정")
        
        # 모델 선택
        model_size = st.selectbox(
            "YOLOv8 모델 크기",
            ["nano (빠름)", "small (권장)", "medium (정확함)"],
            index=1
        )
        
        model_map = {
            "nano (빠름)": "yolov8n-pose.pt",
            "small (권장)": "yolov8s-pose.pt",
            "medium (정확함)": "yolov8m-pose.pt"
        }
        selected_model = model_map[model_size]
        
        st.markdown("---")
        st.info("🏀 **Powered by YOLOv8-Pose & Streamlit**")

    # 페이지 라우팅
    if page == "🏀 내 슛 분석":
        render_analysis_page(db, selected_model)
    else:
        render_db_page(db, selected_model)


if __name__ == "__main__":
    main()

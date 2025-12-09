# 🏀 AI 농구 슛폼 교정기 (AI Basketball Shot Analyzer)

**YOLO11-Pose**와 **Streamlit**을 활용한 지능형 농구 자유투 분석 및 코칭 시스템입니다.  
단순한 자세 분석을 넘어, 사용자의 성공 데이터를 기반으로 **개인 맞춤형 슛 폼 점수**를 제공하고 장기적인 성장을 돕습니다.

## 📝 요약 (Summary)
이 프로그램은 농구 자유투 영상을 분석하여 **슛 폼을 교정**하고 **성공률을 높이는** 것을 목표로 합니다.  
사용자의 슛 영상을 AI가 분석하여 **관절 각도, 공의 궤적, 릴리즈 타이밍**을 측정하고, 사용자가 성공시켰던 슛 데이터와 비교하여 **개인 맞춤형 피드백**을 제공합니다.

## 🔄 프로그램 파이프라인 (Pipeline)

1. **Input (영상 입력)**: 사용자 자유투 영상 업로드 (MP4, AVI 등)
2. **Detection (감지)**: 
   - **Pose**: YOLO11 모델이 신체 관절(어깨, 팔꿈치, 손목, 무릎 등) 좌표 추출
   - **Ball**: HSV 색상 필터링으로 농구공 위치 및 크기 추적
3. **Recognition (인식)**: 슛의 진행 단계(Setup → Release → Follow-through) 자동 인식
4. **Analysis (분석)**: 
   - **Kinematics**: 팔꿈치/무릎 각도, 신체 균형 분석
   - **Physics**: 공의 발사 속도, 각도, 예상 궤적 계산
5. **Feedback (피드백)**: 
   - 성공한 슛 데이터(My DB)와 비교하여 점수 산정
   - 부족한 부분에 대한 AI 코칭 메시지 생성
6. **Storage (저장)**: 분석 결과 및 영상을 데이터베이스에 저장하여 장기적 변화 추적

## ✨ 주요 기능 (Key Features)

### 1. 📹 정밀한 슛 폼 분석
- **최신 AI 모델**: YOLO11-Pose (Nano ~ XLarge) 모델을 사용하여 신체 17개 관절을 정밀 추적
- **OpenVINO 가속**: Intel 하드웨어 가속을 지원하여 빠르고 부드러운 분석 제공
- **다양한 환경 지원**:
  - **슈팅 핸드**: 오른손잡이 / 왼손잡이 선택 가능
  - **공 색상**: 기본(주황), 가죽(갈색), 고무(밝은 주황), 흰색, 검정색 공 지원

### 2. 🎯 개인 맞춤형 점수 시스템 (Smart Scoring)
- **나만의 기준**: 교과서적인 폼이 아닌, **내가 성공시킨 슛(Make)**들의 평균 데이터를 기준으로 점수를 산정
- **동적 채점**: 내 성공 슛의 평균 각도 ±5° 범위를 '완벽'으로 간주하고, 벗어날수록 감점
- **성장 추적**: 시간이 지남에 따라 내 폼이 어떻게 안정화되는지 점수와 그래프로 확인

### 3. 💾 데이터베이스 관리 (My DB & Pro DB)
- **내 슛 DB**: 분석한 슛 영상을 저장하고, 날짜별 폼 변화(팔꿈치 각도, 릴리즈 각도 등)를 추적
- **프로 선수 DB**: 프로 선수의 폼을 등록하여 비교 분석 데이터로 활용
- **성공/실패 기록**: 슛의 성공 여부(Make/Miss)를 기록하여 성공률과 폼의 상관관계 분석

### 4. 🔍 상세 분석 리포트
- **단계별 분석**: Setup(준비) → Release(발사) 단계 자동 감지 및 스냅샷 제공
- **물리학 분석**: 공의 발사 속도, 체공 시간, 릴리즈 각도 계산
- **AI 코칭**: 
  - ✅ 잘된 점 (Good Points)
  - 💡 개선점 (Improvements)
  - 🎓 연습 팁 (Training Tips)

---

## 🚀 설치 및 실행 (Installation)

### 1. 필수 요구사항
- Python 3.8 이상
- Windows / macOS / Linux

### 2. 가상환경 생성 및 활성화
```powershell
# Windows
python -m venv venv
.\venv\Scripts\Activate.ps1

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. 패키지 설치
```bash
pip install -r requirements.txt
```

### 4. 앱 실행
```bash
streamlit run app.py
```
브라우저에서 `http://localhost:8501` 접속

---

## 🎮 사용 방법 (User Guide)

### 1️⃣ 내 슛 분석하기
1. **설정 (사이드바)**:
   - **슈팅 핸드**: 주로 쓰는 손(오른손/왼손) 선택
   - **공 색상**: 사용하는 농구공 색상 선택
   - **모델 크기**: PC 사양에 맞춰 선택 (Small 권장, XLarge 최고 성능)
2. **영상 업로드**: '내 슛 분석' 탭에서 자유투 영상 업로드
3. **분석 시작**: 사람 감지 후 분석 대상 선택 및 분석 시작
4. **결과 확인 및 저장**:
   - 분석 결과(각도, 피드백) 확인
   - **"💾 내 DB에 저장하기"**: 사용자 이름과 성공 여부(Make/Miss)를 입력하여 저장

### 2️⃣ 기록 확인 및 성장 추적
1. **"내 슛 DB" 탭** 이동
2. 사용자 이름 입력 후 **"조회하기"** 클릭
3. **대시보드 확인**:
   - **평균 폼 점수**: 내 성공 슛 기반 점수
   - **최고의 슛**: 가장 이상적인 폼을 보여준 날짜와 점수
   - **추세 그래프**: Setup 팔꿈치 각도, Release 각도 변화 추이

### 3️⃣ 프로 선수 비교
1. **"프로 선수 DB" 탭**에서 프로 선수의 영상 등록
2. 내 슛 분석 시 프로 선수 데이터와 비교 차트 제공

---

## 📁 프로젝트 구조

```
shooting_form_aa/
├── app.py                  # Streamlit 메인 애플리케이션 (UI 및 로직)
├── shot_detector.py        # 슛 동작 인식 및 단계별(Setup/Release) 감지
├── pose_analyzer.py        # YOLO11 포즈 추정 및 관절 좌표 추출
├── ball_detector.py        # 농구공 색상 감지 및 추적
├── database.py             # SQLite DB 관리 (User/Pro 데이터)
├── feedback_generator.py   # 분석 데이터 기반 AI 피드백 생성
├── trajectory_analyzer.py  # 공 궤적 및 물리학 분석
├── config.py               # 프로젝트 설정 값
├── utils.py                # 영상 처리 유틸리티
└── shots.db                # 슛 데이터 저장소 (SQLite)
```

## 🛠️ 기술 스택
- **Core**: Python, OpenCV, NumPy, Pandas
- **AI/ML**: Ultralytics YOLO11, OpenVINO
- **Web UI**: Streamlit, Plotly
- **Database**: SQLite3

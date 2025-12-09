import sqlite3
import pandas as pd
import os
from datetime import datetime

class ShotDatabase:
    def __init__(self, db_path="shots.db"):
        self.db_path = db_path
        self.init_db()
        
    def init_db(self):
        """데이터베이스 및 테이블 초기화"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 프로 선수 슛 데이터 테이블
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS pro_shots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            player_name TEXT NOT NULL,
            shot_type TEXT DEFAULT 'Free Throw',
            result TEXT DEFAULT 'Make',
            
            -- Setup Phase
            setup_knee_angle REAL,
            setup_elbow_angle REAL,
            
            -- Release Phase
            release_knee_angle REAL,
            release_elbow_angle REAL,
            release_angle REAL,
            
            -- Physics
            ball_velocity REAL,
            shot_duration REAL,
            
            -- Meta
            video_name TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)

        # 일반 사용자 슛 데이터 테이블
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_shots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,  -- 사용자 ID 또는 이름
            result TEXT DEFAULT 'Make', -- 슛 결과 (Make/Miss)
            
            -- Setup Phase
            setup_knee_angle REAL,
            setup_elbow_angle REAL,
            
            -- Release Phase
            release_knee_angle REAL,
            release_elbow_angle REAL,
            release_angle REAL,
            
            -- Physics
            ball_velocity REAL,
            shot_duration REAL,
            
            -- Meta
            video_name TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)
        
        # 마이그레이션: user_shots 테이블에 result 컬럼이 없으면 추가
        try:
            cursor.execute("SELECT result FROM user_shots LIMIT 1")
        except sqlite3.OperationalError:
            print("Adding 'result' column to user_shots table...")
            cursor.execute("ALTER TABLE user_shots ADD COLUMN result TEXT DEFAULT 'Make'")
        
        conn.commit()
        conn.close()
        
    def save_shot(self, player_name, summary, video_name="", shot_type="Free Throw", result="Make", is_pro=True):
        """슛 분석 결과 저장 (프로/일반 공용)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 데이터 추출 (None 체크)
        setup = summary.get('setup_analysis', {})
        release = summary.get('release_analysis', {})
        
        setup_knee = setup.get('knee_angle')
        setup_elbow = setup.get('elbow_angle')
        
        release_knee = release.get('knee_angle')
        release_elbow = release.get('elbow_angle')
        
        release_angle = summary.get('release_angle')
        ball_velocity = summary.get('ball_velocity')
        shot_duration = summary.get('shot_duration')
        
        if is_pro:
            cursor.execute("""
            INSERT INTO pro_shots (
                player_name, shot_type, result,
                setup_knee_angle, setup_elbow_angle,
                release_knee_angle, release_elbow_angle, release_angle,
                ball_velocity, shot_duration, video_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                player_name, shot_type, result,
                setup_knee, setup_elbow,
                release_knee, release_elbow, release_angle,
                ball_velocity, shot_duration, video_name
            ))
        else:
            # 일반 사용자 저장
            cursor.execute("""
            INSERT INTO user_shots (
                user_id, result,
                setup_knee_angle, setup_elbow_angle,
                release_knee_angle, release_elbow_angle, release_angle,
                ball_velocity, shot_duration, video_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                player_name, # user_id로 사용
                result,      # 결과 (Make/Miss)
                setup_knee, setup_elbow,
                release_knee, release_elbow, release_angle,
                ball_velocity, shot_duration, video_name
            ))
        
        conn.commit()
        conn.close()
        return True

    def get_user_history(self, user_id):
        """특정 사용자의 슛 기록 조회"""
        conn = sqlite3.connect(self.db_path)
        query = "SELECT * FROM user_shots WHERE user_id = ? ORDER BY created_at DESC"
        df = pd.read_sql_query(query, conn, params=(user_id,))
        conn.close()
        return df

    def get_all_shots(self):
        """모든 슛 데이터 조회"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM pro_shots ORDER BY created_at DESC", conn)
        conn.close()
        return df
    
    def get_player_averages(self):
        """선수별 평균 데이터 조회"""
        conn = sqlite3.connect(self.db_path)
        query = """
        SELECT 
            player_name,
            COUNT(*) as shot_count,
            AVG(setup_knee_angle) as avg_setup_knee,
            AVG(setup_elbow_angle) as avg_setup_elbow,
            AVG(release_angle) as avg_release_angle,
            AVG(ball_velocity) as avg_velocity,
            AVG(shot_duration) as avg_duration
        FROM pro_shots
        GROUP BY player_name
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df

    def delete_shot(self, shot_id):
        """슛 데이터 삭제"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM pro_shots WHERE id = ?", (shot_id,))
        conn.commit()
        conn.close()

    def clear_pro_data(self):
        """프로 선수 데이터 전체 삭제"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM pro_shots")
        # ID 카운터 초기화 (선택사항)
        cursor.execute("DELETE FROM sqlite_sequence WHERE name='pro_shots'")
        conn.commit()
        conn.close()

    def clear_user_data(self, user_id=None):
        """사용자 데이터 삭제 (user_id 지정 시 해당 사용자만, 아니면 전체)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        if user_id:
            cursor.execute("DELETE FROM user_shots WHERE user_id = ?", (user_id,))
        else:
            cursor.execute("DELETE FROM user_shots")
            cursor.execute("DELETE FROM sqlite_sequence WHERE name='user_shots'")
        conn.commit()
        conn.close()

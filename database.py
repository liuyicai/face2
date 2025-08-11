import sqlite3
import os
import config
import pandas as pd
import numpy as np
import logging
from datetime import datetime
from tqdm import tqdm



class FaceRecognitionDB:
    def __init__(self, db_path=config.DB_PATH):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path,check_same_thread=False)
        self.create_tables()
        logging.info(f"数据库连接已建立: {db_path}")
    
    def create_tables(self):
        cursor = self.conn.cursor()
        
        # 1. 学生数据表
        cursor.execute('''CREATE TABLE IF NOT EXISTS students (
                          student_id TEXT PRIMARY KEY,  -- 考生号
                          serial_number INTEGER,       -- 序号
                          name TEXT NOT NULL,
                          gender TEXT,
                          ethnic_group TEXT,            -- 民族
                          political_status TEXT,        -- 政治面貌
                          id_card TEXT UNIQUE NOT NULL, -- 身份证号
                          department TEXT,              -- 系别
                          major TEXT,                   -- 专业
                          admission_batch TEXT,         -- 入学批次
                          enrollment_date DATE,         -- 学籍时间
                          status INTEGER DEFAULT 1,     -- 软状态 (1-有效, 0-无效)
                          notes TEXT
                        )''')
        
        # 2. 班级花名册
        cursor.execute('''CREATE TABLE IF NOT EXISTS class_rosters (
                          roster_id INTEGER PRIMARY KEY AUTOINCREMENT,
                          department TEXT NOT NULL,
                          major TEXT NOT NULL,
                          class_id TEXT NOT NULL,        -- 班级ID
                          class_name TEXT NOT NULL,      -- 班级名称
                          student_id TEXT NOT NULL,      -- 考生号
                          name TEXT NOT NULL,
                          gender TEXT,
                          ethnic_group TEXT,
                          political_status TEXT,
                          id_card TEXT NOT NULL,
                          phone TEXT,                   -- 手机号
                          status INTEGER DEFAULT 1,      -- 软状态
                          notes TEXT,
                          FOREIGN KEY (student_id) REFERENCES students(student_id)
                        )''')
        
        # 3. 学院辅导员花名册
        cursor.execute('''CREATE TABLE IF NOT EXISTS counselors (
                          counselor_id INTEGER PRIMARY KEY AUTOINCREMENT,
                          department TEXT NOT NULL,
                          major TEXT NOT NULL,
                          class_id TEXT NOT NULL,
                          class_name TEXT NOT NULL,
                          staff_id TEXT NOT NULL,        -- 辅导员-教职工id
                          name TEXT NOT NULL,            -- 辅导员-姓名
                          phone TEXT NOT NULL,           -- 辅导员-联系手机号
                          notes TEXT,
                          status INTEGER DEFAULT 1       -- 软状态
                        )''')
        
        # 4. 模型训练记录
        cursor.execute('''CREATE TABLE IF NOT EXISTS training_records (
                          training_id INTEGER PRIMARY KEY AUTOINCREMENT,
                          version INTEGER NOT NULL,      -- 版本序号
                          start_time DATETIME NOT NULL,
                          end_time DATETIME,
                          student_ids TEXT,              -- 考生号列表 (逗号分隔)
                          data_files TEXT,               -- 训练数据文件名列表
                          vector_file TEXT,              -- 向量库文件路径
                          faiss_file TEXT,               -- FAISS索引文件路径
                          status TEXT DEFAULT 'pending'  -- pending/running/completed/failed
                        )''')
        
        # 5. 识别记录
        cursor.execute('''CREATE TABLE IF NOT EXISTS recognition_records (
                          record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                          recognition_time DATETIME NOT NULL,
                          training_id INTEGER NOT NULL,
                          image_file TEXT NOT NULL,
                          student1_id TEXT,              -- 考生号
                          student1_name TEXT,
                          student1_id_card TEXT,
                          student1_similarity REAL,
                          student2_id TEXT,
                          student2_name TEXT,
                          student2_id_card TEXT,
                          student2_similarity REAL,
                          student3_id TEXT,
                          student3_name TEXT,
                          student3_id_card TEXT,
                          student3_similarity REAL,
                          FOREIGN KEY (training_id) REFERENCES training_records(training_id)
                        )''')
        
        # 6. 人脸特征向量
        cursor.execute('''CREATE TABLE IF NOT EXISTS face_features (
                          feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
                          training_id INTEGER NOT NULL,
                          student_id TEXT NOT NULL,      -- 考生号
                          embedding BLOB NOT NULL,       -- 特征向量
                          image_path TEXT,               -- 原始图片路径
                          FOREIGN KEY (training_id) REFERENCES training_records(training_id),
                          FOREIGN KEY (student_id) REFERENCES students(student_id)
                        )''')
        
        self.conn.commit()
        logging.info("数据库表已创建/验证")
    
    # 以下实现CRUD操作、批量导入导出等功能
    # 由于篇幅限制，这里只展示关键方法签名
    def import_students_from_excel(self, excel_path):
        """从Excel导入学生数据（增量导入，跳过重复项）"""
        try:
            # 读取Excel文件
            df = pd.read_excel(excel_path, dtype={"考生号": str})

            # 重命名列以匹配数据库字段
            df = df.rename(columns=config.STUDENT_COLUMN_MAPPING)
            
            # 只保留需要的列
            required_columns = ['serial_number','student_id', 'name', 'gender', 'political_status','ethnic_group', 
            'id_card', 'major', 'department','admission_batch', 'notes']
            df = df[required_columns]
            logging.error(f"导入信息: =========================");
            
            # 验证考生号格式
            invalid_ids = df[~df['student_id'].str.match(r'^\d{14}$')]
            if not invalid_ids.empty:
                logging.warning(f"发现 {len(invalid_ids)} 个无效考生号")
                df = df[df['student_id'].str.match(r'^\d{14}$')]

            # 增量导入（跳过重复考生号）
            cursor = self.conn.cursor()
            inserted_count = 0
            skipped_count = 0

            for _, row in tqdm(df.iterrows(), total=len(df), desc="导入用户数据"):
                try:
                    cursor.execute('''INSERT OR IGNORE INTO students 
                                    (serial_number,student_id, name, gender, political_status, ethnic_group, 
                                     id_card, major, department, admission_batch, notes)
                                    VALUES (?,?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                                   tuple(row))
                    if cursor.rowcount > 0:
                        inserted_count += 1
                    else:
                        skipped_count += 1
                except sqlite3.IntegrityError as e:
                    if "UNIQUE constraint failed: users.id_card" in str(e):
                        logging.warning(f"跳过重复身份证: {row['id_card']}")
                    skipped_count += 1

            self.conn.commit()
            logging.info(f"导入完成: 新增 {inserted_count} 条, 跳过 {skipped_count} 条重复数据")
            return inserted_count
        except Exception as e:
            logging.error(f"导入失败: {str(e)}")
            return 0
    
    def get_all_students(self):
        """获取所有用户"""
        """
                          student_id TEXT PRIMARY KEY,  -- 考生号
                          serial_number INTEGER,        -- 序号
                          name TEXT NOT NULL,
                          gender TEXT,
                          ethnic_group TEXT,            -- 民族
                          political_status TEXT,        -- 政治面貌
                          id_card TEXT UNIQUE NOT NULL, -- 身份证号
        """
        cursor = self.conn.cursor()
        cursor.execute("SELECT serial_number,student_id,name,id_card FROM students")
        return cursor.fetchall()

    def user_exists(self, student_id):
        """检查用户是否存在"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT 1 FROM students WHERE student_id = ?", (student_id,))
        return cursor.fetchone() is not None

    def get_user(self, exam_id):
        """获取用户信息"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM students WHERE student_id = ?", (student_id,))
        return cursor.fetchone()
        
    def import_class_rosters_from_excel(self, excel_path):
        """从Excel导入班级花名册"""
        pass
    
    def import_counselors_from_excel(self, excel_path):
        """从Excel导入辅导员花名册"""
        pass
    
    def export_table_to_excel(self, table_name, excel_path):
        """导出表数据到Excel"""
        pass
    
    def add_training_record(self, version, student_ids, data_files):
        """添加训练记录"""
        """
        training_records (
                          training_id INTEGER PRIMARY KEY AUTOINCREMENT,
                          version INTEGER NOT NULL,      -- 版本序号
                          start_time DATETIME NOT NULL,
                          end_time DATETIME,
                          student_ids TEXT,              -- 考生号列表 (逗号分隔)
                          data_files TEXT,               -- 训练数据文件名列表
                          vector_file TEXT,              -- 向量库文件路径
                          faiss_file TEXT,               -- FAISS索引文件路径
                          status TEXT DEFAULT 'pending'  -- pending/running/completed/failed
                        )''')
        """
        cursor = self.conn.cursor()
        current_time = datetime.now()
        try:
            # 将numpy数组转换为二进制格式存储
            cursor.execute("INSERT INTO training_records (version,start_time, status) VALUES (?,?,?)",
                           (version,current_time,"running"))
            self.conn.commit()
            cursor.execute("SELECT training_id FROM training_records WHERE version=? ",(version,))                         
            result =cursor.fetchone();

            return result[0];
            
        except Exception as e:
            logging.error(f"add_training_record 失败: {str(e)}")
            return False

    def update_training_record(self, training_id, end_time, status, vector_file=None, faiss_file=None):
        """更新训练记录"""
        """
          self.db.update_training_record(
                    training_id=training_id,
                    end_time=datetime.now(),
                    status="completed",
                    vector_file=vector_file,
                    faiss_file=ids_file
                )
        """
        cursor = self.conn.cursor()
        current_time = datetime.now()
        try:                
            update_query = "UPDATE training_records SET end_time = ? ,status=? WHERE training_id = ?"
            cursor.execute(update_query, (current_time, "completed",training_id));
            self.conn.commit() 
            return True;
            
        except Exception as e:
            logging.error(f"update_training_record 失败: {str(e)}")
            return False
          
    def get_latest_training_version(self):
        """获取最新训练版本号"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT max(version) FROM training_records WHERE 1=1");
        result = cursor.fetchone()  # 返回包含一个元素的元组，例如 (5,)
        max_version = result[0] if result[0] is not None else 0  # 处理可能的 NULL 值
        return max_version
        
    def get_training_records(self,status=None):
        """获取训练记录"""
        cursor = self.conn.cursor()
        if status is None:
           sqlstr = "SELECT training_id,version,start_time,status FROM training_records WHERE 1=1 ORDER BY start_time DESC LIMIT 10";
           cursor.execute("SELECT training_id,version,start_time,status FROM training_records WHERE 1=1 ORDER BY start_time DESC LIMIT 10");
        else:
            cursor.execute("SELECT training_id,version,start_time,status FROM training_records WHERE 1=1 and status=? ORDER BY start_time DESC LIMIT 10",(status,));
        records = cursor.fetchall()  # 返回包含一个元素的元组，例如 (5,)
        return records
    
    def get_recognition_records(self):
        """
        """
        """        
        recognition_records (
                          record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                          recognition_time DATETIME NOT NULL,
                          training_id INTEGER NOT NULL,
                          image_file TEXT NOT NULL,
                          student1_id TEXT,              -- 考生号
                          student1_name TEXT,
                          student1_id_card TEXT,
                          student1_similarity REAL,
                          student2_id TEXT,
                          student2_name TEXT,
                          student2_id_card TEXT,
                          student2_similarity REAL,
                          
        """
        cursor = self.conn.cursor()
        cursor.execute("SELECT record_id,recognition_time,training_id,image_file,student1_id,student1_name,student1_id_card FROM recognition_records")
        return cursor.fetchall()
        
  
    def add_recognition_record(self, training_id, image_file, top_students):
        """添加识别记录"""
        pass
    
    def get_student_info(self, student_id):
        """获取学生详细信息"""
        """
                          student_id TEXT PRIMARY KEY,  -- 考生号
                          serial_number INTEGER,        -- 序号
                          name TEXT NOT NULL,
                          gender TEXT,
                          ethnic_group TEXT,            -- 民族
                          political_status TEXT,        -- 政治面貌
                          id_card TEXT UNIQUE NOT NULL, -- 身份证号
        """
        cursor = self.conn.cursor()
        cursor.execute("SELECT student_id,name,id_card FROM students WHERE student_id = ?", (student_id,))
        return cursor.fetchall() 
      
        
    def add_face_feature(self,training_id, student_id, embedding, img_path):
        """添加人脸特征向量"""
        if not self.user_exists(student_id):
            logging.warning(f"用户 {student_id} 不存在，跳过特征添加")
            return False

        cursor = self.conn.cursor()
        current_time = datetime.now()
        try:
            # 将numpy数组转换为二进制格式存储
            embedding_blob = embedding.tobytes()
            """
                          feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
                          training_id INTEGER NOT NULL,
                          student_id TEXT NOT NULL,      -- 考生号
                          embedding BLOB NOT NULL,       -- 特征向量
                          image_path TEXT,               -- 原始图片路径
            """
            cursor.execute("INSERT INTO face_features (training_id,student_id, embedding, image_path) VALUES (?,?, ?, ?)",
                           (training_id,student_id, embedding_blob, img_path))
            self.conn.commit()
            logging.debug(f"为考生 {student_id} 添加人脸特征")
            return True
        except Exception as e:
            logging.error(f"添加人脸特征失败: {str(e)}")
            return False
            
    # 其他CRUD方法...
    
    def close(self):
        self.conn.close()
        logging.info("数据库连接已关闭")
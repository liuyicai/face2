import sys
import os
from datetime import datetime
import logging
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QTabWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QFileDialog, QMessageBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QGroupBox, QFormLayout, QComboBox, QProgressBar,
    QStackedWidget, QTextEdit
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QIcon
from database import FaceRecognitionDB
import config
from face_utils import FaceProcessor

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from PIL import Image

## from train_utils import TrainingThread

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("face_recognition.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("FaceRecognitionApp")

class TrainingThread(QThread):
    progress_updated = pyqtSignal(int, str)
    training_completed = pyqtSignal(dict)
    training_failed = pyqtSignal(str)
    
    def __init__(self, db, dataset_path, model_path, student_ids):
        super().__init__()
        
        self.db = FaceRecognitionDB()
        self.dataset_path = dataset_path
        self.model_path = model_path
        self.student_ids = student_ids
        self.processor = FaceProcessor()
        self.abort_flag = False
    
    def run(self):
        try:
            # 创建训练记录
            training_id = self.db.add_training_record(
                version=self.db.get_latest_training_version() + 1,
                student_ids=",".join(self.student_ids),
                data_files=self.dataset_path
            )
            print(f"training_id:{training_id}")
            
            # 收集所有特征向量
            all_embeddings = []
            all_student_ids = []
            processed_count = 0
            
            # 遍历学生目录
            for student_id in self.student_ids:
                if self.abort_flag:
                    self.progress_updated.emit(0, "训练已中止")
                    return
                
                student_dir = os.path.join(self.dataset_path, student_id)
                if not os.path.exists(student_dir):
                    self.progress_updated.emit(0, f"跳过: 学生 {student_id} 目录不存在")
                    continue
                
                image_files = [f for f in os.listdir(student_dir) 
                              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                for img_file in image_files:
                    if self.abort_flag:
                        self.progress_updated.emit(0, "训练已中止")
                        return
                    
                    img_path = os.path.join(student_dir, img_file)
                    try:
                        img = Image.open(img_path).convert('RGB')
                        
                        # 检测人脸
                        boxes, probs, landmarks = self.processor.detect_faces(img)
                        
                        if boxes is None or len(boxes) == 0:
                            self.progress_updated.emit(0, f"跳过: {img_path} 未检测到人脸")
                            continue
                        
                        # 选择最大的人脸
                        main_box_idx = np.argmax([(box[2]-box[0])*(box[3]-box[1]) for box in boxes])
                        main_box = boxes[main_box_idx]
                        
                        # 提取特征向量
                        embeddings = self.processor.extract_embeddings(img, [main_box])
                        
                        if embeddings is not None and len(embeddings) > 0:
                            embedding = embeddings[0]
                            
                            # 归一化特征向量
                            norm = np.linalg.norm(embedding)
                            if norm > 0:
                                embedding = embedding / norm
                            
                            # 保存到数据库
                            self.db.add_face_feature(training_id, student_id, embedding, img_path)
                            all_embeddings.append(embedding)
                            all_student_ids.append(student_id)
                    
                    except Exception as e:
                        logger.error(f"处理 {img_path} 时出错: {str(e)}")
                
                processed_count += 1
                progress = int(processed_count / len(self.student_ids) * 100)
                self.progress_updated.emit(progress, f"处理学生: {student_id}")
            
            # 保存特征向量索引文件
            if all_embeddings:
                all_embeddings = np.array(all_embeddings, dtype=np.float32)
                all_student_ids = np.array(all_student_ids)
                
                # 保存为NumPy文件
                vector_file = os.path.join(self.model_path, f"vectors_{training_id}.npy")
                ids_file = os.path.join(self.model_path, f"student_ids_{training_id}.npy")
                
                np.save(vector_file, all_embeddings)
                np.save(ids_file, all_student_ids)
                
                # 保存模型
                model_file = os.path.join(self.model_path, f"facenet_{training_id}.pth")
                torch.save(self.processor.resnet.state_dict(), model_file)
                
                # 更新训练记录
                self.db.update_training_record(
                    training_id=training_id,
                    end_time=datetime.now(),
                    status="completed",
                    vector_file=vector_file,
                    faiss_file=ids_file
                )
                
                result = {
                    "training_id": training_id,
                    "vector_file": vector_file,
                    "ids_file": ids_file,
                    "model_file": model_file,
                    "student_count": len(self.student_ids),
                    "feature_count": len(all_embeddings)
                }
                self.training_completed.emit(result)
            else:
                self.training_failed.emit("未找到有效的人脸特征数据")
        
        except Exception as e:
            logger.error(f"训练失败: {str(e)}")
            self.training_failed.emit(str(e))
    
    def abort(self):
        self.abort_flag = True

class FaceRecognitionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("人脸识别管理系统")
        self.setGeometry(100, 100, 1200, 800)
        
        # 初始化数据库
        self.db = FaceRecognitionDB()
        
        # 初始化人脸处理器
        self.face_processor = FaceProcessor()
        self.current_training_id = None
        self.training_thread = None
        
        # 创建UI
        self.init_ui()
        
        # 加载最新训练版本
        self.load_training_versions()
        
        logger.info("应用初始化完成")
    
    def init_ui(self):
        # 主标签页
        self.tab_widget = QTabWidget()
        
        # 1. 基础数据配置
        self.data_config_tab = self.create_data_config_tab()
        self.tab_widget.addTab(self.data_config_tab, "基础数据配置")
        
        # 2. 训练配置
        self.training_tab = self.create_training_tab()
        self.tab_widget.addTab(self.training_tab, "模型训练")
        
        # 3. 人脸识别
        self.recognition_tab = self.create_recognition_tab()
        self.tab_widget.addTab(self.recognition_tab, "人脸识别")
        
        # 设置主窗口
        self.setCentralWidget(self.tab_widget)
        
        # 状态栏
        self.statusBar().showMessage("就绪")
    
    def create_data_config_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()
        
        # 创建子标签页
        sub_tabs = QTabWidget()
        
        # 1.1 学生数据
        students_tab = self.create_students_tab()
        sub_tabs.addTab(students_tab, "学生数据")
        
        # 1.2 班级花名册
        class_roster_tab = self.create_class_roster_tab()
        sub_tabs.addTab(class_roster_tab, "班级花名册")
        
        # 1.3 辅导员花名册
        counselor_tab = self.create_counselor_tab()
        sub_tabs.addTab(counselor_tab, "辅导员花名册")
        
        # 1.4 训练记录
        training_records_tab = self.create_training_records_tab()
        sub_tabs.addTab(training_records_tab, "训练记录")
        
        # 1.5 识别记录
        recognition_records_tab = self.create_recognition_records_tab()
        sub_tabs.addTab(recognition_records_tab, "识别记录")
        
        layout.addWidget(sub_tabs)
        tab.setLayout(layout)
        return tab
    
    def create_students_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()
        
        # 操作按钮
        btn_layout = QHBoxLayout()
        self.import_students_btn = QPushButton("导入Excel")
        self.import_students_btn.clicked.connect(self.import_students)
        self.export_students_btn = QPushButton("导出Excel")
        self.export_students_btn.clicked.connect(self.export_students)
        self.refresh_students_btn = QPushButton("刷新")
        self.refresh_students_btn.clicked.connect(self.load_students)
        
        btn_layout.addWidget(self.import_students_btn)
        btn_layout.addWidget(self.export_students_btn)
        btn_layout.addWidget(self.refresh_students_btn)
        
        # 学生数据表格
        self.students_table = QTableWidget()
        self.students_table.setColumnCount(12)
        self.students_table.setHorizontalHeaderLabels([
            "序号", "考生号", "姓名","身份证","性别", "民族", "政治面貌", 
            "系部", "专业", "入学批次", "学籍时间", "状态"
        ])
        self.students_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.students_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.students_table.setEditTriggers(QTableWidget.NoEditTriggers)
        
        layout.addLayout(btn_layout)
        layout.addWidget(self.students_table)
        
        tab.setLayout(layout)
        return tab
    
    def create_class_roster_tab(self):
        # 类似create_students_tab的实现
        pass
    
    def create_counselor_tab(self):
        # 类似create_students_tab的实现
        pass
    
    def create_training_records_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()
        
        # 操作按钮
        btn_layout = QHBoxLayout()
        self.refresh_training_btn = QPushButton("刷新")
        self.refresh_training_btn.clicked.connect(self.load_training_records)
        
        btn_layout.addWidget(self.refresh_training_btn)
        
        # 训练记录表格
        self.training_table = QTableWidget()
        self.training_table.setColumnCount(8)
        self.training_table.setHorizontalHeaderLabels([
            "训练ID", "版本", "开始时间", "结束时间", "学生数量", "特征数量", "状态", "数据文件"
        ])
        self.training_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.training_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.training_table.setEditTriggers(QTableWidget.NoEditTriggers)
        
        layout.addLayout(btn_layout)
        layout.addWidget(self.training_table)
        
        tab.setLayout(layout)
        return tab
    
    def create_recognition_records_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()
        
        # 操作按钮
        btn_layout = QHBoxLayout()
        self.refresh_recognition_btn = QPushButton("刷新")
        self.refresh_recognition_btn.clicked.connect(self.load_recognition_records)
        
        btn_layout.addWidget(self.refresh_recognition_btn)
        
        # 识别记录表格
        self.recognition_table = QTableWidget()
        self.recognition_table.setColumnCount(13)
        self.recognition_table.setHorizontalHeaderLabels([
            "记录ID", "识别时间", "训练ID", "图像文件", 
            "学生1", "身份证1", "相似度1",
            "学生2", "身份证2", "相似度2",
            "学生3", "身份证3", "相似度3"
        ])
        self.recognition_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.recognition_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.recognition_table.setEditTriggers(QTableWidget.NoEditTriggers)
        
        layout.addLayout(btn_layout)
        layout.addWidget(self.recognition_table)
        
        tab.setLayout(layout)
        return tab
    
    def create_training_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()
        
        # 训练配置
        config_group = QGroupBox("训练配置")
        config_layout = QFormLayout()
        
        self.dataset_path_edit = QLineEdit()
        self.dataset_path_edit.setReadOnly(True)
        self.browse_dataset_btn = QPushButton("浏览...")
        self.browse_dataset_btn.clicked.connect(self.browse_dataset_path)
        
        path_layout = QHBoxLayout()
        path_layout.addWidget(self.dataset_path_edit)
        path_layout.addWidget(self.browse_dataset_btn)
        
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setReadOnly(True)
        self.browse_model_btn = QPushButton("浏览...")
        self.browse_model_btn.clicked.connect(self.browse_model_path)
        
        model_path_layout = QHBoxLayout()
        model_path_layout.addWidget(self.model_path_edit)
        model_path_layout.addWidget(self.browse_model_btn)
        
        config_layout.addRow("数据集路径:", path_layout)
        config_layout.addRow("模型存储路径:", model_path_layout)
        
        config_group.setLayout(config_layout)
        
        # 训练控制
        control_group = QGroupBox("训练控制")
        control_layout = QVBoxLayout()
        
        self.start_training_btn = QPushButton("开始训练")
        self.start_training_btn.clicked.connect(self.start_training)
        self.stop_training_btn = QPushButton("停止训练")
        self.stop_training_btn.clicked.connect(self.stop_training)
        self.stop_training_btn.setEnabled(False)
        
        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.start_training_btn)
        btn_layout.addWidget(self.stop_training_btn)
        
        # 训练进度
        self.training_progress = QProgressBar()
        self.training_progress.setRange(0, 100)
        self.training_status = QLabel("准备开始训练")
        
        control_layout.addLayout(btn_layout)
        control_layout.addWidget(self.training_progress)
        control_layout.addWidget(self.training_status)
        control_group.setLayout(control_layout)
        
        # 训练结果
        result_group = QGroupBox("训练结果")
        result_layout = QVBoxLayout()
        self.training_result_text = QTextEdit()
        self.training_result_text.setReadOnly(True)
        result_layout.addWidget(self.training_result_text)
        result_group.setLayout(result_layout)
        
        layout.addWidget(config_group)
        layout.addWidget(control_group)
        layout.addWidget(result_group)
        
        tab.setLayout(layout)
        return tab
    
    def create_recognition_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()
        
        # 模型选择
        model_group = QGroupBox("模型选择")
        model_layout = QFormLayout()
        
        self.training_version_combo = QComboBox()
        self.load_model_btn = QPushButton("加载模型")
        self.load_model_btn.clicked.connect(self.load_selected_model)
        
        model_layout.addRow("训练版本:", self.training_version_combo)
        model_layout.addRow(self.load_model_btn)
        model_group.setLayout(model_layout)
        
        # 图像选择
        image_group = QGroupBox("图像识别")
        image_layout = QVBoxLayout()
        
        self.image_path_edit = QLineEdit()
        self.image_path_edit.setReadOnly(True)
        self.browse_image_btn = QPushButton("选择图像")
        self.browse_image_btn.clicked.connect(self.browse_image)
        
        path_layout = QHBoxLayout()
        path_layout.addWidget(self.image_path_edit)
        path_layout.addWidget(self.browse_image_btn)
        
        self.recognize_btn = QPushButton("识别人脸")
        self.recognize_btn.clicked.connect(self.recognize_face)
        self.recognize_btn.setEnabled(False)
        
        # 结果显示
        self.result_stack = QStackedWidget()
        
        # 无结果面板
        no_result_widget = QWidget()
        no_result_layout = QVBoxLayout()
        no_result_layout.addWidget(QLabel("未识别到人脸或未加载模型"))
        no_result_widget.setLayout(no_result_layout)
        self.result_stack.addWidget(no_result_widget)
        
        # 识别结果面板
        result_widget = QWidget()
        result_layout = QFormLayout()
        
        self.student1_info = QLabel()
        self.student1_similarity = QLabel()
        self.student2_info = QLabel()
        self.student2_similarity = QLabel()
        self.student3_info = QLabel()
        self.student3_similarity = QLabel()
        
        result_layout.addRow("匹配度最高的学生:", self.student1_info)
        result_layout.addRow("相似度:", self.student1_similarity)
        result_layout.addRow("第二匹配的学生:", self.student2_info)
        result_layout.addRow("相似度:", self.student2_similarity)
        result_layout.addRow("第三匹配的学生:", self.student3_info)
        result_layout.addRow("相似度:", self.student3_similarity)
        
        result_widget.setLayout(result_layout)
        self.result_stack.addWidget(result_widget)
        self.result_stack.setCurrentIndex(0)
        
        image_layout.addLayout(path_layout)
        image_layout.addWidget(self.recognize_btn)
        image_layout.addWidget(self.result_stack)
        image_group.setLayout(image_layout)
        
        layout.addWidget(model_group)
        layout.addWidget(image_group)
        
        tab.setLayout(layout)
        return tab
    
    # 以下实现各种功能方法
    def load_students(self):
        """加载学生数据到表格"""
        students = self.db.get_all_students()
        self.students_table.setRowCount(len(students))
        logger.info(f" 加载学生数:{str(len(students))}")
        #print(students);
        
        for row, student in enumerate(students):
            print(f"student:{student}");
            self.students_table.setItem(row, 0, QTableWidgetItem(str(student[0])))
            self.students_table.setItem(row, 1, QTableWidgetItem(student[1]))
            self.students_table.setItem(row, 2, QTableWidgetItem(student[2]))
            self.students_table.setItem(row, 3, QTableWidgetItem(student[3]))                               
            # ... 填充其他字段
    
    def load_training_records(self):
        """加载训练记录到表格"""
        records = self.db.get_training_records()
        self.training_table.setRowCount(len(records))
        
        for row, record in enumerate(records):
            self.training_table.setItem(row, 0, QTableWidgetItem(str(record[0])))
            self.training_table.setItem(row, 1, QTableWidgetItem(str(record[1])))
            # ... 填充其他字段
    
    def load_recognition_records(self):
        """加载识别记录到表格"""
        records = self.db.get_recognition_records()
        self.recognition_table.setRowCount(len(records))
        
        for row, record in enumerate(records):
            self.recognition_table.setItem(row, 0, QTableWidgetItem(str(record.record_id)))
            self.recognition_table.setItem(row, 1, QTableWidgetItem(record.recognition_time.strftime("%Y-%m-%d %H:%M:%S")))
            # ... 填充其他字段
    
    def load_training_versions(self):
        """加载训练版本到下拉框"""
        """training_id,version,start_time,status"""
        self.training_version_combo.clear()
        records = self.db.get_training_records(status="completed")
        for record in records:
            self.training_version_combo.addItem(f"版本 {record[1]} (ID: {record[0]})", record[0])
    
    def import_students(self):
        """导入学生数据"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择Excel文件", "", "Excel文件 (*.xlsx *.xls)"
        )
        if file_path:
            try:
                count = self.db.import_students_from_excel(file_path)
                QMessageBox.information(self, "导入成功", f"成功导入 {count} 条学生记录")
                self.load_students()
            except Exception as e:
                QMessageBox.critical(self, "导入失败", f"导入过程中出错: {str(e)}")
    
    def export_students(self):
        """导出学生数据"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存Excel文件", "", "Excel文件 (*.xlsx)"
        )
        if file_path:
            try:
                self.db.export_table_to_excel("students", file_path)
                QMessageBox.information(self, "导出成功", "学生数据已成功导出")
            except Exception as e:
                QMessageBox.critical(self, "导出失败", f"导出过程中出错: {str(e)}")
    
    def browse_dataset_path(self):
        """选择数据集路径"""
        path = QFileDialog.getExistingDirectory(self, "选择数据集目录")
        if path:
            self.dataset_path_edit.setText(path)
    
    def browse_model_path(self):
        """选择模型存储路径"""
        path = QFileDialog.getExistingDirectory(self, "选择模型存储目录")
        if path:
            self.model_path_edit.setText(path)
    
    def start_training(self):
        """开始训练"""
        dataset_path = self.dataset_path_edit.text()
        model_path = self.model_path_edit.text()
        
        if not dataset_path or not os.path.exists(dataset_path):
            logger.info(f"Error dataset path:{dataset_path}")
            QMessageBox.warning(self, "路径错误", "请选择有效的数据集路径")
            return
        
        if not model_path or not os.path.exists(model_path):
            logger.info(f"Error model_path :{model_path}")
            QMessageBox.warning(self, "路径错误", "请选择有效的模型存储路径")
            return
        
        # 获取所有学生ID (假设每个学生一个目录)
        student_ids = [d for d in os.listdir(dataset_path) 
                      if os.path.isdir(os.path.join(dataset_path, d)) and len(d) == 14]
        
        if not student_ids:
            QMessageBox.warning(self, "数据错误", "数据集目录中未找到有效的学生目录")
            return
        
        # 初始化训练线程
        self.training_thread = TrainingThread(
            db=self.db,
            dataset_path=dataset_path,
            model_path=model_path,
            student_ids=student_ids
        )
        
        # 连接信号
        self.training_thread.progress_updated.connect(self.update_training_progress)
        self.training_thread.training_completed.connect(self.training_completed)
        self.training_thread.training_failed.connect(self.training_failed)
        
        # 更新UI状态
        self.start_training_btn.setEnabled(False)
        self.stop_training_btn.setEnabled(True)
        self.training_progress.setValue(0)
        self.training_status.setText("训练启动中...")
        self.training_result_text.clear()
        
        # 开始训练
        self.training_thread.start()
    
    def stop_training(self):
        """停止训练"""
        if self.training_thread and self.training_thread.isRunning():
            self.training_thread.abort()
            self.training_status.setText("正在停止训练...")
    
    def update_training_progress(self, progress, message):
        """更新训练进度"""
        self.training_progress.setValue(progress)
        self.training_status.setText(message)
    
    def training_completed(self, result):
        """训练完成处理"""
        self.start_training_btn.setEnabled(True)
        self.stop_training_btn.setEnabled(False)
        self.training_status.setText("训练完成")
        
        # 显示训练结果
        result_text = f"训练ID: {result['training_id']}\n"
        result_text += f"学生数量: {result['student_count']}\n"
        result_text += f"特征向量数量: {result['feature_count']}\n"
        result_text += f"模型文件: {result['model_file']}\n"
        result_text += f"向量文件: {result['vector_file']}\n"
        result_text += f"ID文件: {result['ids_file']}"
        
        self.training_result_text.setText(result_text)
        
        # 刷新训练记录
        self.load_training_records()
        self.load_training_versions()
        
        QMessageBox.information(self, "训练完成", "人脸识别模型训练成功完成")
    
    def training_failed(self, error):
        """训练失败处理"""
        self.start_training_btn.setEnabled(True)
        self.stop_training_btn.setEnabled(False)
        self.training_status.setText(f"训练失败: {error}")
        QMessageBox.critical(self, "训练失败", f"训练过程中出错: {error}")
    
    def browse_image(self):
        """选择识别图像"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图像文件", "", "图像文件 (*.jpg *.jpeg *.png)"
        )
        if file_path:
            self.image_path_edit.setText(file_path)
            self.recognize_btn.setEnabled(True)
    
    def load_selected_model(self):
        """加载选中的模型"""
        training_id = self.training_version_combo.currentData()
        if not training_id:
            QMessageBox.warning(self, "选择错误", "请先选择一个训练版本")
            return
        
        try:
            # 加载向量和ID
            vector_file = os.path.join(config.MODEL_DIR, f"vectors_{training_id}.npy")
            ids_file = os.path.join(config.MODEL_DIR, f"student_ids_{training_id}.npy")
            
            self.embeddings = np.load(vector_file)
            self.student_ids = np.load(ids_file)
            
            # 归一化特征向量 (用于余弦相似度)
            norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1e-10
            self.embeddings = self.embeddings / norms
            
            self.current_training_id = training_id
            QMessageBox.information(self, "加载成功", f"已加载训练版本 {training_id}")
            
        except Exception as e:
            QMessageBox.critical(self, "加载失败", f"加载模型时出错: {str(e)}")
    
    def recognize_face(self):
        """识别人脸"""
        if not hasattr(self, 'embeddings') or self.embeddings is None:
            QMessageBox.warning(self, "未加载模型", "请先加载一个人脸识别模型")
            return
        
        image_path = self.image_path_edit.text()
        if not image_path or not os.path.exists(image_path):
            QMessageBox.warning(self, "路径错误", "请选择有效的图像文件")
            return
        
        try:
            img = Image.open(image_path).convert('RGB')
            
            # 检测人脸
            boxes, probs, landmarks = self.face_processor.detect_faces(img)
            
            logger.info(f"人脸识别，人脸数量：{len(boxes)}");
            if boxes is None or len(boxes) == 0:
                QMessageBox.warning(self, "未检测到人脸", "在图像中未检测到人脸")
                return
            
            # 选择最大的人脸
            main_box_idx = np.argmax([(box[2]-box[0])*(box[3]-box[1]) for box in boxes])
            main_box = boxes[main_box_idx]
            
            # 提取特征向量
            embeddings = self.face_processor.extract_embeddings(img, [main_box])
            
            if embeddings is None or len(embeddings) == 0:
                QMessageBox.warning(self, "特征提取失败", "无法从人脸提取特征")
                return
            
            logger.info(f"人脸识别，人脸特征数量：{len(embeddings)}");
                        
            query_embedding = embeddings[0]
            
            # 归一化查询向量
            query_norm = np.linalg.norm(query_embedding)
            if query_norm == 0:
                QMessageBox.warning(self, "无效特征", "提取的特征向量无效")
                return
            query_embedding_normalized = query_embedding / query_norm
            
            # 计算余弦相似度
            similarities = np.dot(self.embeddings, query_embedding_normalized)
            
            # 获取相似度最高的三个结果
            top_indices = np.argsort(similarities)[::-1][:3]
            top_similarities = similarities[top_indices]
            top_student_ids = self.student_ids[top_indices]
            
            logger.info(f"人脸识别，相似度：{len(top_student_ids)}");          
            
            
            # 获取学生信息
            top_students = []
            for i, student_id in enumerate(top_student_ids):
                logger.info(f"人脸识别，相似度：student_id:{student_id}");    
                student_info = self.db.get_student_info(student_id)
                if student_info:
                    tlist = student_info[0];
                    
                    logger.info(f"student_info:{tlist}")
                    top_students.append({
                        "student_id": student_id,
                        "name": tlist[1],
                        "id_card": tlist[2],
                        "similarity": top_similarities[i]
                    })
            
            # 显示结果
            self.show_recognition_results(top_students)
            
            # 保存识别记录
            self.db.add_recognition_record(
                training_id=self.current_training_id,
                image_file=image_path,
                top_students=top_students
            )            
            # 刷新识别记录
            self.load_recognition_records() 
            
        except Exception as e:
            QMessageBox.critical(self, "识别失败", f"人脸识别过程中出错: {str(e)}")
    
    def show_recognition_results(self, top_students):
        """显示识别结果"""
        if len(top_students) > 0:
            self.student1_info.setText(f"{top_students[0]['name']} ({top_students[0]['student_id']})")
            self.student1_similarity.setText(f"{top_students[0]['similarity']:.4f}")
        else:
            self.student1_info.setText("无")
            self.student1_similarity.setText("")
        
        if len(top_students) > 1:
            self.student2_info.setText(f"{top_students[1]['name']} ({top_students[1]['student_id']})")
            self.student2_similarity.setText(f"{top_students[1]['similarity']:.4f}")
        else:
            self.student2_info.setText("无")
            self.student2_similarity.setText("")
        
        if len(top_students) > 2:
            self.student3_info.setText(f"{top_students[2]['name']} ({top_students[2]['student_id']})")
            self.student3_similarity.setText(f"{top_students[2]['similarity']:.4f}")
        else:
            self.student3_info.setText("无")
            self.student3_similarity.setText("")
        
        self.result_stack.setCurrentIndex(1)
    
    def closeEvent(self, event):
        """关闭应用时清理资源"""
        if self.training_thread and self.training_thread.isRunning():
            self.training_thread.abort()
            self.training_thread.wait()
        
        self.db.close()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FaceRecognitionApp()
    window.show()
    sys.exit(app.exec_())
import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image, ImageDraw, ImageFont
import json
import config

class FaceProcessor:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        logger = self.get_logger()
        
        # 人脸检测器
        self.mtcnn = MTCNN(
            keep_all=True,
            min_face_size=40,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            device=device
        )
        logger.info(f"人脸检测器初始化完成 (设备: {device})")
        
        # 特征提取器
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
        logger.info("特征提取器初始化完成")
        
        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize(160),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # 性能统计
        self.detection_count = 0
        self.extraction_count = 0
    
    def get_logger(self):
        import logging
        return logging.getLogger("FaceProcessor")
    
    def detect_faces(self, image):
        """检测人脸并返回边界框和关键点"""
        logger = self.get_logger()
        
        # 如果是OpenCV图像，转换为PIL
        if isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        try:
            boxes, probs, landmarks = self.mtcnn.detect(image, landmarks=True)
            self.detection_count += 1
            
            if boxes is not None:
                logger.debug(f"检测到 {len(boxes)} 张人脸")
            else:
                logger.debug("未检测到人脸")
            
            return boxes, probs, landmarks
        except Exception as e:
            logger.error(f"人脸检测失败: {str(e)}")
            return None, None, None
    
    def extract_embeddings(self, image, boxes):
        """提取人脸特征向量"""
        logger = self.get_logger()
        
        if isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        faces = []
        for box in boxes:
            # 扩展边界框，增加10%的边距
            expanded_box = self.expand_bbox(box, image.size, margin=0.1)
            
            # 裁剪人脸区域
            face = image.crop(expanded_box)
            
            # 对齐人脸（可选）
            # aligned_face = self.align_face(np.array(face), landmarks)
            # face = Image.fromarray(aligned_face)
            
            # 预处理
            face = self.transform(face).unsqueeze(0).to(self.device)
            faces.append(face)
        
        if not faces:
            return None
        
        embeddings = []
        with torch.no_grad():
            for face in faces:
                embedding = self.resnet(face).cpu().numpy()
                embeddings.append(embedding[0])  # 去掉批次维度
                self.extraction_count += 1
        
        return np.array(embeddings)
    
    def expand_bbox(self, box, image_size, margin=0.1):
        """扩展边界框，增加边距"""
        width = box[2] - box[0]
        height = box[3] - box[1]
        
        # 计算扩展量
        dx = width * margin
        dy = height * margin
        
        # 应用扩展
        x1 = max(0, box[0] - dx)
        y1 = max(0, box[1] - dy)
        x2 = min(image_size[0], box[2] + dx)
        y2 = min(image_size[1], box[3] + dy)
        
        return (x1, y1, x2, y2)
    
    def align_face(self, image, landmarks):
        """使用关键点对齐人脸"""
        if landmarks is None or len(landmarks) == 0:
            return image
        
        # 获取关键点
        left_eye = landmarks[0][0]
        right_eye = landmarks[0][1]
        nose = landmarks[0][2]
        
        # 计算眼睛角度
        dy = right_eye[1] - left_eye[1]
        dx = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dy, dx))
        
        # 旋转中心（使用鼻子点作为中心）
        center = (int(nose[0]), int(nose[1]))
        
        # 旋转矩阵
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # 执行旋转
        aligned = cv2.warpAffine(image, rotation_matrix, (image.shape[1], image.shape[0]), 
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
        return aligned
    
    def save_config(self, config_path):
        """保存预处理配置"""
        config = {
            "transform": {
                "resize": 160,
                "normalize_mean": [0.5, 0.5, 0.5],
                "normalize_std": [0.5, 0.5, 0.5]
            }
        }
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    def get_stats(self):
        """获取处理统计信息"""
        return {
            "detection_count": self.detection_count,
            "extraction_count": self.extraction_count
        }

    def cv2_put_chinese(self,img, text, position, color, font_size=30, font_path="simsun.ttc"):
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        font = ImageFont.truetype(font_path, font_size)
        draw.text(position, text, fill=color, font=font)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

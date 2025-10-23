import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import json
import os

class AprilTagCalibratorFixed:
    def __init__(self, tag_family='DICT_APRILTAG_36h11', tag_size=0.08):
        """
        修复的AprilTag标定器 - 使用OpenCV的ArUco检测器
        
        参数:
        - tag_family: ArUco字典名称
        - tag_size: Tag的实际物理尺寸（米），默认10cm
        """
        self.tag_family = tag_family
        self.tag_size = tag_size
        self.detector = None
        self.camera_matrix = None
        self.dist_coeffs = None
        self.calibration_data = []
        
        self.init_detector()
    
    def init_detector(self):
        """初始化ArUco检测器"""
        try:
            # 定义AprilTag字典
            aruco_dict = cv2.aruco.getPredefinedDictionary(self.get_aruco_dict(self.tag_family))
            parameters = cv2.aruco.DetectorParameters()
            self.detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
            print(f"✅ 使用OpenCV ArUco检测器，字典: {self.tag_family}")
        except Exception as e:
            print(f"❌ 初始化ArUco检测器失败: {e}")
            self.detector = None
    
    def get_aruco_dict(self, tag_family):
        """将AprilTag家族名称映射到OpenCV ArUco字典"""
        dict_mapping = {
            'tag36h11': cv2.aruco.DICT_APRILTAG_36h11,
            'DICT_APRILTAG_36h11': cv2.aruco.DICT_APRILTAG_36h11,
            'tag25h9': cv2.aruco.DICT_APRILTAG_25h9,
            'tag16h5': cv2.aruco.DICT_APRILTAG_16h5
        }
        return dict_mapping.get(tag_family, cv2.aruco.DICT_APRILTAG_36h11)
    
    def detect_tags(self, image):
        """检测图像中的ArUco标记"""
        if self.detector is None:
            print("错误: ArUco检测器未初始化")
            return [], []
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        try:
            # 检测标记
            corners, ids, rejected = self.detector.detectMarkers(gray)
            return corners, ids
        except Exception as e:
            print(f"标记检测失败: {e}")
            return [], []
    
    def calculate_pixel_ratio(self, image, tag_id=0):
        """
        基于ArUco标记计算像素到实际尺寸的转换比例
        
        返回:
        - pixel_to_mm_ratio: 毫米/像素
        - tag_info: Tag的详细信息
        - success: 是否成功
        """
        corners, ids = self.detect_tags(image)
        
        if ids is None or len(ids) == 0:
            print("未检测到ArUco标记")
            return None, None, False
        
        # 找到指定ID的Tag（如果提供了tag_id）
        target_index = -1
        if tag_id >= 0:
            for i, detected_id in enumerate(ids):
                if detected_id[0] == tag_id:
                    target_index = i
                    break
        
        # 如果没有找到指定ID，使用第一个检测到的标记
        if target_index == -1 and len(ids) > 0:
            target_index = 0
            tag_id = ids[0][0]
        
        if target_index == -1:
            print(f"未找到可用的ArUco标记")
            return None, None, False
        
        # 获取标记的角点坐标
        tag_corners = corners[target_index][0]
        
        # 计算标记在图像中的像素尺寸
        width_pixels = np.linalg.norm(tag_corners[0] - tag_corners[1])
        height_pixels = np.linalg.norm(tag_corners[0] - tag_corners[3])
        avg_size_pixels = (width_pixels + height_pixels) / 2
        
        # 计算转换比例（米/像素 -> 毫米/像素）
        pixel_to_m_ratio = self.tag_size / avg_size_pixels
        pixel_to_mm_ratio = pixel_to_m_ratio * 1000  # 转换为毫米/像素
        
        # 构建Tag信息
        tag_info = {
            'tag_id': tag_id,
            'corners': tag_corners.tolist(),
            'center': np.mean(tag_corners, axis=0).tolist(),
            'pixel_size': avg_size_pixels,
            'physical_size_m': self.tag_size,
            'pixel_to_mm_ratio': pixel_to_mm_ratio
        }
        
        print(f"✅ 检测到Tag {tag_info['tag_id']}, 像素尺寸: {avg_size_pixels:.2f}px")
        print(f"📏 转换比例: {pixel_to_mm_ratio:.6f} mm/px")
        
        return pixel_to_mm_ratio, tag_info, True
    
    def visualize_detection(self, image, save_path=None):
        """可视化ArUco标记检测结果"""
        corners, ids = self.detect_tags(image)
        vis_image = image.copy()
        
        if ids is not None and len(ids) > 0:
            # 绘制检测到的标记
            cv2.aruco.drawDetectedMarkers(vis_image, corners, ids)
            
            for i, corner in enumerate(corners):
                tag_id = ids[i][0]
                center = np.mean(corner[0], axis=0).astype(int)
                
                # 计算像素尺寸
                width_px = np.linalg.norm(corner[0][0] - corner[0][1])
                pixel_to_mm = (self.tag_size * 1000) / width_px
                
                # 显示Tag ID和尺寸信息
                cv2.putText(vis_image, f"ID: {tag_id}", 
                           (center[0], center[1] - 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(vis_image, f"{pixel_to_mm:.3f} mm/px", 
                           (center[0], center[1] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        if save_path:
            cv2.imwrite(save_path, vis_image)
        
        return vis_image
    
    def save_calibration_data(self, file_path):
        """保存标定数据"""
        data = {
            'tag_family': self.tag_family,
            'tag_size': self.tag_size,
            'camera_matrix': self.camera_matrix.tolist() if self.camera_matrix is not None else None,
            'dist_coeffs': self.dist_coeffs.tolist() if self.dist_coeffs is not None else None,
            'calibration_data': self.calibration_data
        }
        
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"标定数据已保存到: {file_path}")
    
    def load_calibration_data(self, file_path):
        """加载标定数据"""
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        self.tag_family = data.get('tag_family', self.tag_family)
        self.tag_size = data.get('tag_size', self.tag_size)
        
        camera_matrix = data.get('camera_matrix')
        if camera_matrix:
            self.camera_matrix = np.array(camera_matrix)
        
        dist_coeffs = data.get('dist_coeffs')
        if dist_coeffs:
            self.dist_coeffs = np.array(dist_coeffs)
        
        self.calibration_data = data.get('calibration_data', [])
        
        print(f"标定数据已从 {file_path} 加载")
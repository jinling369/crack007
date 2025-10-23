# 内切圆方法失败
'''
import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize, remove_small_objects
import math
from maximum_inscribed_circle import MaximumInscribedCircleCalculator

class CrackWidthCalculator:
    def __init__(self, pixel_to_mm_ratio=0.1, method='combined'):
        self.pixel_to_mm_ratio = pixel_to_mm_ratio
        self.method = method
        self.inscribed_calculator = MaximumInscribedCircleCalculator(pixel_to_mm_ratio)
    
    def calculate_crack_width(self, binary_image, bbox):
        """计算裂缝宽度 - 支持多种方法"""
        if self.method == 'inscribed_circle':
            return self.inscribed_calculator.calculate_crack_width(binary_image, bbox)
        elif self.method == 'skeleton':
            return self.calculate_with_skeleton_method(binary_image, bbox)
        else:  # combined
            return self.calculate_combined_method(binary_image, bbox)
    
    def calculate_with_skeleton_method(self, binary_image, bbox):
        """使用骨架法计算裂缝宽度"""
        x, y, w, h = bbox
        
        # 提取裂缝区域
        crack_roi = binary_image[max(0,y-5):min(binary_image.shape[0], y+h+5), 
                               max(0,x-5):min(binary_image.shape[1], x+w+5)]
        
        if crack_roi.size == 0 or np.sum(crack_roi) == 0:
            return 0.0, 0.0, []
            
        try:
            # 骨架化提取
            skeleton = self.advanced_skeletonize(crack_roi)
            
            if np.sum(skeleton) == 0:
                return 0.0, 0.0, []
            
            # 多方法宽度测量
            normal_widths = self.measure_width_along_normal(crack_roi, skeleton)
            distance_widths = self.measure_width_along_skeleton(crack_roi, skeleton)
            
            # 融合测量结果
            fused_widths = self.fuse_width_measurements(normal_widths, distance_widths)
            
            if len(fused_widths) == 0:
                return 0.0, 0.0, []
                
            # 统计结果
            valid_widths = self.filter_valid_widths(fused_widths)
            
            if len(valid_widths) == 0:
                return 0.0, 0.0, []
                
            max_width = np.max(valid_widths) * self.pixel_to_mm_ratio
            avg_width = np.mean(valid_widths) * self.pixel_to_mm_ratio
            
            return max_width, avg_width, valid_widths
            
        except Exception as e:
            print(f"骨架法宽度计算错误: {e}")
            return 0.0, 0.0, []
    
    def calculate_combined_method(self, binary_image, bbox):
        """组合方法：结合内切圆法和骨架法"""
        # 使用内切圆法计算最大宽度
        max_width_ic, avg_width_ic, widths_ic = self.inscribed_calculator.calculate_crack_width(
            binary_image, bbox
        )
        
        # 使用骨架法计算平均宽度
        max_width_sk, avg_width_sk, widths_sk = self.calculate_with_skeleton_method(
            binary_image, bbox
        )
        
        # 融合结果
        if max_width_ic > 0 and max_width_sk > 0:
            max_width = max(max_width_ic, max_width_sk)
            
            if len(widths_ic) > 5 and len(widths_sk) > 5:
                avg_width = 0.6 * avg_width_ic + 0.4 * avg_width_sk
                all_widths = widths_ic + widths_sk
            elif len(widths_ic) > 5:
                avg_width = avg_width_ic
                all_widths = widths_ic
            else:
                avg_width = avg_width_sk
                all_widths = widths_sk
        elif max_width_ic > 0:
            max_width = max_width_ic
            avg_width = avg_width_ic
            all_widths = widths_ic
        else:
            max_width = max_width_sk
            avg_width = avg_width_sk
            all_widths = widths_sk
        
        return max_width, avg_width, all_widths
    
    # ========== 以下是需要保留的原有骨架法相关方法 ==========
    
    def advanced_skeletonize(self, binary_image):
        """改进的骨架化方法"""
        # 确保二值图像
        binary = (binary_image > 0).astype(np.uint8)
        
        # 方法1: 使用skimage的骨架化（更准确）
        try:
            skeleton_sk = skeletonize(binary)
            skeleton_sk = skeleton_sk.astype(np.uint8) * 255
        except:
            skeleton_sk = self.skeletonize(binary)  # 回退到原方法
        
        # 方法2: 形态学细化
        kernel = np.ones((3,3), np.uint8)
        skeleton_morph = cv2.ximgproc.thinning(binary, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
        
        # 融合两种骨架结果
        skeleton_combined = cv2.bitwise_or(skeleton_sk, skeleton_morph)
        
        # 去除小分支和噪声
        skeleton_cleaned = self.clean_skeleton(skeleton_combined)
        
        return skeleton_cleaned
    
    def clean_skeleton(self, skeleton):
        """清理骨架，去除小分支"""
        # 找到端点
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
        eroded = cv2.erode(skeleton, kernel)
        dilated = cv2.dilate(eroded, kernel)
        
        # 使用连通组件分析去除小分支
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            skeleton, connectivity=8
        )
        
        # 计算每个分支的长度
        branch_lengths = []
        for i in range(1, num_labels):
            branch_mask = (labels == i).astype(np.uint8)
            length = np.sum(branch_mask)
            branch_lengths.append((i, length))
        
        # 过滤短分支
        min_branch_length = 10  # 最小分支长度
        cleaned_skeleton = np.zeros_like(skeleton)
        
        for i, length in branch_lengths:
            if length >= min_branch_length:
                cleaned_skeleton[labels == i] = 255
        
        return cleaned_skeleton
    
    def measure_width_along_normal(self, binary_image, skeleton):
        """基于法线方向的精确宽度测量"""
        heights, widths = binary_image.shape
        skeleton_points = np.where(skeleton > 0)
        
        if len(skeleton_points[0]) == 0:
            return []
        
        # 提取轮廓用于边界检测
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if len(contours) == 0:
            return []
        
        contour = contours[0]
        contour_points = contour.reshape(-1, 2)
        
        normal_widths = []
        
        for i, (y, x) in enumerate(zip(skeleton_points[0], skeleton_points[1])):
            if i % 3 != 0:  # 采样，提高效率
                continue
                
            # 计算切线方向
            tangent = self.calculate_tangent(skeleton_points, i, window_size=5)
            if tangent is None:
                continue
                
            # 计算法线方向
            normal = (-tangent[1], tangent[0])  # 垂直方向
            
            # 沿法线搜索边界
            left_bound = self.find_boundary_along_vector((x, y), normal, binary_image, step=-1)
            right_bound = self.find_boundary_along_vector((x, y), normal, binary_image, step=1)
            
            if left_bound and right_bound:
                distance = np.sqrt((left_bound[0]-right_bound[0])**2 + (left_bound[1]-right_bound[1])**2)
                normal_widths.append(distance)
        
        return normal_widths
    
    def calculate_tangent(self, skeleton_points, index, window_size=5):
        """计算骨架点的切线方向"""
        y_coords, x_coords = skeleton_points
        
        start_idx = max(0, index - window_size)
        end_idx = min(len(x_coords), index + window_size + 1)
        
        if end_idx - start_idx < 3:
            return None
        
        # 使用线性回归计算方向
        x_window = x_coords[start_idx:end_idx]
        y_window = y_coords[start_idx:end_idx]
        
        if len(x_window) < 2:
            return None
        
        # 计算方向向量
        dx = x_window[-1] - x_window[0]
        dy = y_window[-1] - y_window[0]
        
        length = np.sqrt(dx**2 + dy**2)
        if length < 1e-6:
            return None
        
        return (dx/length, dy/length)
    
    def find_boundary_along_vector(self, start_point, direction, binary_image, step=1, max_steps=50):
        """沿指定方向搜索边界"""
        x, y = start_point
        dx, dy = direction
        
        for i in range(1, max_steps):
            current_x = int(x + step * i * dx)
            current_y = int(y + step * i * dy)
            
            # 检查边界
            if (current_x < 0 or current_x >= binary_image.shape[1] or 
                current_y < 0 or current_y >= binary_image.shape[0]):
                return None
            
            # 检查是否到达背景
            if binary_image[current_y, current_x] == 0:
                return (current_x, current_y)
        
        return None
    
    def measure_width_along_skeleton(self, binary_image, skeleton):
        """改进的距离变换宽度测量"""
        # 计算欧氏距离变换
        distances = ndimage.distance_transform_edt(binary_image)
        skeleton_points = np.where(skeleton > 0)
        
        if len(skeleton_points[0]) == 0:
            return []
        
        widths = []
        for y, x in zip(skeleton_points[0], skeleton_points[1]):
            # 获取局部区域
            y_min = max(0, y-1)
            y_max = min(binary_image.shape[0], y+2)
            x_min = max(0, x-1)
            x_max = min(binary_image.shape[1], x+2)
            
            local_region = binary_image[y_min:y_max, x_min:x_max]
            
            # 只有在骨架点周围有足够前景像素时才计算
            if np.sum(local_region) >= 3:  # 至少3个前景像素
                width = distances[y, x] * 2
                widths.append(width)
        
        return widths
    
    def fuse_width_measurements(self, normal_widths, distance_widths):
        """融合两种测量方法的结果"""
        if not normal_widths and not distance_widths:
            return []
        
        if not normal_widths:
            return distance_widths
        if not distance_widths:
            return normal_widths
        
        # 对两种方法的结果进行加权融合
        fused_widths = []
        
        # 法线方法通常更准确，给予更高权重
        normal_mean = np.mean(normal_widths) if normal_widths else 0
        distance_mean = np.mean(distance_widths) if distance_widths else 0
        
        # 动态权重分配
        if len(normal_widths) >= 5:  # 法线方法有足够数据点
            weight_normal = 0.7
            weight_distance = 0.3
        else:
            weight_normal = 0.3
            weight_distance = 0.7
        
        # 融合平均值
        if normal_mean > 0 and distance_mean > 0:
            fused_mean = weight_normal * normal_mean + weight_distance * distance_mean
            # 使用融合后的均值调整所有测量值
            for widths, weight in [(normal_widths, weight_normal), (distance_widths, weight_distance)]:
                if widths:
                    local_mean = np.mean(widths)
                    if local_mean > 0:
                        adjustment = fused_mean / local_mean
                        adjusted_widths = [w * adjustment for w in widths]
                        fused_widths.extend(adjusted_widths)
        
        return fused_widths if fused_widths else (normal_widths + distance_widths)
    
    def filter_valid_widths(self, widths, min_width=1, max_width=100):
        """过滤合理的宽度值"""
        if not widths:
            return []
        
        # 转换numpy数组便于计算
        widths_array = np.array(widths)
        
        # 移除异常值（使用IQR方法）
        q1 = np.percentile(widths_array, 25)
        q3 = np.percentile(widths_array, 75)
        iqr = q3 - q1
        
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        valid_mask = (widths_array >= max(min_width, lower_bound)) & (widths_array <= min(max_width, upper_bound))
        valid_widths = widths_array[valid_mask].tolist()
        
        return valid_widths
    
    def skeletonize(self, image):
        """保留原骨架化方法作为备用"""
        size = np.size(image)
        skel = np.zeros(image.shape, np.uint8)
        
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
        done = False
        
        while not done:
            eroded = cv2.erode(image, element)
            temp = cv2.dilate(eroded, element)
            temp = cv2.subtract(image, temp)
            skel = cv2.bitwise_or(skel, temp)
            image = eroded.copy()
            
            zeros = size - cv2.countNonZero(image)
            if zeros == size:
                done = True
                
        return skel
    
    def set_pixel_ratio(self, ratio):
        """设置像素到实际尺寸的转换比例"""
        self.pixel_to_mm_ratio = ratio
        self.inscribed_calculator.set_pixel_ratio(ratio)
    
    def set_method(self, method):
        """设置计算方法"""
        self.method = method

'''


import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize, remove_small_objects
import math

class CrackWidthCalculator:
    def __init__(self, pixel_to_mm_ratio=0.1):
        self.pixel_to_mm_ratio = pixel_to_mm_ratio
    
    def calculate_crack_width(self, binary_image, bbox):
        """计算裂缝宽度 - 改进版本"""
        x, y, w, h = bbox
        
        # 提取裂缝区域并添加边界填充
        crack_roi = binary_image[max(0,y-5):min(binary_image.shape[0], y+h+5), 
                               max(0,x-5):min(binary_image.shape[1], x+w+5)]
        
        if crack_roi.size == 0 or np.sum(crack_roi) == 0:
            return 0.0, 0.0, []
            
        try:
            # 改进的骨架化提取
            skeleton = self.advanced_skeletonize(crack_roi)
            
            if np.sum(skeleton) == 0:
                return 0.0, 0.0, []
            
            # 多方法宽度测量
            normal_widths = self.measure_width_along_normal(crack_roi, skeleton)
            distance_widths = self.measure_width_along_skeleton(crack_roi, skeleton)
            
            # 融合测量结果
            fused_widths = self.fuse_width_measurements(normal_widths, distance_widths)
            
            if len(fused_widths) == 0:
                return 0.0, 0.0, []
                
            # 统计结果
            valid_widths = self.filter_valid_widths(fused_widths)
            
            if len(valid_widths) == 0:
                return 0.0, 0.0, []
                
            max_width = np.max(valid_widths) * self.pixel_to_mm_ratio
            avg_width = np.mean(valid_widths) * self.pixel_to_mm_ratio
            
            return max_width, avg_width, valid_widths
            
        except Exception as e:
            print(f"宽度计算错误: {e}")
            return 0.0, 0.0, []
    
    # 在 CrackWidthCalculator 类中添加方法：

    def calculate_manual_annotation_width(self, original_image, bbox):
        """
        为手动标注计算裂缝宽度
        使用改进的图像预处理
        """
        x, y, w, h = bbox
        
        # 扩展区域以确保捕获完整裂缝
        padding = 10
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(original_image.shape[1], x + w + padding)
        y2 = min(original_image.shape[0], y + h + padding)
        
        crack_roi = original_image[y1:y2, x1:x2]
        
        if crack_roi.size == 0:
            return 0.0, 0.0, []
        
        # 多种图像预处理方法
        gray = cv2.cvtColor(crack_roi, cv2.COLOR_BGR2GRAY)
        
        # 方法1: 自适应阈值
        binary1 = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # 方法2: Otsu阈值
        _, binary2 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # 方法3: 边缘检测增强
        edges = cv2.Canny(gray, 50, 150)
        
        # 融合二值化结果
        binary_combined = cv2.bitwise_or(binary1, binary2)
        binary_combined = cv2.bitwise_or(binary_combined, edges)
        
        # 形态学操作清理噪声
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        binary_cleaned = cv2.morphologyEx(binary_combined, cv2.MORPH_CLOSE, kernel)
        binary_cleaned = cv2.morphologyEx(binary_cleaned, cv2.MORPH_OPEN, kernel)
        
        # 调整bbox坐标（因为加了padding）
        adjusted_bbox = [padding, padding, w, h]
        
        # 计算宽度
        max_width, avg_width, widths = self.calculate_crack_width(binary_cleaned, adjusted_bbox)
        
        return max_width, avg_width, widths


    def advanced_skeletonize(self, binary_image):
        """改进的骨架化方法"""
        # 确保二值图像
        binary = (binary_image > 0).astype(np.uint8)
        
        # 方法1: 使用skimage的骨架化（更准确）
        try:
            skeleton_sk = skeletonize(binary)
            skeleton_sk = skeleton_sk.astype(np.uint8) * 255
        except:
            skeleton_sk = self.skeletonize(binary)  # 回退到原方法
        
        # 方法2: 形态学细化
        kernel = np.ones((3,3), np.uint8)
        skeleton_morph = cv2.ximgproc.thinning(binary, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
        
        # 融合两种骨架结果
        skeleton_combined = cv2.bitwise_or(skeleton_sk, skeleton_morph)
        
        # 去除小分支和噪声
        skeleton_cleaned = self.clean_skeleton(skeleton_combined)
        
        return skeleton_cleaned
    
    def clean_skeleton(self, skeleton):
        """清理骨架，去除小分支"""
        # 找到端点
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
        eroded = cv2.erode(skeleton, kernel)
        dilated = cv2.dilate(eroded, kernel)
        
        # 使用连通组件分析去除小分支
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            skeleton, connectivity=8
        )
        
        # 计算每个分支的长度
        branch_lengths = []
        for i in range(1, num_labels):
            branch_mask = (labels == i).astype(np.uint8)
            length = np.sum(branch_mask)
            branch_lengths.append((i, length))
        
        # 过滤短分支
        min_branch_length = 10  # 最小分支长度
        cleaned_skeleton = np.zeros_like(skeleton)
        
        for i, length in branch_lengths:
            if length >= min_branch_length:
                cleaned_skeleton[labels == i] = 255
        
        return cleaned_skeleton
    
    def measure_width_along_normal(self, binary_image, skeleton):
        """基于法线方向的精确宽度测量"""
        heights, widths = binary_image.shape
        skeleton_points = np.where(skeleton > 0)
        
        if len(skeleton_points[0]) == 0:
            return []
        
        # 提取轮廓用于边界检测
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if len(contours) == 0:
            return []
        
        contour = contours[0]
        contour_points = contour.reshape(-1, 2)
        
        normal_widths = []
        
        for i, (y, x) in enumerate(zip(skeleton_points[0], skeleton_points[1])):
            if i % 3 != 0:  # 采样，提高效率
                continue
                
            # 计算切线方向
            tangent = self.calculate_tangent(skeleton_points, i, window_size=5)
            if tangent is None:
                continue
                
            # 计算法线方向
            normal = (-tangent[1], tangent[0])  # 垂直方向
            
            # 沿法线搜索边界
            left_bound = self.find_boundary_along_vector((x, y), normal, binary_image, step=-1)
            right_bound = self.find_boundary_along_vector((x, y), normal, binary_image, step=1)
            
            if left_bound and right_bound:
                distance = np.sqrt((left_bound[0]-right_bound[0])**2 + (left_bound[1]-right_bound[1])**2)
                normal_widths.append(distance)
        
        return normal_widths
    
    def calculate_tangent(self, skeleton_points, index, window_size=5):
        """计算骨架点的切线方向"""
        y_coords, x_coords = skeleton_points
        
        start_idx = max(0, index - window_size)
        end_idx = min(len(x_coords), index + window_size + 1)
        
        if end_idx - start_idx < 3:
            return None
        
        # 使用线性回归计算方向
        x_window = x_coords[start_idx:end_idx]
        y_window = y_coords[start_idx:end_idx]
        
        if len(x_window) < 2:
            return None
        
        # 计算方向向量
        dx = x_window[-1] - x_window[0]
        dy = y_window[-1] - y_window[0]
        
        length = np.sqrt(dx**2 + dy**2)
        if length < 1e-6:
            return None
        
        return (dx/length, dy/length)
    
    def find_boundary_along_vector(self, start_point, direction, binary_image, step=1, max_steps=50):
        """沿指定方向搜索边界"""
        x, y = start_point
        dx, dy = direction
        
        for i in range(1, max_steps):
            current_x = int(x + step * i * dx)
            current_y = int(y + step * i * dy)
            
            # 检查边界
            if (current_x < 0 or current_x >= binary_image.shape[1] or 
                current_y < 0 or current_y >= binary_image.shape[0]):
                return None
            
            # 检查是否到达背景
            if binary_image[current_y, current_x] == 0:
                return (current_x, current_y)
        
        return None
    
    def measure_width_along_skeleton(self, binary_image, skeleton):
        """改进的距离变换宽度测量"""
        # 计算欧氏距离变换
        distances = ndimage.distance_transform_edt(binary_image)
        skeleton_points = np.where(skeleton > 0)
        
        if len(skeleton_points[0]) == 0:
            return []
        
        widths = []
        for y, x in zip(skeleton_points[0], skeleton_points[1]):
            # 获取局部区域
            y_min = max(0, y-1)
            y_max = min(binary_image.shape[0], y+2)
            x_min = max(0, x-1)
            x_max = min(binary_image.shape[1], x+2)
            
            local_region = binary_image[y_min:y_max, x_min:x_max]
            
            # 只有在骨架点周围有足够前景像素时才计算
            if np.sum(local_region) >= 3:  # 至少3个前景像素
                width = distances[y, x] * 2
                widths.append(width)
        
        return widths
    
    def fuse_width_measurements(self, normal_widths, distance_widths):
        """融合两种测量方法的结果"""
        if not normal_widths and not distance_widths:
            return []
        
        if not normal_widths:
            return distance_widths
        if not distance_widths:
            return normal_widths
        
        # 对两种方法的结果进行加权融合
        fused_widths = []
        
        # 法线方法通常更准确，给予更高权重
        normal_mean = np.mean(normal_widths) if normal_widths else 0
        distance_mean = np.mean(distance_widths) if distance_widths else 0
        
        # 动态权重分配
        if len(normal_widths) >= 5:  # 法线方法有足够数据点
            weight_normal = 0.7
            weight_distance = 0.3
        else:
            weight_normal = 0.3
            weight_distance = 0.7
        
        # 融合平均值
        if normal_mean > 0 and distance_mean > 0:
            fused_mean = weight_normal * normal_mean + weight_distance * distance_mean
            # 使用融合后的均值调整所有测量值
            for widths, weight in [(normal_widths, weight_normal), (distance_widths, weight_distance)]:
                if widths:
                    local_mean = np.mean(widths)
                    if local_mean > 0:
                        adjustment = fused_mean / local_mean
                        adjusted_widths = [w * adjustment for w in widths]
                        fused_widths.extend(adjusted_widths)
        
        return fused_widths if fused_widths else (normal_widths + distance_widths)
    
    def filter_valid_widths(self, widths, min_width=1, max_width=100):
        """过滤合理的宽度值"""
        if not widths:
            return []
        
        # 转换numpy数组便于计算
        widths_array = np.array(widths)
        
        # 移除异常值（使用IQR方法）
        q1 = np.percentile(widths_array, 25)
        q3 = np.percentile(widths_array, 75)
        iqr = q3 - q1
        
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        valid_mask = (widths_array >= max(min_width, lower_bound)) & (widths_array <= min(max_width, upper_bound))
        valid_widths = widths_array[valid_mask].tolist()
        
        return valid_widths
    
    def skeletonize(self, image):
        """保留原骨架化方法作为备用"""
        size = np.size(image)
        skel = np.zeros(image.shape, np.uint8)
        
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
        done = False
        
        while not done:
            eroded = cv2.erode(image, element)
            temp = cv2.dilate(eroded, element)
            temp = cv2.subtract(image, temp)
            skel = cv2.bitwise_or(skel, temp)
            image = eroded.copy()
            
            zeros = size - cv2.countNonZero(image)
            if zeros == size:
                done = True
                
        return skel
    
    def set_pixel_ratio(self, ratio):
        """设置像素到实际尺寸的转换比例"""
        self.pixel_to_mm_ratio = ratio



'''
import cv2
import numpy as np
from scipy import ndimage

class CrackWidthCalculator:
    def __init__(self, pixel_to_mm_ratio=0.1):
        self.pixel_to_mm_ratio = pixel_to_mm_ratio
    
    def calculate_crack_width(self, binary_image, bbox):
        """计算裂缝宽度"""
        x, y, w, h = bbox
        
        # 提取裂缝区域
        crack_roi = binary_image[y:y+h, x:x+w]
        
        if crack_roi.size == 0:
            return 0.0, 0.0
            
        # 骨架化提取中心线
        skeleton = self.skeletonize(crack_roi)
        
        # 计算宽度
        widths = self.measure_width_along_skeleton(crack_roi, skeleton)
        
        if len(widths) == 0:
            return 0.0, 0.0
            
        max_width = np.max(widths) * self.pixel_to_mm_ratio
        avg_width = np.mean(widths) * self.pixel_to_mm_ratio
        
        return max_width, avg_width
    
    def skeletonize(self, image):
        """骨架化提取裂缝中心线"""
        size = np.size(image)
        skel = np.zeros(image.shape, np.uint8)
        
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
        done = False
        
        while not done:
            eroded = cv2.erode(image, element)
            temp = cv2.dilate(eroded, element)
            temp = cv2.subtract(image, temp)
            skel = cv2.bitwise_or(skel, temp)
            image = eroded.copy()
            
            zeros = size - cv2.countNonZero(image)
            if zeros == size:
                done = True
                
        return skel
    
    def measure_width_along_skeleton(self, binary_image, skeleton):
        """沿骨架测量宽度"""
        distances = ndimage.distance_transform_edt(binary_image)
        skeleton_points = np.where(skeleton > 0)
        
        if len(skeleton_points[0]) == 0:
            return []
            
        widths = []
        for y, x in zip(skeleton_points[0], skeleton_points[1]):
            width = distances[y, x] * 2
            widths.append(width)
            
        return widths
    
    def set_pixel_ratio(self, ratio):
        """设置像素到实际尺寸的转换比例"""
        self.pixel_to_mm_ratio = ratio   
'''
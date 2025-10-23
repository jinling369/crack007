import cv2
import numpy as np
import matplotlib.pyplot as plt
import glob
import json
import os
from datetime import datetime

class CameraCalibrator:
    def __init__(self, pattern_size=(9, 6), square_size=0.018):
        """
        相机标定器
        
        参数:
        - pattern_size: 棋盘格内角点数量 (columns, rows)
        - square_size: 棋盘格方格的实际物理尺寸（米）
        """
        self.pattern_size = pattern_size
        self.square_size = square_size
        
        # 标定结果
        self.camera_matrix = None
        self.dist_coeffs = None
        self.calibration_error = None
        self.calibration_images = []
        self.objpoints = []  # 3D世界坐标点
        self.imgpoints = []  # 2D图像坐标点
        
        # 标定状态
        self.is_calibrated = False
        
    def find_chessboard_corners(self, image_paths, show_corners=False):
        """
        查找棋盘格角点
        
        参数:
        - image_paths: 棋盘格图像路径列表
        - show_corners: 是否显示角点检测结果
        
        返回:
        - success_count: 成功检测的图像数量
        """
        print("开始查找棋盘格角点...")
        
        # 准备3D对象点 (0,0,0), (1,0,0), (2,0,0) ....
        objp = np.zeros((self.pattern_size[0] * self.pattern_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.pattern_size[0], 0:self.pattern_size[1]].T.reshape(-1, 2)
        objp *= self.square_size
        
        self.objpoints = []
        self.imgpoints = []
        self.calibration_images = []
        success_count = 0
        
        for i, image_path in enumerate(image_paths):
            print(f"处理图像 {i+1}/{len(image_paths)}: {os.path.basename(image_path)}")
            
            # 读取图像
            img = cv2.imread(image_path)
            if img is None:
                print(f"  无法读取图像: {image_path}")
                continue
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # 查找棋盘格角点
            ret, corners = cv2.findChessboardCorners(gray, self.pattern_size, None)
            
            if ret:
                # 精细化角点位置
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                
                self.objpoints.append(objp)
                self.imgpoints.append(corners_refined)
                self.calibration_images.append(img)
                success_count += 1
                
                print(f"  成功检测到角点")
                
                # 显示角点（可选）
                if show_corners:
                    img_with_corners = img.copy()
                    cv2.drawChessboardCorners(img_with_corners, self.pattern_size, corners_refined, ret)
                    
                    # 调整显示尺寸
                    display_scale = min(800 / img_with_corners.shape[1], 600 / img_with_corners.shape[0])
                    if display_scale < 1:
                        new_width = int(img_with_corners.shape[1] * display_scale)
                        new_height = int(img_with_corners.shape[0] * display_scale)
                        img_display = cv2.resize(img_with_corners, (new_width, new_height))
                    else:
                        img_display = img_with_corners
                    
                    cv2.imshow('棋盘格角点检测', img_display)
                    cv2.waitKey(500)  # 显示0.5秒
            else:
                print(f"  未找到棋盘格角点")
        
        if show_corners:
            cv2.destroyAllWindows()
            
        print(f"角点查找完成: {success_count}/{len(image_paths)} 张图像成功")
        return success_count
    
    def calibrate_camera(self):
        """
        执行相机标定
        
        返回:
        - success: 标定是否成功
        """
        if len(self.objpoints) < 5:
            print(f"错误: 需要至少5张有效的标定图像，当前只有 {len(self.objpoints)} 张")
            return False
        
        print("开始相机标定...")
        
        # 获取图像尺寸（假设所有图像尺寸相同）
        img_shape = self.calibration_images[0].shape[:2]
        img_shape = (img_shape[1], img_shape[0])  # 转换为 (width, height)
        
        # 执行相机标定
        ret, self.camera_matrix, self.dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            self.objpoints, self.imgpoints, img_shape, None, None
        )
        
        if ret:
            self.calibration_error = ret
            self.is_calibrated = True
            
            print("相机标定成功!")
            print(f"重投影误差: {self.calibration_error:.4f}")
            print(f"相机内参矩阵:")
            print(self.camera_matrix)
            print(f"畸变系数: {self.dist_coeffs.ravel()}")
            
            return True
        else:
            print("相机标定失败")
            return False
    
    def undistort_image(self, image, keep_original_size=True):
        """
        对图像进行去畸变 - 改进版本
        
        参数:
        - image: 输入图像
        - keep_original_size: 是否保持原始图像尺寸
        
        返回:
        - undistorted_image: 去畸变后的图像
        """
        if not self.is_calibrated:
            print("警告: 相机未标定，无法进行去畸变")
            return image
        
        h, w = image.shape[:2]
        
        try:
            if keep_original_size:
                # 方法1: 保持原始尺寸，不去裁剪ROI
                undistorted = cv2.undistort(image, self.camera_matrix, self.dist_coeffs)
                return undistorted
            else:
                # 方法2: 优化相机矩阵并裁剪ROI（原始方法）
                new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
                    self.camera_matrix, self.dist_coeffs, (w, h), 1, (w, h)
                )
                
                # 进行去畸变
                undistorted = cv2.undistort(image, self.camera_matrix, self.dist_coeffs, None, new_camera_matrix)
                
                # 裁剪ROI区域
                x, y, w_roi, h_roi = roi
                if w_roi > 0 and h_roi > 0:  # 确保ROI有效
                    undistorted = undistorted[y:y+h_roi, x:x+w_roi]
                
                return undistorted
                
        except Exception as e:
            print(f"去畸变过程中出错: {e}")
            return image
    
    def calculate_reprojection_errors(self):
        """
        计算每张图像的重投影误差
        
        返回:
        - errors: 每张图像的重投影误差列表
        - mean_error: 平均重投影误差
        """
        if not self.is_calibrated:
            print("错误: 相机未标定")
            return None, None
        
        total_error = 0
        errors = []
        
        for i in range(len(self.objpoints)):
            # 投影3D点到2D图像平面
            imgpoints2, _ = cv2.projectPoints(
                self.objpoints[i], 
                self.rvecs[i] if hasattr(self, 'rvecs') else np.zeros(3),
                self.tvecs[i] if hasattr(self, 'tvecs') else np.zeros(3),
                self.camera_matrix, 
                self.dist_coeffs
            )
            
            # 计算误差
            error = cv2.norm(self.imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            errors.append(error)
            total_error += error
        
        mean_error = total_error / len(self.objpoints)
        return errors, mean_error
    
    def save_calibration(self, file_path):
        """
        保存标定结果到文件
        
        参数:
        - file_path: 保存路径
        """
        if not self.is_calibrated:
            print("错误: 相机未标定，无法保存")
            return False
        
        calibration_data = {
            'calibration_date': datetime.now().isoformat(),
            'pattern_size': self.pattern_size,
            'square_size': self.square_size,
            'camera_matrix': self.camera_matrix.tolist(),
            'dist_coeffs': self.dist_coeffs.tolist(),
            'calibration_error': self.calibration_error,
            'image_count': len(self.calibration_images)
        }
        
        try:
            with open(file_path, 'w') as f:
                json.dump(calibration_data, f, indent=2)
            print(f"标定数据已保存到: {file_path}")
            return True
        except Exception as e:
            print(f"保存标定数据失败: {e}")
            return False
    
    def load_calibration(self, file_path):
        """
        从文件加载标定结果
        
        参数:
        - file_path: 文件路径
        """
        try:
            with open(file_path, 'r') as f:
                calibration_data = json.load(f)
            
            self.pattern_size = tuple(calibration_data['pattern_size'])
            self.square_size = calibration_data['square_size']
            self.camera_matrix = np.array(calibration_data['camera_matrix'])
            self.dist_coeffs = np.array(calibration_data['dist_coeffs'])
            self.calibration_error = calibration_data['calibration_error']
            self.is_calibrated = True
            
            print(f"标定数据已从 {file_path} 加载")
            print(f"标定日期: {calibration_data['calibration_date']}")
            print(f"使用图像数量: {calibration_data['image_count']}")
            
            return True
        except Exception as e:
            print(f"加载标定数据失败: {e}")
            return False
    
    def generate_calibration_report(self, output_dir='calibration_report'):
        """
        生成标定报告 - 修复中文乱码版本
        """
        if not self.is_calibrated:
            print("错误: 相机未标定，无法生成报告")
            return
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
        plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
        
        try:
            # 创建报告图像
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # 设置标题（使用英文避免字体问题）
            fig.suptitle('Camera Calibration Report', fontsize=16, fontweight='bold')
            
            # 1. 显示标定图像示例
            if len(self.calibration_images) > 0:
                sample_img = self.calibration_images[0]
                sample_img_rgb = cv2.cvtColor(sample_img, cv2.COLOR_BGR2RGB)
                axes[0, 0].imshow(sample_img_rgb)
                axes[0, 0].set_title('Calibration Image Example')
                axes[0, 0].axis('off')
            
            # 2. 显示去畸变效果对比
            if len(self.calibration_images) > 0:
                distorted = self.calibration_images[0]
                undistorted = self.undistort_image(distorted)
                
                # 并排显示
                comparison = np.hstack([distorted, undistorted])
                comparison_rgb = cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB)
                
                axes[0, 1].imshow(comparison_rgb)
                axes[0, 1].set_title('Distortion Correction\n(Left: Original, Right: Corrected)')
                axes[0, 1].axis('off')
            
            # 3. 相机内参矩阵 - 使用英文标签
            axes[1, 0].text(0.1, 0.9, 'Camera Matrix:', fontsize=12, fontweight='bold', 
                        transform=axes[1, 0].transAxes)
            matrix_text = f"""
            fx = {self.camera_matrix[0, 0]:.2f}   0   cx = {self.camera_matrix[0, 2]:.2f}
            0   fy = {self.camera_matrix[1, 1]:.2f}  cy = {self.camera_matrix[1, 2]:.2f}
            0     0       1
            """
            axes[1, 0].text(0.1, 0.7, matrix_text, fontfamily='monospace', fontsize=10, 
                        transform=axes[1, 0].transAxes)
            
            axes[1, 0].text(0.1, 0.4, 'Distortion Coefficients:', fontsize=12, fontweight='bold', 
                        transform=axes[1, 0].transAxes)
            dist_text = f"""
            k1 = {self.dist_coeffs[0, 0]:.6f}
            k2 = {self.dist_coeffs[0, 1]:.6f}
            p1 = {self.dist_coeffs[0, 2]:.6f}
            p2 = {self.dist_coeffs[0, 3]:.6f}
            k3 = {self.dist_coeffs[0, 4]:.6f}
            """
            axes[1, 0].text(0.1, 0.2, dist_text, fontfamily='monospace', fontsize=10, 
                        transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Camera Parameters')
            axes[1, 0].axis('off')
            
            # 4. 标定统计信息 - 使用英文
            stats_text = f"""
            Calibration Statistics:
            • Images Used: {len(self.calibration_images)}
            • Chessboard: {self.pattern_size[0]} × {self.pattern_size[1]}
            • Square Size: {self.square_size * 1000:.1f} mm
            • Reprojection Error: {self.calibration_error:.4f} px
            • Status: {'Success' if self.is_calibrated else 'Failed'}
            """
            axes[1, 1].text(0.1, 0.8, stats_text, fontsize=11, 
                        transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Calibration Statistics')
            axes[1, 1].axis('off')
            
            plt.tight_layout()
            report_path = os.path.join(output_dir, 'calibration_report.png')
            plt.savefig(report_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"标定报告已保存到: {report_path}")
            
        except Exception as e:
            print(f"生成报告时出错: {e}")
            # 恢复默认字体设置
            plt.rcParams.update(plt.rcParamsDefault)
    
    def get_camera_parameters(self):
        """
        获取相机参数
        
        返回:
        - dict: 包含相机参数的字典
        """
        if not self.is_calibrated:
            return None
        
        return {
            'camera_matrix': self.camera_matrix,
            'dist_coeffs': self.dist_coeffs,
            'fx': self.camera_matrix[0, 0],  # 焦距 x
            'fy': self.camera_matrix[1, 1],  # 焦距 y
            'cx': self.camera_matrix[0, 2],  # 主点 x
            'cy': self.camera_matrix[1, 2],  # 主点 y
            'calibration_error': self.calibration_error
        }

# 使用示例
def example_usage():
    """使用示例 - 修复版本"""
    # 创建标定器
    calibrator = CameraCalibrator(pattern_size=(9, 6), square_size=0.018)  # 2.5cm方格
    
    # 查找棋盘格图像
    image_paths = glob.glob("images/*.jpg") + glob.glob("images/*.png")
    
    if not image_paths:
        print("未找到标定图像，请将棋盘格图像放在 images/ 目录下")
        print("正在创建示例目录结构...")
        os.makedirs("images", exist_ok=True)
        print("请在 images/ 目录下放置棋盘格图像，然后重新运行")
        return
    
    print(f"找到 {len(image_paths)} 张标定图像")
    
    # 查找角点
    success_count = calibrator.find_chessboard_corners(image_paths, show_corners=True)
    
    if success_count >= 5:
        # 执行标定
        if calibrator.calibrate_camera():
            # 保存标定结果
            calibrator.save_calibration("camera_calibration.json")
            
            # 生成报告（使用安全的去畸变方法）
            try:
                calibrator.generate_calibration_report()
                print("标定报告生成成功")
            except Exception as e:
                print(f"生成标定报告时出错: {e}")
                # 即使报告生成失败，也继续保存标定数据
            
            # 获取相机参数
            params = calibrator.get_camera_parameters()
            if params:
                print("\n📷 相机标定完成!")
                print(f"📊 使用图像: {success_count} 张")
                print(f"🎯 重投影误差: {params['calibration_error']:.4f} 像素")
                print(f"🔧 焦距: fx={params['fx']:.2f}, fy={params['fy']:.2f}")
                print(f"📍 主点: cx={params['cx']:.2f}, cy={params['cy']:.2f}")
            else:
                print("获取相机参数失败")
        else:
            print("相机标定失败")
    else:
        print(f"有效图像不足，需要至少5张，当前只有 {success_count} 张")
        print("请确保:")
        print("1. 棋盘格完全可见")
        print("2. 图像清晰无模糊")
        print("3. 棋盘格有足够的对比度")
        print("4. 拍摄角度多样化")

if __name__ == "__main__":
    example_usage()
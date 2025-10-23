import cv2
import numpy as np
import json
import os
import glob
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

# 导入自定义模块
from apriltag_calibrator import AprilTagCalibratorFixed as AprilTagCalibrator
from crack_width_calculator import CrackWidthCalculator

class AprilTagCrackMeasurement:
    def __init__(self, calibration_file='camera_calibration.json'):
        """
        基于AprilTag的裂缝物理宽度测量
        
        参数:
        - calibration_file: 相机标定参数文件路径
        """
        self.calibration_file = calibration_file
        self.camera_matrix = None
        self.dist_coeffs = None
        self.apriltag_calibrator = None
        self.crack_calculator = None
        self.measurement_results = []
        
        self.load_camera_calibration()
        self.init_calibrators()
    
    def load_camera_calibration(self):
        """加载相机标定参数"""
        try:
            with open(self.calibration_file, 'r') as f:
                calibration_data = json.load(f)
            
            self.camera_matrix = np.array(calibration_data['camera_matrix'])
            self.dist_coeffs = np.array(calibration_data['dist_coeffs'])
            
            print("✅ 相机标定参数加载成功")
            print(f"   相机矩阵: {self.camera_matrix.shape}")
            print(f"   畸变系数: {self.dist_coeffs.shape}")
            
        except Exception as e:
            print(f"❌ 加载相机标定参数失败: {e}")
            # 使用默认值继续
            self.camera_matrix = np.eye(3)
            self.dist_coeffs = np.zeros((5, 1))
    
    def init_calibrators(self):
        """初始化标定器和计算器"""
        # 初始化AprilTag标定器，tag尺寸为8cm
        self.apriltag_calibrator = AprilTagCalibrator(tag_size=0.08)
        
        # 如果有相机参数，设置给AprilTag标定器
        if self.camera_matrix is not None:
            self.apriltag_calibrator.camera_matrix = self.camera_matrix
            self.apriltag_calibrator.dist_coeffs = self.dist_coeffs
        
        # 初始化裂缝宽度计算器（像素比例将在处理每张图像时设置）
        self.crack_calculator = CrackWidthCalculator()
        
        print("✅ 标定器和计算器初始化完成")
    
    def process_single_image(self, image_path, tag_size_cm=8, visualize=True):
        """
        处理单张图像并测量裂缝宽度
        
        参数:
        - image_path: 图像文件路径
        - tag_size_cm: AprilTag的实际物理尺寸（厘米）
        - visualize: 是否生成可视化结果
        
        返回:
        - measurement_result: 测量结果字典
        """
        print(f"\n🔍 处理图像: {os.path.basename(image_path)}")
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ 无法读取图像: {image_path}")
            return None
        
        # 畸变校正（如果相机参数可用）
        if self.camera_matrix is not None and self.dist_coeffs is not None:
            try:
                h, w = image.shape[:2]
                new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
                    self.camera_matrix, self.dist_coeffs, (w, h), 1, (w, h)
                )
                image = cv2.undistort(image, self.camera_matrix, self.dist_coeffs, None, new_camera_matrix)
                print("✅ 图像畸变校正完成")
            except Exception as e:
                print(f"⚠️ 畸变校正失败: {e}")
        
        # 设置AprilTag尺寸（转换为米）
        self.apriltag_calibrator.tag_size = tag_size_cm / 100.0
        
        # 检测AprilTag并计算像素比例
        pixel_ratio, tag_info, success = self.apriltag_calibrator.calculate_pixel_ratio(image)
        
        if not success:
            print(f"❌ 无法检测AprilTag或计算像素比例")
            return None
        
        print(f"✅ AprilTag检测成功 (ID: {tag_info['tag_id']})")
        print(f"   像素比例: {pixel_ratio:.6f} mm/px")
        print(f"   Tag像素尺寸: {tag_info['pixel_size']:.2f} px")
        
        # 设置裂缝宽度计算器的像素比例
        self.crack_calculator.set_pixel_ratio(pixel_ratio)
        
        # 手动选择裂缝区域（在实际应用中可以用自动检测替代）
        bbox = self.select_crack_region_manual(image, image_path)
        if bbox is None:
            print("❌ 未选择裂缝区域")
            return None
        
        # 转换为灰度图像用于裂缝分析
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 使用自适应阈值创建二值图像
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # 计算裂缝宽度
        max_width, avg_width, widths = self.crack_calculator.calculate_crack_width(binary, bbox)
        
        print(f"📏 裂缝宽度测量结果:")
        print(f"   最大宽度: {max_width:.3f} mm")
        print(f"   平均宽度: {avg_width:.3f} mm")
        print(f"   有效数据点: {len(widths)} 个")
        
        # 构建测量结果
        measurement_result = {
            'image_file': os.path.basename(image_path),
            'timestamp': datetime.now().isoformat(),
            'tag_id': tag_info['tag_id'],
            'tag_size_cm': tag_size_cm,
            'pixel_ratio_mm_per_px': pixel_ratio,
            'crack_bbox': bbox,
            'max_width_mm': max_width,
            'avg_width_mm': avg_width,
            'measurement_points': len(widths),
            'width_distribution': widths
        }
        
        # 可视化结果
        if visualize:
            self.visualize_measurement(image, measurement_result, tag_info)
        
        return measurement_result
    
    def select_crack_region_manual(self, image, image_path):
        """
        手动选择裂缝区域
        在实际应用中，这里可以替换为自动裂缝检测算法
        """
        # 创建一个临时图像用于显示
        display_image = image.copy()
        
        # 添加说明文字
        cv2.putText(display_image, "Select crack region and press SPACE", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display_image, "Press 'c' to cancel", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # 创建窗口
        cv2.namedWindow("Select Crack Region", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Select Crack Region", 800, 600)
        
        # ROI选择
        roi = cv2.selectROI("Select Crack Region", display_image, False, False)
        cv2.destroyWindow("Select Crack Region")
        
        # 检查是否取消了选择
        if roi[2] == 0 or roi[3] == 0:
            print("⚠️ 区域选择已取消")
            return None
        
        x, y, w, h = roi
        print(f"✅ 选择的裂缝区域: ({x}, {y}, {w}, {h})")
        
        return [x, y, w, h]
    
    def visualize_measurement(self, image, measurement_result, tag_info):
        """
        可视化测量结果
        """
        # 创建可视化图像
        vis_image = image.copy()
        
        # 绘制AprilTag边界和ID
        if 'corners' in tag_info:
            corners = np.array(tag_info['corners'], dtype=np.int32)
            cv2.polylines(vis_image, [corners], True, (0, 255, 0), 3)
            
            # 绘制Tag ID
            center = np.mean(corners, axis=0).astype(int)
            cv2.putText(vis_image, f"Tag {tag_info['tag_id']}", 
                       (center[0], center[1] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # 绘制尺寸信息
            cv2.putText(vis_image, f"Tag Size: {measurement_result['tag_size_cm']}cm", 
                       (center[0], center[1] + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 绘制裂缝边界框
        bbox = measurement_result['crack_bbox']
        x, y, w, h = bbox
        cv2.rectangle(vis_image, (x, y), (x + w, y + h), (255, 0, 0), 2)
        
        # 添加测量结果文本
        result_text = [
            f"Max Width: {measurement_result['max_width_mm']:.2f}mm",
            f"Avg Width: {measurement_result['avg_width_mm']:.2f}mm",
            f"Points: {measurement_result['measurement_points']}",
            f"Pixel Ratio: {measurement_result['pixel_ratio_mm_per_px']:.4f}mm/px"
        ]
        
        text_y = y - 10 if y > 50 else y + h + 20
        for i, text in enumerate(result_text):
            cv2.putText(vis_image, text, (x, text_y + i * 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # 保存可视化结果
        output_dir = "results"
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, f"result_{measurement_result['image_file']}")
        cv2.imwrite(output_path, vis_image)
        
        print(f"💾 可视化结果已保存: {output_path}")
        
        # 显示图像（可选）
        cv2.namedWindow("Measurement Result", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Measurement Result", 800, 600)
        cv2.imshow("Measurement Result", vis_image)
        cv2.waitKey(2000)  # 显示2秒
        cv2.destroyAllWindows()
    
    def process_image_folder(self, image_folder, tag_size_cm=10):
        """
        处理整个图像文件夹
        
        参数:
        - image_folder: 图像文件夹路径
        - tag_size_cm: AprilTag的实际物理尺寸（厘米）
        """
        # 查找所有图像文件
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
        image_paths = []
        
        for extension in image_extensions:
            image_paths.extend(glob.glob(os.path.join(image_folder, extension)))
            image_paths.extend(glob.glob(os.path.join(image_folder, extension.upper())))
        
        if not image_paths:
            print(f"❌ 在文件夹 {image_folder} 中未找到图像文件")
            return
        
        print(f"📁 找到 {len(image_paths)} 张图像")
        
        # 处理每张图像
        successful_measurements = 0
        
        for image_path in image_paths:
            try:
                result = self.process_single_image(image_path, tag_size_cm, visualize=True)
                if result is not None:
                    self.measurement_results.append(result)
                    successful_measurements += 1
            except Exception as e:
                print(f"❌ 处理图像 {os.path.basename(image_path)} 时出错: {e}")
        
        print(f"\n🎯 处理完成: {successful_measurements}/{len(image_paths)} 张图像成功测量")
    
    def generate_report(self):
        """生成测量报告"""
        if not self.measurement_results:
            print("❌ 没有测量结果可生成报告")
            return
        
        # 创建结果目录
        os.makedirs("results", exist_ok=True)
        
        # 生成统计报告
        self.generate_statistical_report()
        
        # 生成可视化报告
        self.generate_visual_report()
        
        # 保存原始数据
        self.save_raw_data()
        
        print("📊 测量报告生成完成")
    
    def generate_statistical_report(self):
        """生成统计报告"""
        # 提取宽度数据
        max_widths = [result['max_width_mm'] for result in self.measurement_results]
        avg_widths = [result['avg_width_mm'] for result in self.measurement_results]
        
        # 计算统计指标
        stats_report = {
            'total_images': len(self.measurement_results),
            'max_width_stats': {
                'mean': float(np.mean(max_widths)),  # 添加 float() 转换
                'std': float(np.std(max_widths)),    # 添加 float() 转换
                'min': float(np.min(max_widths)),    # 添加 float() 转换
                'max': float(np.max(max_widths)),    # 添加 float() 转换
                'median': float(np.median(max_widths))  # 添加 float() 转换
            },
            'avg_width_stats': {
                'mean': float(np.mean(avg_widths)),  # 添加 float() 转换
                'std': float(np.std(avg_widths)),    # 添加 float() 转换
                'min': float(np.min(avg_widths)),    # 添加 float() 转换
                'max': float(np.max(avg_widths)),    # 添加 float() 转换
                'median': float(np.median(avg_widths))  # 添加 float() 转换
            },
            'pixel_ratio_stats': {
                'mean': float(np.mean([r['pixel_ratio_mm_per_px'] for r in self.measurement_results])),  # 添加 float() 转换
                'std': float(np.std([r['pixel_ratio_mm_per_px'] for r in self.measurement_results]))     # 添加 float() 转换
            },
            'measurement_consistency': {
                'correlation': float(np.corrcoef(max_widths, avg_widths)[0, 1]) if len(max_widths) > 1 else 0.0,  # 添加 float() 转换
                'cv_max_width': float((np.std(max_widths) / np.mean(max_widths)) * 100) if np.mean(max_widths) > 0 else 0.0,  # 添加 float() 转换
                'cv_avg_width': float((np.std(avg_widths) / np.mean(avg_widths)) * 100) if np.mean(avg_widths) > 0 else 0.0   # 添加 float() 转换
            }
        }
        
        # 保存统计报告
        with open('results/statistical_report.json', 'w', encoding='utf-8') as f:
            json.dump(stats_report, f, indent=2, ensure_ascii=False)
        
        # 打印统计摘要
        print("\n📈 统计摘要:")
        print(f"   处理图像数量: {stats_report['total_images']}")
        print(f"   最大宽度 - 平均值: {stats_report['max_width_stats']['mean']:.3f} ± {stats_report['max_width_stats']['std']:.3f} mm")
        print(f"   平均宽度 - 平均值: {stats_report['avg_width_stats']['mean']:.3f} ± {stats_report['avg_width_stats']['std']:.3f} mm")
        print(f"   像素比例 - 平均值: {stats_report['pixel_ratio_stats']['mean']:.6f} mm/px")
        print(f"   测量一致性相关系数: {stats_report['measurement_consistency']['correlation']:.3f}")
    

    def generate_visual_report(self):
        """生成可视化报告"""
        # 设置中文字体
        try:
            # 方法1: 使用系统自带的中文字体
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
            print("✅ 中文字体设置成功")
        except Exception as e:
            print(f"⚠️ 中文字体设置失败: {e}")
            print("将使用默认字体，中文可能显示为方块")
        
        if len(self.measurement_results) < 2:
            print("⚠️ 数据点不足，无法生成可视化报告")
            return
        
        # 提取数据
        image_names = [r['image_file'] for r in self.measurement_results]
        max_widths = [r['max_width_mm'] for r in self.measurement_results]
        avg_widths = [r['avg_width_mm'] for r in self.measurement_results]
        
        # 创建图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('裂缝宽度测量结果分析报告', fontsize=16, fontweight='bold')
        
        # 1. 宽度分布图
        x_pos = np.arange(len(image_names))
        width = 0.35
        
        ax1.bar(x_pos - width/2, max_widths, width, label='最大宽度', alpha=0.7, color='red')
        ax1.bar(x_pos + width/2, avg_widths, width, label='平均宽度', alpha=0.7, color='blue')
        ax1.set_xlabel('图像')
        ax1.set_ylabel('宽度 (mm)')
        ax1.set_title('各图像裂缝宽度测量结果')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels([name[:15] + '...' if len(name) > 15 else name for name in image_names], 
                           rotation=45, ha='right')
        
        # 2. 宽度分布直方图
        ax2.hist(max_widths, bins=10, alpha=0.7, color='red', edgecolor='black', label='最大宽度')
        ax2.hist(avg_widths, bins=10, alpha=0.7, color='blue', edgecolor='black', label='平均宽度')
        ax2.set_xlabel('宽度 (mm)')
        ax2.set_ylabel('频数')
        ax2.set_title('裂缝宽度分布')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 散点图：最大宽度 vs 平均宽度
        ax3.scatter(max_widths, avg_widths, alpha=0.7, s=60, color='green')
        
        # 添加趋势线
        if len(max_widths) > 1:
            z = np.polyfit(max_widths, avg_widths, 1)
            p = np.poly1d(z)
            ax3.plot(max_widths, p(max_widths), "r--", alpha=0.8, 
                    label=f'趋势线: y = {z[0]:.3f}x + {z[1]:.3f}')
        
        ax3.set_xlabel('最大宽度 (mm)')
        ax3.set_ylabel('平均宽度 (mm)')
        ax3.set_title('最大宽度 vs 平均宽度')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 箱线图
        width_data = [max_widths, avg_widths]
        ax4.boxplot(width_data, labels=['最大宽度', '平均宽度'])
        ax4.set_ylabel('宽度 (mm)')
        ax4.set_title('宽度测量值分布箱线图')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/visual_report.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_raw_data(self):
        """保存原始测量数据"""
        # 转换为DataFrame便于分析
        df_data = []
        for result in self.measurement_results:
            row = {
                'image_file': result['image_file'],
                'tag_id': int(result['tag_id']),  # 确保整数类型
                'tag_size_cm': float(result['tag_size_cm']),  # 转换为 float
                'pixel_ratio_mm_per_px': float(result['pixel_ratio_mm_per_px']),  # 转换为 float
                'max_width_mm': float(result['max_width_mm']),  # 转换为 float
                'avg_width_mm': float(result['avg_width_mm']),  # 转换为 float
                'measurement_points': int(result['measurement_points']),  # 确保整数类型
                'bbox_x': int(result['crack_bbox'][0]),  # 确保整数类型
                'bbox_y': int(result['crack_bbox'][1]),  # 确保整数类型
                'bbox_width': int(result['crack_bbox'][2]),  # 确保整数类型
                'bbox_height': int(result['crack_bbox'][3])   # 确保整数类型
            }
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        
        # 保存为CSV和Excel
        df.to_csv('results/measurement_data.csv', index=False, encoding='utf-8-sig')
        df.to_excel('results/measurement_data.xlsx', index=False)
        
        # 保存详细的JSON数据 - 需要递归转换所有NumPy类型
        detailed_results = self.convert_numpy_types(self.measurement_results)
        with open('results/detailed_measurement_data.json', 'w', encoding='utf-8') as f:
            json.dump(detailed_results, f, indent=2, ensure_ascii=False)
        
        print("💾 原始数据已保存:")
        print("   - results/measurement_data.csv")
        print("   - results/measurement_data.xlsx")
        print("   - results/detailed_measurement_data.json")

    def convert_numpy_types(self, obj):
        """
        递归转换所有NumPy数据类型为Python原生类型
        以便JSON序列化
        """
        if isinstance(obj, dict):
            return {key: self.convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self.convert_numpy_types(item) for item in obj]
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj

def main():
    """主测试函数"""
    print("🚀 开始基于AprilTag的裂缝物理宽度测量测试")
    print("=" * 60)
    
    # 初始化测量系统
    measurement_system = AprilTagCrackMeasurement(calibration_file='camera_calibration.json')
    
    # 处理图像文件夹
    image_folder = "images"  # 修改为你的图像文件夹路径
    tag_size_cm = 8         # 根据实际打印的AprilTag尺寸修改
    
    if os.path.exists(image_folder):
        measurement_system.process_image_folder(image_folder, tag_size_cm)
        
        # 生成报告
        if measurement_system.measurement_results:
            measurement_system.generate_report()
        else:
            print("❌ 没有成功的测量结果，无法生成报告")
    else:
        print(f"❌ 图像文件夹不存在: {image_folder}")
        print("请创建 'images' 文件夹并放入包含AprilTag的裂缝图像")

if __name__ == "__main__":
    main()
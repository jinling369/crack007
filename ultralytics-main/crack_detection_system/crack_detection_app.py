import sys
import cv2
import numpy as np
import json
import os
from datetime import datetime

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QLabel, QFileDialog, QSlider, QSpinBox, QGroupBox, QComboBox,
    QMessageBox, QProgressBar
)
from PyQt5.QtCore import QTimer, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont, QIcon

from ultralytics import YOLO
from crack_width_calculator import CrackWidthCalculator

# 修改导入语句
try:
    from manual_annotation import ManualAnnotationWidget
except ImportError as e:
    print(f"导入手动标注模块失败: {e}")
    ManualAnnotationWidget = None




class DetectionThread(QThread):
    """检测线程，避免界面卡顿"""
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    
    def __init__(self, model, frame, confidence):
        super().__init__()
        self.model = model
        self.frame = frame
        self.confidence = confidence
    
    def run(self):
        try:
            results = self.model(self.frame, conf=self.confidence)
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))

class CrackDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = None
        self.cap = None
        self.current_frame = None
        self.detection_results = []
        self.is_camera_running = False
        self.detection_thread = None
        self.manual_annotation_widget = None
        self.original_image = None
        self.current_image_path = None

        self.initUI()
        self.load_default_model()
        
    def initUI(self):
        """初始化用户界面"""
        self.setWindowTitle("demo")
        self.setGeometry(100, 100, 1400, 900)
        
        # 设置窗口图标
        self.setWindowIcon(QIcon("icon.jpg"))  # 可选
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # 左侧控制面板
        control_panel = self.create_control_panel()
        main_layout.addWidget(control_panel, 1)
        
        # 右侧显示区域
        display_panel = self.create_display_panel()
        main_layout.addWidget(display_panel, 2)
        
    def create_control_panel(self):
        """创建左侧控制面板"""
        panel = QGroupBox("控制面板")
        panel.setMaximumWidth(400)
        layout = QVBoxLayout()
        
        # 模型管理
        model_group = QGroupBox("模型管理")
        model_layout = QVBoxLayout()
        
        self.btn_load_model = QPushButton("加载YOLOv8模型")
        self.btn_load_model.clicked.connect(self.load_model_dialog)
        model_layout.addWidget(self.btn_load_model)
        
        self.model_status_label = QLabel("模型状态: 未加载")
        model_layout.addWidget(self.model_status_label)
        
        model_group.setLayout(model_layout)
        layout.addWidget(model_group)
        
        # 输入源选择
        input_group = QGroupBox("输入源")
        input_layout = QVBoxLayout()
        
        self.btn_load_image = QPushButton("加载图片")
        self.btn_load_image.clicked.connect(self.load_image)
        input_layout.addWidget(self.btn_load_image)
        
        self.btn_load_video = QPushButton("加载视频")
        self.btn_load_video.clicked.connect(self.load_video)
        input_layout.addWidget(self.btn_load_video)
        
        self.btn_camera = QPushButton("开启摄像头")
        self.btn_camera.clicked.connect(self.toggle_camera)
        input_layout.addWidget(self.btn_camera)
        
        input_group.setLayout(input_layout)
        layout.addWidget(input_group)
        
        # 检测参数
        param_group = QGroupBox("检测参数")
        param_layout = QVBoxLayout()
        
        # 置信度阈值
        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("置信度:"))
        self.slider_confidence = QSlider(Qt.Horizontal)
        self.slider_confidence.setRange(10, 90)
        self.slider_confidence.setValue(25)
        self.slider_confidence.valueChanged.connect(self.update_confidence)
        conf_layout.addWidget(self.slider_confidence)
        self.label_confidence = QLabel("0.25")
        conf_layout.addWidget(self.label_confidence)
        param_layout.addLayout(conf_layout)
        
        # 像素比例设置
        pixel_layout = QHBoxLayout()
        pixel_layout.addWidget(QLabel("像素比例 (mm/px):"))
        self.spin_pixel_ratio = QSpinBox()
        self.spin_pixel_ratio.setRange(1, 1000)
        self.spin_pixel_ratio.setValue(10)
        self.spin_pixel_ratio.setSuffix(" ×0.1")
        self.spin_pixel_ratio.valueChanged.connect(self.update_pixel_ratio)
        pixel_layout.addWidget(self.spin_pixel_ratio)
        param_layout.addLayout(pixel_layout)
        
        param_group.setLayout(param_layout)
        layout.addWidget(param_group)

        '''
        # 方法选择
        method_layout = QHBoxLayout()
        method_layout.addWidget(QLabel("计算方法:"))
        self.combo_method = QComboBox()
        self.combo_method.addItems(["组合方法", "内切圆法", "骨架法"])
        self.combo_method.currentTextChanged.connect(self.change_calculation_method)
        method_layout.addWidget(self.combo_method)
        param_layout.addLayout(method_layout)
        '''
        # 手动标注功能
        manual_group = QGroupBox("手动标注")
        manual_layout = QVBoxLayout()
        
        self.btn_manual_annotation = QPushButton("手动标注裂缝")
        self.btn_manual_annotation.clicked.connect(self.open_manual_annotation)
        manual_layout.addWidget(self.btn_manual_annotation)
        
        manual_group.setLayout(manual_layout)
        layout.addWidget(manual_group)

        # 结果操作
        result_group = QGroupBox("结果操作")
        result_layout = QVBoxLayout()
        
        self.btn_save_image = QPushButton("保存检测图片")
        self.btn_save_image.clicked.connect(self.save_result_image)
        result_layout.addWidget(self.btn_save_image)
        
        self.btn_export_data = QPushButton("导出检测数据")
        self.btn_export_data.clicked.connect(self.export_detection_data)
        result_layout.addWidget(self.btn_export_data)
        
        self.btn_clear_results = QPushButton("清空记录")
        self.btn_clear_results.clicked.connect(self.clear_results)
        result_layout.addWidget(self.btn_clear_results)
        
        result_group.setLayout(result_layout)
        layout.addWidget(result_group)
        
        # 检测信息
        info_group = QGroupBox("检测信息")
        info_layout = QVBoxLayout()
        
        self.label_detection_count = QLabel("检测到裂缝: 0个")
        info_layout.addWidget(self.label_detection_count)
        
        self.label_max_width = QLabel("最大裂缝宽度: 0.0 mm")
        info_layout.addWidget(self.label_max_width)
        
        self.label_avg_width = QLabel("平均裂缝宽度: 0.0 mm")
        info_layout.addWidget(self.label_avg_width)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        info_layout.addWidget(self.progress_bar)
        
        info_group.setLayout(info_layout)
        layout.addWidget(info_group)
        
        layout.addStretch()
        panel.setLayout(layout)
        return panel
    
    '''
    # 添加方法切换函数：
    def change_calculation_method(self, method_name):
        """切换计算方法"""
        method_map = {
            "组合方法": "combined",
            "内切圆法": "inscribed_circle", 
            "骨架法": "skeleton"
        }
        
        if hasattr(self, 'width_calculator'):
            self.width_calculator.set_method(method_map.get(method_name, "combined"))
            print(f"已切换到: {method_name}")
    '''
    # 添加手动标注相关方法：
    def open_manual_annotation(self):
        """打开手动标注窗口 - 调试版本"""
        print("=== 手动标注功能调试 ===")
        print(f"1. original_image 是否存在: {hasattr(self, 'original_image')}")
        print(f"2. original_image 值: {self.original_image}")
        print(f"3. current_image_path: {self.current_image_path}")
        
        # 检查是否有可用的图像
        if not hasattr(self, 'original_image') or self.original_image is None:
            if hasattr(self, 'current_image_path') and self.current_image_path:
                print("4. 尝试从 current_image_path 重新加载图像")
                try:
                    self.original_image = cv2.imread(self.current_image_path)
                    print(f"5. 重新加载结果: {self.original_image is not None}")
                except Exception as e:
                    print(f"6. 重新加载失败: {e}")
                    QMessageBox.warning(self, "警告", f"无法加载图像: {e}")
                    return
            else:
                print("7. 没有可用的图像路径")
                QMessageBox.warning(self, "警告", "请先加载图像!")
                return
        
        if self.original_image is None:
            print("8. original_image 仍然为 None")
            QMessageBox.warning(self, "警告", "无法加载图像!")
            return
        
        print(f"9. 图像形状: {self.original_image.shape}")
        
        # 创建手动标注窗口
        if self.manual_annotation_widget is None:
            print("10. 创建新的手动标注窗口")
            try:
                from manual_annotation import ManualAnnotationWidget
                self.manual_annotation_widget = ManualAnnotationWidget(self)
                print("11. 手动标注窗口创建成功")
                
                # 连接信号
                if hasattr(self.manual_annotation_widget, 'annotationAdded'):
                    self.manual_annotation_widget.annotationAdded.connect(self.on_manual_annotation_added)
                    print("12. 信号连接成功")
                else:
                    print("12. 警告: annotationAdded 信号不存在")
                    
            except Exception as e:
                print(f"13. 创建手动标注窗口失败: {e}")
                QMessageBox.critical(self, "错误", f"创建手动标注窗口失败: {e}")
                return
        else:
            print("10. 使用现有手动标注窗口")
        
        try:
            print("14. 设置图像到手动标注窗口")
            # 设置图像（转换为RGB格式）
            rgb_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
            self.manual_annotation_widget.set_image(rgb_image)
            print("15. 图像设置成功")
            
            # 设置像素比例
            if hasattr(self, 'width_calculator'):
                pixel_ratio = self.width_calculator.pixel_to_mm_ratio
                self.manual_annotation_widget.set_pixel_ratio(pixel_ratio)
                print(f"16. 像素比例设置: {pixel_ratio}")
            
            print("17. 显示手动标注窗口")
            self.manual_annotation_widget.show()
            self.manual_annotation_widget.raise_()  # 窗口置顶
            print("18. 手动标注窗口显示完成")
            
        except Exception as e:
            print(f"19. 打开手动标注窗口时出错: {e}")
            QMessageBox.critical(self, "错误", f"打开手动标注窗口时出错: {e}")

    def on_manual_annotation_added(self, annotation):
        """手动标注添加时的回调"""
        print(f"手动标注添加: {annotation}")


    def create_display_panel(self):
        """创建右侧显示面板"""
        panel = QGroupBox("检测结果显示")
        layout = QVBoxLayout()
        
        # 原图显示
        layout.addWidget(QLabel("原图:"))
        self.label_original = QLabel()
        self.label_original.setAlignment(Qt.AlignCenter)
        self.label_original.setStyleSheet("border: 2px solid gray; background-color: #f0f0f0;")
        self.label_original.setMinimumHeight(400)
        layout.addWidget(self.label_original)
        
        # 检测结果显示
        layout.addWidget(QLabel("检测结果:"))
        self.label_result = QLabel()
        self.label_result.setAlignment(Qt.AlignCenter)
        self.label_result.setStyleSheet("border: 2px solid gray; background-color: #f0f0f0;")
        self.label_result.setMinimumHeight(400)
        layout.addWidget(self.label_result)
        
        panel.setLayout(layout)
        return panel
        
    def load_default_model(self):
        """尝试加载默认模型"""
        try:
            # 尝试从常见路径加载模型
            possible_paths = [
                'models/best.pt',
                'best.pt'
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    self.model = YOLO(path)
                    self.width_calculator = CrackWidthCalculator(
                        self.spin_pixel_ratio.value() / 10.0
                    )
                    self.model_status_label.setText(f"模型状态: 已加载 ({path})")
                    print(f"模型加载成功: {path}")
                    return
            
            self.model_status_label.setText("模型状态: 未找到默认模型")
            print("未找到默认模型，请手动加载模型文件")
            
        except Exception as e:
            self.model_status_label.setText("模型状态: 加载失败")
            print(f"模型加载失败: {e}")
    
    def load_model_dialog(self):
        """通过对话框加载模型"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择YOLOv8模型文件", "", 
            "模型文件 (*.pt)"
        )
        
        if file_path:
            try:
                self.model = YOLO(file_path)
                self.width_calculator = CrackWidthCalculator(
                    self.spin_pixel_ratio.value() / 10.0
                )
                self.model_status_label.setText(f"模型状态: 已加载")
                QMessageBox.information(self, "成功", "模型加载成功!")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"模型加载失败: {e}")
    
    # 其他方法（load_image, process_image, toggle_camera等）与之前提供的代码相同
    # 由于篇幅限制，这里省略部分方法，你需要将上一个回答中的相关方法复制过来
    
    def load_image(self):
        """加载图片"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", 
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.tiff)"
        )
        
        if file_path:
            self.process_image(file_path)
    
    def process_image(self, image_path):
        """处理图片"""
        if self.model is None:
            QMessageBox.warning(self, "警告", "请先加载YOLOv8模型!")
            return
        
        try:
            self.current_image_path = image_path

            # 显示原图
            self.original_image = cv2.imread(image_path)
            if self.original_image is None:
                QMessageBox.critical(self, "错误", "无法读取图片文件!")
                return
                
            original_rgb = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
            self.display_image(original_rgb, self.label_original)
            
            # 显示处理中状态
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)  # 无限进度条
            
            # 在线程中执行检测
            self.detection_thread = DetectionThread(
                self.model, self.original_image, self.slider_confidence.value()/100.0
            )
            self.detection_thread.finished.connect(
                lambda results: self.on_detection_finished(results, self.original_image, image_path)
            )
            self.detection_thread.error.connect(self.on_detection_error)
            self.detection_thread.start()
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"处理图片时出错: {e}")
    
    def on_detection_finished(self, results, original_image, image_path):
        """检测完成回调"""
        self.progress_bar.setVisible(False)
        
        result = results[0]
        detected_image = result.plot()
        
        # 显示检测结果
        result_rgb = cv2.cvtColor(detected_image, cv2.COLOR_BGR2RGB)
        self.display_image(result_rgb, self.label_result)
        
        # 测量裂缝宽度
        self.measure_crack_widths(result, original_image, image_path)
        
        self.current_frame = detected_image
    
    def on_detection_error(self, error_msg):
        """检测错误回调"""
        self.progress_bar.setVisible(False)
        QMessageBox.critical(self, "检测错误", error_msg)
    
    '''
    def measure_crack_widths(self, result, original_image, source_path):
        """测量裂缝宽度"""
        if len(result.boxes) == 0:
            self.label_detection_count.setText("检测到裂缝: 0个")
            self.label_max_width.setText("最大裂缝宽度: 0.0 mm")
            self.label_avg_width.setText("平均裂缝宽度: 0.0 mm")
            return
        
        # 转换为二值图像进行宽度测量
        gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        max_width = 0
        total_width = 0
        width_count = 0
        
        for i, box in enumerate(result.boxes):
            # 获取边界框坐标
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            bbox = [int(x1), int(y1), int(x2-x1), int(y2-y1)]
            
            # 计算裂缝宽度
            max_w, avg_w = self.width_calculator.calculate_crack_width(binary, bbox)
            max_width = max(max_width, max_w)
            total_width += avg_w
            width_count += 1
            
        # 更新界面显示
        avg_width = total_width / width_count if width_count > 0 else 0
        
        self.label_detection_count.setText(f"检测到裂缝: {len(result.boxes)}个")
        self.label_max_width.setText(f"最大裂缝宽度: {max_width:.2f} mm")
        self.label_avg_width.setText(f"平均裂缝宽度: {avg_width:.2f} mm")
        
        # 记录检测结果
        self.detection_results.append({
            'timestamp': datetime.now().isoformat(),
            'source': source_path,
            'crack_count': len(result.boxes),
            'max_width': max_width,
            'avg_width': avg_width
        })
    '''

    # 在 CrackDetectionApp 类中修改 measure_crack_widths 方法：

    def measure_crack_widths(self, result, original_image, source_path):
        """改进的裂缝宽度测量方法"""
        if len(result.boxes) == 0:
            self.label_detection_count.setText("检测到裂缝: 0个")
            self.label_max_width.setText("最大裂缝宽度: 0.0 mm")
            self.label_avg_width.setText("平均裂缝宽度: 0.0 mm")
            self.label_confidence.setText("测量置信度: -")
            return
        
        # 转换为二值图像进行宽度测量
        gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        
        # 改进的二值化方法
        if len(np.unique(gray)) > 2:
            # 使用自适应阈值
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 11, 2
            )
        else:
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        max_width = 0
        total_width = 0
        width_count = 0
        all_widths = []
        
        for i, box in enumerate(result.boxes):
            # 获取边界框坐标
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            bbox = [int(x1), int(y1), int(x2-x1), int(y2-y1)]
            
            # 计算裂缝宽度 - 使用改进的方法
            max_w, avg_w, widths = self.width_calculator.calculate_crack_width(binary, bbox)
            
            if max_w > 0 and avg_w > 0:  # 有效的测量结果
                max_width = max(max_width, max_w)
                total_width += avg_w
                width_count += 1
                all_widths.extend(widths)
        
        # 计算总体统计
        if width_count > 0:
            avg_width = total_width / width_count
            measurement_confidence = min(1.0, len(all_widths) / 50)  # 基于数据点数量的置信度
            
            # 更新界面显示
            self.label_detection_count.setText(f"检测到裂缝: {len(result.boxes)}个")
            self.label_max_width.setText(f"最大裂缝宽度: {max_width:.2f} mm")
            self.label_avg_width.setText(f"平均裂缝宽度: {avg_width:.2f} mm")
            self.label_confidence.setText(f"测量置信度: {measurement_confidence:.1%}")
            
            # 记录检测结果
            self.detection_results.append({
                'timestamp': datetime.now().isoformat(),
                'source': source_path,
                'crack_count': len(result.boxes),
                'max_width': max_width,
                'avg_width': avg_width,
                'measurement_points': len(all_widths),
                'confidence': measurement_confidence
            })
        else:
            self.label_detection_count.setText("检测到裂缝: 0个")
            self.label_max_width.setText("最大裂缝宽度: 0.0 mm")
            self.label_avg_width.setText("平均裂缝宽度: 0.0 mm")
            self.label_confidence.setText("测量置信度: 0%")

    def display_image(self, image, label):
        """在QLabel中显示图像"""
        h, w, ch = image.shape
        bytes_per_line = ch * w
        qt_image = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(
            label.width(), label.height(), 
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        label.setPixmap(scaled_pixmap)
    
    def update_confidence(self, value):
        """更新置信度阈值"""
        confidence = value / 100.0
        self.label_confidence.setText(f"{confidence:.2f}")
    
    def update_pixel_ratio(self, value):
        """更新像素比例"""
        if hasattr(self, 'width_calculator'):
            self.width_calculator.pixel_to_mm_ratio = value / 10.0
    
    def clear_results(self):
        """清空检测结果"""
        self.detection_results.clear()
        self.label_detection_count.setText("检测到裂缝: 0个")
        self.label_max_width.setText("最大裂缝宽度: 0.0 mm")
        self.label_avg_width.setText("平均裂缝宽度: 0.0 mm")
        QMessageBox.information(self, "成功", "检测记录已清空!")
    
    # 视频和摄像头相关方法需要根据上一个回答补充完整
    # 包括：load_video, toggle_camera, process_video, save_result_image, export_detection_data等
    
    # 在CrackDetectionApp类中添加以下方法
    
    def load_video(self):
        """加载视频文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "", 
            "视频文件 (*.mp4 *.avi *.mov *.mkv)"
        )
        
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.timer = QTimer()
            self.timer.timeout.connect(self.process_video)
            self.timer.start(30)  # 30ms间隔
            
    def toggle_camera(self):
        """切换摄像头开关"""
        if hasattr(self, 'timer') and self.timer.isActive():
            self.timer.stop()
            if self.cap:
                self.cap.release()
            self.btn_camera.setText("开启摄像头")
        else:
            self.cap = cv2.VideoCapture(0)
            self.timer = QTimer()
            self.timer.timeout.connect(self.process_video)
            self.timer.start(30)
            self.btn_camera.setText("关闭摄像头")
            
    def process_video(self):
        """处理视频流"""
        if self.cap is None:
            return
            
        ret, frame = self.cap.read()
        if ret:
            # 显示原图
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.display_image(rgb_frame, self.label_original)
            
            # 处理帧
            processed_frame = self.process_video_frame(frame)
            self.current_frame = processed_frame
    
    def save_result_image(self):
        """保存检测结果图片"""
        if self.current_frame is not None:
            file_path, _ = QFileDialog.getSaveFileName(
                self, "保存检测结果", "",
                "图片文件 (*.png *.jpg *.bmp)"
            )
            
            if file_path:
                cv2.imwrite(file_path, self.current_frame)
                
    def export_detection_data(self):
        """导出检测数据（包含手动标注）"""
        all_results = self.detection_results.copy()
        
        # 添加手动标注结果
        if (self.manual_annotation_widget and 
            hasattr(self.manual_annotation_widget, 'annotations')):
            
            manual_annotations = self.manual_annotation_widget.get_annotations()
            for i, annotation in enumerate(manual_annotations):
                manual_result = {
                    'timestamp': datetime.now().isoformat(),
                    'source': 'manual_annotation',
                    'crack_count': 1,
                    'max_width': annotation.get('max_width', 0),
                    'avg_width': annotation.get('avg_width', 0),
                    'bbox': annotation['bbox'],
                    'type': 'manual'
                }
                all_results.append(manual_result)
        
        if not all_results:
            QMessageBox.warning(self, "警告", "没有可导出的数据!")
            return
            
        file_path, selected_filter = QFileDialog.getSaveFileName(
            self, "导出检测数据", "",
            "JSON文件 (*.json);;CSV文件 (*.csv);;Excel文件 (*.xlsx)"
        )
        
        if file_path:
            try:
                if file_path.endswith('.json') or selected_filter == "JSON文件 (*.json)":
                    with open(file_path, 'w', encoding='utf-8') as f:
                        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
                        
                elif file_path.endswith('.csv') or selected_filter == "CSV文件 (*.csv)":
                    import pandas as pd
                    df = pd.DataFrame(all_results)
                    df.to_csv(file_path, index=False, encoding='utf-8-sig')
                    
                elif file_path.endswith('.xlsx') or selected_filter == "Excel文件 (*.xlsx)":
                    import pandas as pd
                    df = pd.DataFrame(all_results)
                    df.to_excel(file_path, index=False)
                    
                QMessageBox.information(self, "成功", f"数据已导出到: {file_path}")
                
            except Exception as e:
                QMessageBox.critical(self, "错误", f"导出失败: {str(e)}")
    
    def update_confidence(self, value):
        """更新置信度阈值"""
        confidence = value / 100.0
        self.label_confidence.setText(f"{confidence:.2f}")
    
    def update_pixel_ratio(self, value):
        """更新像素比例"""
        if hasattr(self, 'width_calculator'):
            self.width_calculator.pixel_to_mm_ratio = value / 10.0

    def closeEvent(self, event):
        """关闭窗口事件"""
        if hasattr(self, 'cap') and self.cap:
            self.cap.release()
        if hasattr(self, 'timer') and self.timer:
            self.timer.stop()
        event.accept()
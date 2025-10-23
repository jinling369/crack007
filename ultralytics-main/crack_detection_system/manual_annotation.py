import cv2
import numpy as np
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QListWidget, QMessageBox, QInputDialog,
                             QApplication, QMainWindow)
from PyQt5.QtCore import Qt, pyqtSignal, QPoint
from PyQt5.QtGui import QPainter, QPen, QColor, QFont, QImage, QPixmap
import sys

class ManualAnnotationWindow(QMainWindow):
    """改为继承QMainWindow，确保窗口正确显示"""
    annotationAdded = pyqtSignal(dict)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.original_image = None
        self.display_image = None
        self.annotations = []
        self.current_annotation = None
        self.drawing = False
        self.start_point = QPoint()
        self.end_point = QPoint()
        self.selected_annotation_index = -1
        
        self.initUI()
        print("ManualAnnotationWindow 初始化完成")
    
    def initUI(self):
        """初始化UI"""
        self.setWindowTitle("手动裂缝标注")
        self.setGeometry(200, 200, 1000, 700)
        
        # 创建中央widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # 控制按钮
        control_layout = QHBoxLayout()
        
        self.btn_start_annotate = QPushButton("开始标注")
        self.btn_start_annotate.clicked.connect(self.start_annotation_mode)
        control_layout.addWidget(self.btn_start_annotate)
        
        self.btn_clear_all = QPushButton("清空标注")
        self.btn_clear_all.clicked.connect(self.clear_annotations)
        control_layout.addWidget(self.btn_clear_all)
        
        self.btn_calculate_width = QPushButton("计算宽度")
        self.btn_calculate_width.clicked.connect(self.calculate_selected_width)
        control_layout.addWidget(self.btn_calculate_width)
        
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.close)
        control_layout.addWidget(self.btn_close)
        
        control_layout.addStretch()
        layout.addLayout(control_layout)
        
        # 图像显示区域
        image_layout = QHBoxLayout()
        
        self.label_image = QLabel()
        self.label_image.setAlignment(Qt.AlignCenter)
        self.label_image.setStyleSheet("border: 2px solid gray; background-color: #f0f0f0;")
        self.label_image.setMinimumSize(600, 400)
        self.label_image.mousePressEvent = self.mouse_press_event
        self.label_image.mouseMoveEvent = self.mouse_move_event
        self.label_image.mouseReleaseEvent = self.mouse_release_event
        
        # 添加提示文本
        self.label_instruction = QLabel("提示: 点击'开始标注'后，在图像上拖动鼠标绘制矩形框")
        self.label_instruction.setStyleSheet("color: blue; font-weight: bold;")
        
        image_layout.addWidget(self.label_image)
        
        # 右侧面板
        right_panel = QVBoxLayout()
        
        # 标注列表
        right_panel.addWidget(QLabel("标注列表:"))
        self.list_annotations = QListWidget()
        self.list_annotations.itemSelectionChanged.connect(self.on_annotation_selected)
        right_panel.addWidget(self.list_annotations)
        
        # 标注信息
        right_panel.addWidget(QLabel("标注详情:"))
        self.label_annotation_info = QLabel("暂无选中标注")
        self.label_annotation_info.setStyleSheet("border: 1px solid gray; padding: 5px; background-color: #f8f8f8;")
        self.label_annotation_info.setWordWrap(True)
        right_panel.addWidget(self.label_annotation_info)
        
        right_panel.addStretch()
        image_layout.addLayout(right_panel)
        
        layout.addWidget(self.label_instruction)
        layout.addLayout(image_layout)
    
    def set_image(self, image):
        """设置要标注的图像"""
        print(f"设置图像: {image is not None}, 形状: {image.shape if image is not None else 'None'}")
        if image is None:
            self.label_image.setText("无图像")
            return
            
        self.original_image = image.copy()
        self.display_image = image.copy()
        self.annotations.clear()
        self.list_annotations.clear()
        self.update_display()
    
    def update_display(self):
        """更新图像显示"""
        if self.display_image is None:
            self.label_image.setText("无图像")
            return
            
        try:
            # 绘制所有标注
            display_copy = self.display_image.copy()
            
            for i, annotation in enumerate(self.annotations):
                color = (0, 255, 0) if i == self.selected_annotation_index else (255, 0, 0)
                x, y, w, h = annotation['bbox']
                
                # 绘制矩形
                cv2.rectangle(display_copy, (x, y), (x+w, y+h), color, 2)
                
                # 绘制标注ID和宽度
                label = f"{i+1}: {annotation.get('max_width', 0):.2f}mm"
                cv2.putText(display_copy, label, (x, max(y-10, 15)), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # 绘制当前正在绘制的标注
            if self.drawing and not self.start_point.isNull() and not self.end_point.isNull():
                x1, y1 = self.start_point.x(), self.start_point.y()
                x2, y2 = self.end_point.x(), self.end_point.y()
                cv2.rectangle(display_copy, (x1, y1), (x2, y2), (0, 255, 255), 2)
            
            # 转换为QPixmap并显示
            height, width = display_copy.shape[:2]
            bytes_per_line = 3 * width
            
            # 确保图像数据是连续的
            if not display_copy.flags['C_CONTIGUOUS']:
                display_copy = np.ascontiguousarray(display_copy)
                
            q_img = QImage(display_copy.data, width, height, bytes_per_line, QImage.Format_RGB888)
            
            if q_img.isNull():
                print("QImage创建失败")
                return
                
            pixmap = QPixmap.fromImage(q_img)
            
            if pixmap.isNull():
                print("QPixmap创建失败")
                return
                
            # 缩放显示
            scaled_pixmap = pixmap.scaled(
                self.label_image.width(), 
                self.label_image.height(),
                Qt.KeepAspectRatio, 
                Qt.SmoothTransformation
            )
            self.label_image.setPixmap(scaled_pixmap)
            print("图像显示更新完成")
            
        except Exception as e:
            print(f"更新显示时出错: {e}")
            self.label_image.setText(f"显示错误: {e}")
    
    def start_annotation_mode(self):
        """进入标注模式"""
        if self.original_image is None:
            QMessageBox.warning(self, "警告", "请先加载图像!")
            return
        
        self.btn_start_annotate.setText("标注模式中...")
        self.btn_start_annotate.setStyleSheet("background-color: #90EE90; color: black;")
        self.label_instruction.setText("提示: 标注模式已激活，请在图像上拖动鼠标绘制矩形框")
        print("进入标注模式")
    
    def mouse_press_event(self, event):
        """鼠标按下事件"""
        print(f"鼠标按下: {event.button()}, 标注模式: {self.btn_start_annotate.text()}")
        
        if (event.button() == Qt.LeftButton and 
            self.btn_start_annotate.text() == "标注模式中..."):
            
            # 获取label中的图像显示信息
            pixmap = self.label_image.pixmap()
            if pixmap is None:
                print("没有pixmap")
                return
                
            # 计算图像在label中的实际显示位置和缩放比例
            label_width = self.label_image.width()
            label_height = self.label_image.height()
            pixmap_width = pixmap.width()
            pixmap_height = pixmap.height()
            
            # 计算偏移量（图像在label中居中显示）
            x_offset = (label_width - pixmap_width) // 2
            y_offset = (label_height - pixmap_height) // 2
            
            # 转换为图像坐标
            img_x = event.x() - x_offset
            img_y = event.y() - y_offset
            
            print(f"转换前坐标: ({event.x()}, {event.y()})")
            print(f"转换后坐标: ({img_x}, {img_y})")
            print(f"图像显示范围: {pixmap_width}x{pixmap_height}, 偏移: ({x_offset}, {y_offset})")
            
            # 检查是否在图像范围内
            if (0 <= img_x < pixmap_width and 
                0 <= img_y < pixmap_height):
                
                # 转换为原始图像坐标
                scale_x = self.original_image.shape[1] / pixmap_width
                scale_y = self.original_image.shape[0] / pixmap_height
                
                original_x = int(img_x * scale_x)
                original_y = int(img_y * scale_y)
                
                print(f"原始图像坐标: ({original_x}, {original_y})")
                
                self.start_point = QPoint(original_x, original_y)
                self.end_point = self.start_point
                self.drawing = True
                print("开始绘制")
            else:
                print("点击位置不在图像范围内")
    
    def mouse_move_event(self, event):
        """鼠标移动事件"""
        if self.drawing:
            pixmap = self.label_image.pixmap()
            if pixmap is None:
                return
                
            label_width = self.label_image.width()
            label_height = self.label_image.height()
            pixmap_width = pixmap.width()
            pixmap_height = pixmap.height()
            
            x_offset = (label_width - pixmap_width) // 2
            y_offset = (label_height - pixmap_height) // 2
            
            img_x = event.x() - x_offset
            img_y = event.y() - y_offset
            
            if (0 <= img_x < pixmap_width and 
                0 <= img_y < pixmap_height):
                
                scale_x = self.original_image.shape[1] / pixmap_width
                scale_y = self.original_image.shape[0] / pixmap_height
                
                original_x = int(img_x * scale_x)
                original_y = int(img_y * scale_y)
                
                self.end_point = QPoint(original_x, original_y)
                self.update_display()
    
    def mouse_release_event(self, event):
        """鼠标释放事件"""
        print(f"鼠标释放: {event.button()}, 绘制中: {self.drawing}")
        
        if self.drawing and event.button() == Qt.LeftButton:
            self.drawing = False
            
            # 确保矩形有效
            x1, y1 = self.start_point.x(), self.start_point.y()
            x2, y2 = self.end_point.x(), self.end_point.y()
            
            # 标准化矩形坐标
            x = min(x1, x2)
            y = min(y1, y2)
            w = abs(x2 - x1)
            h = abs(y2 - y1)
            
            print(f"绘制的矩形: ({x}, {y}, {w}, {h})")
            
            # 过滤太小的矩形
            if w >= 10 and h >= 10:
                annotation = {
                    'bbox': [x, y, w, h],
                    'type': 'manual',
                    'max_width': 0.0,
                    'avg_width': 0.0,
                    'widths': []
                }
                
                self.annotations.append(annotation)
                self.update_annotation_list()
                # 选中新添加的标注
                new_index = len(self.annotations) - 1
                self.select_annotation(new_index)

                self.annotationAdded.emit(annotation)
                print(f"标注添加成功: {annotation}")
                
                # 退出标注模式
                self.btn_start_annotate.setText("开始标注")
                self.btn_start_annotate.setStyleSheet("")
                self.label_instruction.setText("提示: 标注已完成，可选择标注并计算宽度")
            else:
                print("矩形太小，忽略")
                QMessageBox.warning(self, "警告", "绘制的矩形太小，请绘制更大的区域!")
            
            # 重置绘制状态
            self.start_point = QPoint()
            self.end_point = QPoint()
            self.update_display()
    
    def update_annotation_list(self):
        """更新标注列表"""
        self.list_annotations.clear()
        for i, annotation in enumerate(self.annotations):
            max_width = annotation.get('max_width', 0)
            status = "已计算" if max_width > 0 else "未计算"
            item_text = f"标注 {i+1}: {max_width:.2f}mm [{status}]"
            self.list_annotations.addItem(item_text)
        print(f"标注列表更新，共 {len(self.annotations)} 个标注")
    
    def select_annotation(self, index):
        """选中指定索引的标注"""
        if 0 <= index < len(self.annotations):
            # 设置列表的当前选中项
            self.list_annotations.setCurrentRow(index)
            self.selected_annotation_index = index
            self.on_annotation_selected()

    def on_annotation_selected(self):
        """标注项被选中"""
        selected_items = self.list_annotations.selectedItems()
        if not selected_items:
            self.selected_annotation_index = -1
            self.label_annotation_info.setText("暂无选中标注")
            return
        
        index = self.list_annotations.row(selected_items[0])
        self.selected_annotation_index = index
        
        annotation = self.annotations[index]
        info_text = (f"标注 {index+1}:\n"
                    f"位置: ({annotation['bbox'][0]}, {annotation['bbox'][1]})\n"
                    f"尺寸: {annotation['bbox'][2]}×{annotation['bbox'][3]} px\n"
                    f"最大宽度: {annotation.get('max_width', 0):.2f} mm\n"
                    f"平均宽度: {annotation.get('avg_width', 0):.2f} mm\n"
                    f"数据点: {len(annotation.get('widths', []))} 个")
        
        self.label_annotation_info.setText(info_text)
        self.update_display()
        print(f"选中标注 {index+1}")
    
    def calculate_selected_width(self):
        """计算选中标注的裂缝宽度"""
        if self.selected_annotation_index < 0:
            QMessageBox.warning(self, "警告", "请先选择一个标注!")
            return
        
        if self.original_image is None:
            QMessageBox.warning(self, "警告", "没有可用的图像!")
            return
        
        annotation = self.annotations[self.selected_annotation_index]
        print(f"计算标注 {self.selected_annotation_index + 1} 的宽度")
        
        try:
            # 转换为灰度图像
            gray = cv2.cvtColor(self.original_image, cv2.COLOR_RGB2GRAY)
            
            # 使用自适应阈值
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 11, 2
            )
            
            # 获取像素比例（从父窗口）
            pixel_ratio = 0.1
            if self.parent and hasattr(self.parent, 'width_calculator'):
                pixel_ratio = self.parent.width_calculator.pixel_to_mm_ratio
            
            print(f"使用像素比例: {pixel_ratio}")
            
            # 计算裂缝宽度
            from crack_width_calculator import CrackWidthCalculator
            calculator = CrackWidthCalculator(pixel_ratio)
            max_width, avg_width, widths = calculator.calculate_crack_width(
                binary, annotation['bbox']
            )
            
            print(f"计算结果: 最大宽度={max_width:.2f}mm, 平均宽度={avg_width:.2f}mm, 数据点={len(widths)}")
            
            # 更新标注信息
            annotation['max_width'] = max_width
            annotation['avg_width'] = avg_width
            annotation['widths'] = widths
            
            # 更新显示
            self.update_annotation_list()
            self.on_annotation_selected()  # 刷新信息显示
            
            QMessageBox.information(self, "完成", 
                                   f"裂缝宽度计算完成!\n最大宽度: {max_width:.2f} mm\n平均宽度: {avg_width:.2f} mm\n数据点: {len(widths)} 个")
            
        except Exception as e:
            error_msg = f"计算宽度时出错: {e}"
            print(error_msg)
            QMessageBox.critical(self, "错误", error_msg)
    
    def clear_annotations(self):
        """清空所有标注"""
        if self.annotations:
            reply = QMessageBox.question(self, "确认", "确定要清空所有标注吗?",
                                        QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.Yes:
                self.annotations.clear()
                self.list_annotations.clear()
                self.selected_annotation_index = -1
                self.label_annotation_info.setText("暂无选中标注")
                self.update_display()
                print("所有标注已清空")
    
    def get_annotations(self):
        """获取所有标注"""
        return self.annotations
    
    def set_pixel_ratio(self, ratio):
        """设置像素比例"""
        print(f"设置像素比例: {ratio}")
        # 可以在这里保存像素比例，如果需要的话

# 为了兼容性，保留原来的类名
ManualAnnotationWidget = ManualAnnotationWindow
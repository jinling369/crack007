import sys
import os
from PyQt5.QtWidgets import QApplication
from crack_detection_app import CrackDetectionApp

def main():
    # 创建应用
    app = QApplication(sys.argv)
    
    # 设置应用样式
    app.setStyle('Fusion')
    
    # 创建并显示主窗口
    window = CrackDetectionApp()
    window.show()
    
    # 运行应用
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
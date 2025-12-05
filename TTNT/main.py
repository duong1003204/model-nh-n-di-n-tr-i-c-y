import sys
import cv2
from ultralytics import YOLO
from PyQt5 import uic
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
import os 

class MainApp(QMainWindow):
    def __init__(self):
        super().__init__()

        try:
            uic.loadUi("giaodien.ui", self)
        except:
            print("không tìm thấy file giao diện giaodien.ui")
            sys.exit(1)

        self.btn_upanhvideo.clicked.connect(self.upanhvideo)
        self.btn_kiemtra.clicked.connect(self.docanh)
        self.btn_start.clicked.connect(self.bat_camera)
        self.btn_stop.clicked.connect(self.tat_camera)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.hien_thi_kq_camera)

        self.duongdan = ""
        self.cap = None
        self.camera_dang_mo = False


        model_path = r"C:\Users\duong\OneDrive\Desktop\XLA\TRAIN AI BTL\TTNT\runs\runs\train\traicay_yolo11\weights\best.pt"
        
        if not os.path.exists(model_path):
             QMessageBox.critical(self, "ố nô", f"Không tìm thấy file model tại:\n{model_path}\n")

        self.model = YOLO(model_path)


    def upanhvideo(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Chọn ảnh hoặc video", "",
            "File hỗ trợ (*.png *.jpg *.jpeg *.mp4 *.avi)"
        )

        if not file_path:
            return

        self.duongdan = file_path
        pix = QPixmap(file_path)
        self.lbl_viewmanhhinh.setPixmap(pix.scaled(self.lbl_viewmanhhinh.size(), Qt.KeepAspectRatio))
        self.list_log_2.clear()
        self.btn_kiemtra.setEnabled(True)


    def docanh(self):
        img = cv2.imread(self.duongdan)
        if img is None:
            self.list_log_2.addItem("Không thể đọc ảnh từ file đã chọn")
            return

        self.list_log_2.clear()
        
        a = self.model.predict(img, conf=0.7)
        
        kq = img.copy() 
        dem = 0

        for r in a:

            kq = r.plot(line_width=2, font_size=1.0) 
            
            dem = len(r.boxes) 
            for box in r.boxes:
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                name = self.model.names[cls]
                self.list_log_2.addItem(f"Phát hiện: {name}  Độ tin cậy: {conf:.2f}")

        self.hien_thi_kq(kq, self.lbl_viewmanhhinh)
        self.list_log_2.addItem(f"Tổng : {dem}")


    def hien_thi_kq(self, img, label):
        if img is None:
            return
        img = cv2.resize(img, (label.width(), label.height()))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qimg = QImage(img.data, label.width(), label.height(), img.strides[0], QImage.Format_RGB888)
        label.setPixmap(QPixmap.fromImage(qimg))


    def bat_camera(self):
        if self.camera_dang_mo:
            return

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "Thông báo", "Không thể mở camera!")
            return

        self.timer.start(30) 
        self.camera_dang_mo = True
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)


    def tat_camera(self):
        if not self.camera_dang_mo:
            return

        self.timer.stop()
        if self.cap:
            self.cap.release()

        self.cap = None
        self.camera_dang_mo = False

        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_camera.clear()

        self.lbl_tongtao.setText("0")
        self.lbl_tongcam.setText("0")
        self.lbl_tongxoai.setText("0")


    def hien_thi_kq_camera(self):
        if not (self.cap and self.cap.isOpened()):
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        dem_tao = dem_cam = dem_xoai = 0
        
        a = self.model.predict(frame, verbose=False, conf=0.7)

        for r in a:
            for box in r.boxes:
                name = self.model.names[int(box.cls[0])].lower()
                if "apple" in name:
                    dem_tao += 1
                elif "orange" in name:
                    dem_cam += 1
                elif "mango" in name:
                    dem_xoai += 1


            frame = r.plot(line_width=2, font_size=1.0)

        self.lbl_tongtao.setText(str(dem_tao))
        self.lbl_tongcam.setText(str(dem_cam))
        self.lbl_tongxoai.setText(str(dem_xoai))
        self.hien_thi_kq(frame, self.lbl_camera)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    ui = MainApp()
    ui.show()
    sys.exit(app.exec_())
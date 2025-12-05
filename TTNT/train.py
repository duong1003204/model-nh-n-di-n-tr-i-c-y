from ultralytics import YOLO
import os

def main():

    model_name = "yolo11n.pt"
    
    print(f" {model_name}")
    model = YOLO(model_name)


    yaml_path = r"C:\Users\duong\OneDrive\Desktop\XLA\TRAIN AI BTL\TTNT\data.yaml" # lấy đường dẫn của file data.yaml gán vào dây 
    
    if not os.path.exists(yaml_path):
        print(f" Không tìm thấy file data tại: {yaml_path}")
        return

    print(" bắt đầu train ")


    models = model.train(
        data=yaml_path, 
        epochs=30,        # số epoch để train
        imgsz=640,         # kích thước ảnh đầu vào
        batch=4,          # kích thước batch
        workers=0,        # số lượng worker
        lr0=0.01,         # learning rate ban đầu
        patience=20,      # số epoch để dừng sớm
        optimizer="auto",   # bộ tối ưu hóa
        device="cpu",    # thiết bị để train
        project="runs/train", # thư mục lưu kết quả train
        name="traicay_yolo11", # tên experiment
        pretrained=True,  # sử dụng trọng số đã được huấn luyện trước
        exist_ok=True,   # ghi đè lên thư mục nếu đã tồn tại
        plots=True        # hiển thị đồ thị trong quá trình train
    )

    print(" Kết quả lưu tại thư mục 'runs/train/traicay_yolo11'")

if __name__ == "__main__":
    main()
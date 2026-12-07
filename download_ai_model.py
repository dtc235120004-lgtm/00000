"""Download one fixed YOLOv8n ONNX checkpoint with verified SHA256."""
from vision_ai import MODEL_PATH, MODEL_URL, download_model

if __name__ == '__main__':
    print('Đang tải YOLOv8n ONNX (~12.8 MB) từ Hugging Face:')
    print(MODEL_URL)
    try:
        location = download_model()
    except Exception as exc:
        print('LỖI TẢI MODEL:', exc)
        print('Có thể tải thủ công từ URL trên và lưu tại:', MODEL_PATH)
        raise SystemExit(1)
    print('ĐÃ CÀI AI MODEL VÀ XÁC THỰC SHA256:', location)

from ultralytics import YOLO
import multiprocessing

# ▼▼▼ 이 줄이 없으면 윈도우에서 100% 에러납니다. ▼▼▼
if __name__ == '__main__':
    multiprocessing.freeze_support() # (선택 사항이지만 안전을 위해 추가)

    # 모델 로드
    model = YOLO('yolov8n.pt')

    # 학습 시작 (모든 코드가 if문 안으로 들어와야 함/들여쓰기 주의)
    results = model.train(
        data='C:/Users/haeyu/OneDrive/바탕 화면/YOLO_Combined/data.yaml',
        epochs=100,
        patience=50,
        imgsz=640,
        batch=16,
        scale=0.9,      # 큰 신호등 잡는 설정
        device=0,
        workers=0       # ★★★ 에러 방지를 위해 0으로 변경하세요 (속도 차이 크지 않음)
    )
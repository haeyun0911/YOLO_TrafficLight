import os
import shutil

print("라벨 병합 스크립트 시작...")

# --- ⚠️ 1. 사용자 설정: 모든 경로를 본인 환경에 맞게 수정하세요 ---

# 기존 '표지판' 라벨 원본 경로
ORIG_SIGNS_LABELS_TRAIN = r"C:\Users\haeyu\OneDrive\바탕 화면\YOLO_TrafficLight\Filtered_Dataset\train\labels"
ORIG_SIGNS_LABELS_VAL = r"C:\Users\haeyu\OneDrive\바탕 화면\YOLO_TrafficLight\Filtered_Dataset\valid\labels"

# 기존 '신호등' 라벨 원본 경로
ORIG_LIGHTS_LABELS_TRAIN = r"C:\Users\haeyu\OneDrive\바탕 화면\YOLO_TrafficLight\small_dataset\train\labels"
ORIG_LIGHTS_LABELS_VAL = r"C:\Users\haeyu\OneDrive\바탕 화면\YOLO_TrafficLight\small_dataset\val\labels"

# 3단계에서 생성된 '의사 라벨' 경로
PSEUDO_LABELS_TRAIN = r"./pseudo_labels/train/labels"
PSEUDO_LABELS_VAL = r"./pseudo_labels/val/labels"

# 2단계에서 생성한 '통합 이미지' 경로
COMBINED_IMAGES_TRAIN = r"./train/images"
COMBINED_IMAGES_VAL = r"./val/images"

# 최종 라벨을 저장할 경로 (자동 생성)
FINAL_LABELS_TRAIN = r"./train/labels"
FINAL_LABELS_VAL = r"./val/labels"

# --- 2. '마스터 ID' 변환 매핑 정의 (master_data.yaml과 동일해야 함) ---

# COCO ID -> 마스터 ID
# (person:0 -> 0), (car:2 -> 1), (truck:7 -> 2), (bus:5 -> 3)
COCO_TO_MASTER_MAP = {
    0: 0,  # person
    2: 1,  # car
    7: 2,  # truck
    5: 3,  # bus
}

# 신호등 ID -> 마스터 ID
# (red:0 -> 4), (green:1 -> 5), (yellow:2 -> 6)
LIGHTS_TO_MASTER_MAP = {
    0: 4,  # red
    1: 5,  # green
    2: 6,  # yellow
}

# 표지판 ID -> 마스터 ID
# (mand_right:0 -> 7), (forb_speed_over_10:1 -> 8), ... (12 -> 19)
SIGNS_TO_MASTER_MAP = {i: i + 7 for i in range(13)}


# --- 3. 라벨 병합 및 재조정 함수 ---

def process_labels(image_dir, final_label_dir, pseudo_label_dir, signs_label_dir, lights_label_dir):
    """
    모든 라벨 소스를 취합하여 'final_label_dir'에 최종 라벨 파일을 생성합니다.
    """
    if os.path.exists(final_label_dir):
        shutil.rmtree(final_label_dir)  # 기존 폴더가 있다면 초기화
    os.makedirs(final_label_dir)

    image_files = os.listdir(image_dir)
    total_files = len(image_files)
    processed_count = 0

    for filename in image_files:
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        base_name = os.path.splitext(filename)[0]
        final_label_path = os.path.join(final_label_dir, base_name + ".txt")
        final_labels = []

        # 1. 의사 라벨 (Pseudo-labels) 처리
        try:
            pseudo_path = os.path.join(pseudo_label_dir, base_name + ".txt")
            with open(pseudo_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    old_id = int(parts[0])
                    if old_id in COCO_TO_MASTER_MAP:
                        new_id = COCO_TO_MASTER_MAP[old_id]
                        final_labels.append(f"{new_id} {' '.join(parts[1:])}")
        except FileNotFoundError:
            pass  # 해당 이미지에 의사 라벨이 없는 경우

        # 2. 표지판 라벨 (Signs) 처리
        try:
            signs_path = os.path.join(signs_label_dir, base_name + ".txt")
            with open(signs_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    old_id = int(parts[0])
                    if old_id in SIGNS_TO_MASTER_MAP:
                        new_id = SIGNS_TO_MASTER_MAP[old_id]
                        final_labels.append(f"{new_id} {' '.join(parts[1:])}")
        except FileNotFoundError:
            pass  # 해당 이미지에 표지판 라벨이 없는 경우

        # 3. 신호등 라벨 (Lights) 처리
        try:
            lights_path = os.path.join(lights_label_dir, base_name + ".txt")
            with open(lights_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    old_id = int(parts[0])
                    if old_id in LIGHTS_TO_MASTER_MAP:
                        new_id = LIGHTS_TO_MASTER_MAP[old_id]
                        final_labels.append(f"{new_id} {' '.join(parts[1:])}")
        except FileNotFoundError:
            pass  # 해당 이미지에 신호등 라벨이 없는 경우

        # 4. 최종 라벨 파일 저장
        if final_labels:
            with open(final_label_path, 'w') as f:
                f.write("\n".join(final_labels))
        
        processed_count += 1
        if processed_count % 100 == 0:
            print(f"  ... {processed_count} / {total_files} 파일 처리 중")

    print(f"총 {total_files}개 이미지의 라벨 병합 완료! -> {final_label_dir}")


# --- 4. 스크립트 실행 ---

# Train 데이터셋 처리
print("Train 데이터셋 처리 시작...")
process_labels(
    image_dir=COMBINED_IMAGES_TRAIN,
    final_label_dir=FINAL_LABELS_TRAIN,
    pseudo_label_dir=PSEUDO_LABELS_TRAIN,
    signs_label_dir=ORIG_SIGNS_LABELS_TRAIN,
    lights_label_dir=ORIG_LIGHTS_LABELS_TRAIN
)

# Val 데이터셋 처리
print("\nValidation 데이터셋 처리 시작...")
process_labels(
    image_dir=COMBINED_IMAGES_VAL,
    final_label_dir=FINAL_LABELS_VAL,
    pseudo_label_dir=PSEUDO_LABELS_VAL,
    signs_label_dir=ORIG_SIGNS_LABELS_VAL,
    lights_label_dir=ORIG_LIGHTS_LABELS_VAL
)

print("\n모든 작업이 완료되었습니다.")
import os
import json
import shutil
import random
from glob import glob
from tqdm import tqdm  # 진행바 (없으면 pip install tqdm)

# ================= [사용자 설정 구간] =================
# 1. AI Hub 원본 데이터 최상위 경로 (이 안에 복잡하게 들어있어도 됨)
SOURCE_ROOT = 'C:/Users/haeyu/Downloads/180.자율주행차의 다양한 주행환경에서의 신호등 신호정보 인지 영상 데이터/01-1.정식개방데이터/Validation'

# 2. 최종 데이터셋이 저장될 경로 (자동 생성됨)
DEST_ROOT = 'C:/Users/haeyu/OneDrive/바탕 화면/YOLO_Combined/yolo_dataset'

# 3. 분할 비율 (학습용 비율 0.9 = 90%)
TRAIN_RATIO = 0.9

# 4. 클래스 매핑 (JSON의 'attribute' -> 'signal' 값 기준)
COLOR_MAP = {
    "red": 0,
    "green": 1,
    "yellow": 2
}
# ====================================================

def create_folders():
    """YOLO 학습을 위한 폴더 구조 생성"""
    for split in ['train', 'val']:
        os.makedirs(os.path.join(DEST_ROOT, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(DEST_ROOT, split, 'labels'), exist_ok=True)

def convert_bbox(img_w, img_h, x1, y1, x2, y2):
    """AI Hub 좌표 -> YOLO 정규화 좌표 변환"""
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    
    # 정규화
    return center_x / img_w, center_y / img_h, w / img_w, h / img_h

def process_file(json_path, split_type):
    """JSON을 읽어 변환하고, 이미지와 함께 split_type 폴더로 복사"""
    try:
        # 1. JSON 읽기
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # 2. 이미지 경로 찾기 (같은 폴더 내 같은 이름의 jpg/png 등)
        base_name = os.path.splitext(os.path.basename(json_path))[0]
        parent_dir = os.path.dirname(json_path)
        
        image_path = None
        img_ext = None
        for ext in ['.jpg', '.png', '.jpeg', '.JPG']:
            temp_path = os.path.join(parent_dir, base_name + ext)
            if os.path.exists(temp_path):
                image_path = temp_path
                img_ext = ext
                break
        
        if image_path is None:
            return False # 이미지가 없으면 건너뜀

        # 3. 라벨 변환 (YOLO 포맷)
        img_w = data['image_size'][0]
        img_h = data['image_size'][1]
        yolo_lines = []
        
        objects = data.get('objects', [])
        for obj in objects:
            if obj.get('class_name') == 'vehicular_signal':
                signal_color = obj.get('attribute', {}).get('signal')
                
                if signal_color in COLOR_MAP:
                    class_id = COLOR_MAP[signal_color]
                    
                    # 좌표 추출 (2중 리스트 구조 대응)
                    raw_data = obj.get('data', [])
                    x1, y1 = raw_data[0]
                    x2, y2 = raw_data[1]
                    
                    cx, cy, w, h = convert_bbox(img_w, img_h, x1, y1, x2, y2)
                    yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        # 변환된 정보가 없으면(신호등이 없거나 원하는 색이 아니면) 저장 안 함
        if not yolo_lines:
            return False

        # 4. 파일 저장 및 복사
        # (1) txt 파일 저장
        txt_filename = base_name + '.txt'
        txt_dest = os.path.join(DEST_ROOT, split_type, 'labels', txt_filename)
        with open(txt_dest, 'w', encoding='utf-8') as f:
            f.write('\n'.join(yolo_lines))
            
        # (2) 이미지 파일 복사
        img_filename = base_name + img_ext
        img_dest = os.path.join(DEST_ROOT, split_type, 'images', img_filename)
        shutil.copy2(image_path, img_dest)
        
        return True

    except Exception as e:
        print(f"Error processing {json_path}: {e}")
        return False

def main():
    print("1. 원본 데이터 스캔 중...")
    # 모든 하위 폴더의 JSON 파일 찾기
    all_json_files = []
    for root, dirs, files in os.walk(SOURCE_ROOT):
        for file in files:
            if file.lower().endswith('.json'):
                all_json_files.append(os.path.join(root, file))
    
    print(f"총 {len(all_json_files)}개의 JSON 파일을 찾았습니다.")
    
    # 2. 랜덤 셔플 및 분할
    random.seed(42) # 결과 재현을 위해 시드 고정
    random.shuffle(all_json_files)
    
    train_count = int(len(all_json_files) * TRAIN_RATIO)
    
    train_files = all_json_files[:train_count]
    val_files = all_json_files[train_count:]
    
    create_folders()
    
    print(f"2. 변환 및 분할 시작 (Train: {len(train_files)}, Val: {len(val_files)})")
    
    # Train 처리
    success_train = 0
    for json_file in tqdm(train_files, desc="Trainset 처리 중"):
        if process_file(json_file, 'train'):
            success_train += 1
            
    # Val 처리
    success_val = 0
    for json_file in tqdm(val_files, desc="Valset 처리 중"):
        if process_file(json_file, 'val'):
            success_val += 1
            
    print("-" * 50)
    print("모든 작업이 완료되었습니다!")
    print(f"최종 저장 경로: {DEST_ROOT}")
    print(f"학습용(Train) 생성: {success_train}장")
    print(f"검증용(Val) 생성: {success_val}장")
    print("-" * 50)

if __name__ == "__main__":
    main()
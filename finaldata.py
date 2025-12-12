import os
import json
import shutil
import random
from tqdm import tqdm

# ================= [사용자 설정] =================
# 1. AI Hub 데이터의 최상위 루트 (이 아래에 Source, Label 폴더가 다 있어야 함)
# 예: C:/Users/haeyu/OneDrive/바탕 화면/AIHub_Data/Original_Raw/
SOURCE_ROOT = 'C:/Users/haeyu/Downloads/180.자율주행차의 다양한 주행환경에서의 신호등 신호정보 인지 영상 데이터/01-1.정식개방데이터/Validation/'

# 2. YOLO 데이터셋이 저장될 위치
DEST_ROOT = 'C:/Users/haeyu/OneDrive/바탕 화면/YOLO_Combined/yolo_dataset'

# 3. 훈련 데이터 비율
TRAIN_RATIO = 0.9

# 4. 라벨 매핑
COLOR_MAP = {"red": 0, "green": 1, "yellow": 2}
# ==============================================

def create_folders():
    for split in ['train', 'val']:
        os.makedirs(os.path.join(DEST_ROOT, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(DEST_ROOT, split, 'labels'), exist_ok=True)

def convert_bbox(img_w, img_h, x1, y1, x2, y2):
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    return center_x / img_w, center_y / img_h, w / img_w, h / img_h

def get_image_index(root_path):
    """모든 이미지 파일의 경로를 {파일명: 전체경로} 형태로 저장"""
    image_index = {}
    print("📸 이미지 파일 위치를 매핑하는 중... (시간이 조금 걸릴 수 있습니다)")
    
    for root, dirs, files in os.walk(root_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.png', '.jpeg', '.JPG')):
                # 확장자를 뗀 파일명만 키값으로 사용 (예: 'image_01')
                base_name = os.path.splitext(file)[0]
                image_index[base_name] = os.path.join(root, file)
                
    print(f"✅ 총 {len(image_index)}개의 이미지를 발견했습니다.")
    return image_index

def process_pair(json_path, image_path, split_type):
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        img_w = data['image_size'][0]
        img_h = data['image_size'][1]
        yolo_lines = []
        
        objects = data.get('objects', [])
        for obj in objects:
            if obj.get('class_name') == 'vehicular_signal':
                signal_color = obj.get('attribute', {}).get('signal')
                
                if signal_color in COLOR_MAP:
                    class_id = COLOR_MAP[signal_color]
                    raw_data = obj.get('data', [])
                    x1, y1 = raw_data[0]
                    x2, y2 = raw_data[1]
                    
                    cx, cy, w, h = convert_bbox(img_w, img_h, x1, y1, x2, y2)
                    yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        if not yolo_lines:
            return False

        # 저장할 파일명 (이미지 원본 이름 따라감)
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        
        # 1. txt 저장
        txt_dest = os.path.join(DEST_ROOT, split_type, 'labels', base_name + '.txt')
        with open(txt_dest, 'w', encoding='utf-8') as f:
            f.write('\n'.join(yolo_lines))
            
        # 2. 이미지 복사
        img_ext = os.path.splitext(image_path)[1]
        img_dest = os.path.join(DEST_ROOT, split_type, 'images', base_name + img_ext)
        shutil.copy2(image_path, img_dest)
        
        return True

    except Exception as e:
        # print(f"Error: {e}") # 너무 많이 뜨면 주석 처리
        return False

def main():
    # 1. 이미지 인덱싱 (이산가족 찾기 준비)
    image_map = get_image_index(SOURCE_ROOT)
    
    # 2. JSON 파일 수집
    print("📄 JSON 파일을 수집하는 중...")
    json_files = []
    for root, dirs, files in os.walk(SOURCE_ROOT):
        for file in files:
            if file.lower().endswith('.json'):
                json_files.append(os.path.join(root, file))
    
    print(f"✅ 총 {len(json_files)}개의 JSON 파일을 발견했습니다.")

    # 3. 짝 맞추기
    print("🤝 이미지와 JSON 짝을 맞추는 중...")
    matched_pairs = []
    for json_path in json_files:
        base_name = os.path.splitext(os.path.basename(json_path))[0]
        
        # 이미지 맵에서 찾기
        if base_name in image_map:
            matched_pairs.append((json_path, image_map[base_name]))
            
    print(f"🎉 총 {len(matched_pairs)}쌍의 데이터 세트를 확보했습니다.")
    
    if len(matched_pairs) == 0:
        print("❌ 매칭된 데이터가 없습니다. 파일명이 서로 같은지 확인해주세요.")
        return

    # 4. 셔플 및 분할
    random.seed(42)
    random.shuffle(matched_pairs)
    
    train_count = int(len(matched_pairs) * TRAIN_RATIO)
    train_set = matched_pairs[:train_count]
    val_set = matched_pairs[train_count:]
    
    create_folders()
    
    # 5. 변환 및 저장 실행
    print(f"🚀 데이터셋 생성 시작 (Train: {len(train_set)}, Val: {len(val_set)})")
    
    success_cnt = 0
    for json_p, img_p in tqdm(train_set, desc="Train 처리"):
        if process_pair(json_p, img_p, 'train'):
            success_cnt += 1
            
    for json_p, img_p in tqdm(val_set, desc="Val 처리"):
        if process_pair(json_p, img_p, 'val'):
            success_cnt += 1
            
    print("-" * 50)
    print(f"완료! 총 {success_cnt}개의 유효한(신호등이 있는) 데이터가 생성되었습니다.")
    print(f"저장 경로: {DEST_ROOT}")

if __name__ == "__main__":
    main()
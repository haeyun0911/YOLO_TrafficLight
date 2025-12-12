import os
import glob

# ================= [설정] =================
# 데이터셋 폴더 경로 (train, val이 들어있는 상위 폴더)
DATASET_ROOT = 'C:/Users/haeyu/OneDrive/바탕 화면/YOLO_Combined'
# 허용할 클래스 개수 (0, 1, 2 총 3개)
VALID_NC = 3 
# ==========================================

def clean_dataset():
    print(f"🧹 데이터 청소를 시작합니다. (허용 ID: 0 ~ {VALID_NC-1})")
    
    # 모든 txt 파일 찾기
    txt_files = glob.glob(os.path.join(DATASET_ROOT, '**', '*.txt'), recursive=True)
    
    cleaned_files_count = 0
    removed_lines_count = 0
    
    for file_path in txt_files:
        if 'classes.txt' in file_path: continue # 이건 건너뜀

        # 1. 파일 읽기
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        new_lines = []
        is_modified = False
        
        # 2. 한 줄씩 검사
        for line in lines:
            parts = line.strip().split()
            if not parts: continue
            
            try:
                class_id = int(parts[0])
                
                # [중요] 0, 1, 2인 경우만 살려둠
                if 0 <= class_id < VALID_NC:
                    new_lines.append(line)
                else:
                    # 3 이상이거나 음수면 삭제 대상
                    removed_lines_count += 1
                    is_modified = True
            except ValueError:
                pass # 숫자가 이상하면 그냥 삭제

        # 3. 수정된 경우에만 다시 저장
        if is_modified:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.writelines(new_lines)
            cleaned_files_count += 1
            
            # 만약 라벨을 다 지웠더니 빈 파일이 됐다면? -> 이미지도 같이 지우는게 좋지만 일단 둠
            # (YOLO는 빈 txt 파일을 '배경 이미지'로 인식해서 학습에 문제 없음)

    print("-" * 50)
    print(f"✅ 청소 완료!")
    print(f"수정된 파일 수: {cleaned_files_count}개")
    print(f"삭제된 라인(불량 라벨) 수: {removed_lines_count}개")
    
    # 4. 캐시 파일 삭제 (★★★★★ 매우 중요)
    # YOLO는 한 번 읽은 라벨 정보를 .cache 파일로 저장해둡니다. 
    # 이걸 안 지우면 원본을 고쳐도 계속 에러가 납니다.
    print("\n🗑️ 기존 캐시 파일(labels.cache) 삭제 중...")
    cache_files = glob.glob(os.path.join(DATASET_ROOT, '**', '*.cache'), recursive=True)
    for cache in cache_files:
        try:
            os.remove(cache)
            print(f"삭제됨: {os.path.basename(cache)}")
        except:
            pass
    
    if not cache_files:
        print("삭제할 캐시 파일이 없습니다 (깨끗함).")

if __name__ == '__main__':
    clean_dataset()
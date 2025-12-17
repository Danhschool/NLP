import pandas as pd
import re
from flashtext import KeywordProcessor
import os
import pickle  # Thư viện để lưu object

# --- CẤU HÌNH ---
FILE_PATH = 'BangChuyendoiĐVHCmoi_cu_final.xlsx'
CACHE_PATH = 'dictionary_cache.pkl' # Tên file lưu cache

COLUMNS_TO_USE = [
    'Tỉnh, thành phố', 'Tên Xã mới', 'Tên Xã cũ', 'Quận/huyện', 'Tỉnh cũ'
]

# --- HÀM ĐỌC DỮ LIỆU (Giữ nguyên) ---
def load_data_robust(file_path):
    encodings_to_try = ['utf-8-sig', 'utf-16', 'cp1258', 'utf-8', 'latin-1']
    for enc in encodings_to_try:
        try:
            return pd.read_csv(file_path, encoding=enc, header=1)
        except Exception:
            continue
    try:
        return pd.read_excel(file_path, header=1)
    except Exception:
        raise ValueError("Không thể đọc file dữ liệu.")

def clean_location_name(text):
    if not isinstance(text, str): return ""
    text = re.sub(r'\s*\(\d+\)', '', text)
    return text.strip()

def generate_variants(name):
    variants = {name}
    prefixes = ['Thành phố', 'Tỉnh', 'Quận', 'Huyện', 'Thị xã', 'Phường', 'Xã', 'Thị trấn']
    lower_name = name.lower()
    for prefix in prefixes:
        prefix_lower = prefix.lower() + ' '
        if lower_name.startswith(prefix_lower):
            short_name = name[len(prefix):].strip()
            if len(short_name) > 1: variants.add(short_name)
            break
    return list(variants)

# --- LOGIC CACHE ---
def build_or_load_dictionary(file_path, cache_path, force_rebuild=False):
    """
    Kiểm tra cache:
    - Nếu có file .pkl -> Load lên dùng luôn (Siêu nhanh).
    - Nếu chưa có -> Đọc CSV, xây từ điển -> Lưu ra file .pkl (Chậm lần đầu).
    """
    
    # 1. Nếu file cache tồn tại và không yêu cầu xây lại -> Load cache
    if os.path.exists(cache_path) and not force_rebuild:
        print(f"[CACHE] Tìm thấy file cache '{cache_path}'. Đang tải...")
        try:
            with open(cache_path, 'rb') as f:
                keyword_processor = pickle.load(f)
            print("[CACHE] Tải thành công!")
            return keyword_processor
        except Exception as e:
            print(f"[CACHE] File cache lỗi ({e}). Tiến hành xây dựng lại.")

    # 2. Xây dựng lại từ đầu (Logic cũ)
    print("[BUILD] Đang đọc file dữ liệu gốc và xây dựng từ điển...")
    if not os.path.exists(file_path):
        print(f"Lỗi: Không tìm thấy file gốc {file_path}")
        return None

    try:
        df = load_data_robust(file_path)
    except ValueError as e:
        print(e)
        return None

    keyword_processor = KeywordProcessor(case_sensitive=False)
    unique_locations = set()

    for col in COLUMNS_TO_USE:
        if col in df.columns:
            raw_names = df[col].dropna().unique()
            for raw_name in raw_names:
                clean_name = clean_location_name(raw_name)
                if len(clean_name) > 1:
                    variants = generate_variants(clean_name)
                    unique_locations.update(variants)

    keyword_processor.add_keywords_from_list(list(unique_locations))
    print(f"[BUILD] Đã nạp {len(unique_locations)} từ khóa.")

    # 3. Lưu xuống đĩa cứng để dùng cho lần sau
    try:
        with open(cache_path, 'wb') as f:
            pickle.dump(keyword_processor, f)
        print(f"[CACHE] Đã lưu từ điển vào '{cache_path}'.")
    except Exception as e:
        print(f"Cảnh báo: Không thể lưu cache: {e}")

    return keyword_processor

# --- HÀM CHÍNH ---
def extract_entities(text, processor):
    if processor is None: return []
    return processor.extract_keywords(text, span_info=True)

# --- CHẠY THỬ ---
if __name__ == "__main__":
    # Bước 1: Lấy bộ xử lý (Tự động quyết định load cache hay xây mới)
    # Set force_rebuild=True nếu bạn vừa cập nhật file Excel/CSV và muốn làm mới dữ liệu
    processor = build_or_load_dictionary(FILE_PATH, CACHE_PATH, force_rebuild=False)

    # Bước 2: Nhận diện
    input_text = "Dự án nằm ở xã Phú Tân, huyện Cái Nước. Văn phòng chính đặt tại Trúc Bạch, Ba Đình. Tuần sau tôi đi công tác về Cà Mau để giữ gìn hòa bình."
    
    import time
    start_time = time.time()
    results = extract_entities(input_text, processor)
    end_time = time.time()

    print("-" * 30)
    print(f"Thời gian xử lý: {end_time - start_time:.6f} giây")
    print(input_text)
    print("Kết quả:")
    for name, start, end in results:
        print(f"- {name} ({start}:{end})")
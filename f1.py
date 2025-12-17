import os
import shutil
import numpy as np
from datasets import load_dataset
from sklearn.metrics import f1_score, classification_report, precision_score, recall_score
import Dictionary_based
import Rule_base

# --- CẤU HÌNH ---
LOCAL_DATA_DIR = "./vlsp_data"  # Thư mục để lưu dữ liệu tải về
FILE_EXCEL = 'BangChuyendoiĐVHCmoi_cu_final.xlsx'
CACHE_DICT = 'dictionary_cache.pkl'

def setup_data():
    """Tải dữ liệu VLSP và lưu vào máy local."""
    print(f"\n[1/4] Đang kiểm tra dữ liệu tại '{LOCAL_DATA_DIR}'...")
    
    # Nếu chưa có thì tải về
    if not os.path.exists(LOCAL_DATA_DIR):
        print("-> Chưa tìm thấy dữ liệu local. Đang tải từ HuggingFace (datht/vlsp2021_ner)...")
        try:
            # Tải về cache
            dataset = load_dataset("datht/vlsp2021_ner", split="test")
            # Lưu ra đĩa để dùng offline sau này
            dataset.save_to_disk(LOCAL_DATA_DIR)
            print(f"-> Đã tải và lưu dữ liệu thành công vào '{LOCAL_DATA_DIR}'")
        except Exception as e:
            print(f"Lỗi tải dữ liệu: {e}")
            return None
    else:
        print("-> Đã tìm thấy dữ liệu trên máy.")
        # Load từ đĩa lên
        from datasets import load_from_disk
        dataset = load_from_disk(LOCAL_DATA_DIR)
    
    return dataset

def align_predictions(tokens, predicted_spans):
    """
    Chuyển đổi các span dự đoán (start, end) thành nhãn BIO/Binary cho từng token.
    Output: List [0, 1, 0, 1...] tương ứng với từng token.
    """
    # Tái tạo lại câu văn bản từ tokens để tính offset
    text_reconstructed = " ".join(tokens)
    
    # Tính vị trí start/end cho từng token trong câu tái tạo
    token_offsets = []
    current_pos = 0
    for token in tokens:
        start = current_pos
        end = start + len(token)
        token_offsets.append((start, end))
        current_pos = end + 1 # +1 cho khoảng trắng
        
    y_pred = [0] * len(tokens)
    
    # Kiểm tra va chạm (Overlap)
    for idx, (t_start, t_end) in enumerate(token_offsets):
        for (span_start, span_end) in predicted_spans:
            # Logic va chạm: Token giao với Span dự đoán
            # max(start1, start2) < min(end1, end2)
            if max(t_start, span_start) < min(t_end, span_end):
                y_pred[idx] = 1 # 1 = LOC (Có là địa danh)
                break
                
    return y_pred

def main():
    # 1. TẢI DỮ LIỆU
    dataset = setup_data()
    if not dataset: return

    # 2. KHỞI TẠO MÔ HÌNH
    print("\n[2/4] Đang khởi tạo các mô hình...")
    
    # --- Cách 1: Dictionary ---
    print("-> Khởi tạo Dictionary Model...")
    # Gọi hàm từ file Dictionary_based.py
    kp_processor = Dictionary_based.build_or_load_dictionary(FILE_EXCEL, CACHE_DICT)
    
    # --- Cách 2: Rule-based ---
    print("-> Khởi tạo Rule-based Model...")
    # Cập nhật đường dẫn file excel cho module Rule_base (để chắc chắn)
    Rule_base.FILE_PATH = FILE_EXCEL 
    # Gọi hàm khởi tạo hệ thống
    Rule_base.build_hybrid_system()
    
    # 3. THỰC HIỆN DỰ ĐOÁN
    print(f"\n[3/4] Đang đánh giá trên {len(dataset)} mẫu dữ liệu...")
    
    y_true_all = []
    y_pred_dict = []
    y_pred_rule = []
    
    # Danh sách nhãn chuẩn của VLSP (để map ID sang tên)
    LABELS = ["O", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-PER", "I-PER", "B-MISC", "I-MISC"]
    
    for i, item in enumerate(dataset):
        tokens = item['tokens']
        ner_tags = item['ner_tags']
        raw_text = " ".join(tokens) # Tái tạo văn bản raw để chạy mô hình
        
        # A. Lấy Ground Truth (Nhãn thực tế)
        # Chuyển đổi ner_tags (ID hoặc String) sang Binary (1=LOC, 0=Non-LOC)
        row_truth = []
        for tag in ner_tags:
            tag_str = tag if isinstance(tag, str) else (LABELS[tag] if tag < len(LABELS) else "O")
            row_truth.append(1 if "LOC" in tag_str else 0)
        y_true_all.extend(row_truth)
        
        # B. Dự đoán: Dictionary
        spans_dict = []
        if kp_processor:
            # Hàm extract_entities trả về [(word, start, end), ...]
            # Nếu hàm bên Dictionary_based.py trả về format khác, cần điều chỉnh dòng này
            res = Dictionary_based.extract_entities(raw_text, kp_processor)
            # Lấy (start, end) từ kết quả
            # Lưu ý: check xem res trả về 3 hay 4 phần tử. Code cũ là (word, start, end).
            spans_dict = [(item[1], item[2]) for item in res]
            
        y_pred_dict.extend(align_predictions(tokens, spans_dict))
        
        # C. Dự đoán: Rule-based
        spans_rule = []
        # Hàm extract_hybrid trả về [(word, start, end, type)]
        res_rule = Rule_base.extract_hybrid(raw_text)
        spans_rule = [(item[1], item[2]) for item in res_rule]
        
        y_pred_rule.extend(align_predictions(tokens, spans_rule))
        
        if (i+1) % 500 == 0:
            print(f"   Đã xử lý {i+1} câu...")

    # 4. TÍNH TOÁN KẾT QUẢ
    print("\n[4/4] TỔNG HỢP KẾT QUẢ (Binary F1 - Token Level)")
    print("="*60)
    
    # Tính các chỉ số
    f1_d = f1_score(y_true_all, y_pred_dict, average='binary')
    p_d = precision_score(y_true_all, y_pred_dict, average='binary')
    r_d = recall_score(y_true_all, y_pred_dict, average='binary')
    
    f1_r = f1_score(y_true_all, y_pred_rule, average='binary')
    p_r = precision_score(y_true_all, y_pred_rule, average='binary')
    r_r = recall_score(y_true_all, y_pred_rule, average='binary')
    
    # In bảng kết quả
    print(f"{'METHOD':<20} | {'F1-SCORE':<10} | {'PRECISION':<10} | {'RECALL':<10}")
    print("-" * 60)
    print(f"{'1. Dictionary':<20} | {f1_d:.4f}     | {p_d:.4f}     | {r_d:.4f}")
    print(f"{'2. Rule-based':<20} | {f1_r:.4f}     | {p_r:.4f}     | {r_r:.4f}")
    print("-" * 60)
    
    if f1_r > f1_d:
        print(f"-> Rule-based tốt hơn Dictionary: +{f1_r - f1_d:.4f}")
    else:
        print(f"-> Dictionary tốt hơn Rule-based: +{f1_d - f1_r:.4f}")

if __name__ == "__main__":
    main()
import pandas as pd
import re
from flashtext import KeywordProcessor

# --- CẤU HÌNH ---
FILE_PATH = 'BangChuyendoiĐVHCmoi_cu_final.xlsx'

# Stopwords: Chặn các từ danh từ chung nếu chỉ tìm bằng thư viện
STOPWORDS = {'hòa bình', 'độc lập', 'thống nhất', 'tự do', 'hạnh phúc', 'thành công', 'tiến bộ', 'thanh niên', 'điện biên phủ'}

# 1. Loại trừ: Nếu từ trước là danh xưng -> KHÔNG phải địa danh
EXCLUSION_TERMS = {'ông', 'bà', 'anh', 'chị', 'cô', 'chú', 'bác', 'công ty', 'tập đoàn', 'ngân hàng', 'trường', 'đại học', 'nhà xe', 'bệnh viện', 'thẩm mỹ viện', 'hãng'}

# 2. Chỉ thị: Giới từ chỉ vị trí
LOCATION_PREPOSITIONS = {'ở', 'tại', 'về', 'đến', 'đi', 'thăm', 'sống', 'toạ lạc', 'thuộc', 'trên', 'ra', 'vào', 'tới'}

# 3. Địa lý tự nhiên
GEO_PREFIXES = {'sông', 'núi', 'hồ', 'biển', 'đảo', 'vịnh', 'đèo', 'cầu', 'chợ', 'bến', 'cảng', 'cửa khẩu', 'suối', 'đồi'}

# --- BỘ NHỚ TOÀN CỤC ---
MAP_PARENT = {}       
GAZETTEER = set()     
KEYWORD_PROCESSOR = KeywordProcessor(case_sensitive=False)

# --- 1. XỬ LÝ DỮ LIỆU ---
def load_data_robust(file_path):
    encodings = ['utf-8-sig', 'utf-16', 'cp1258', 'utf-8']
    for enc in encodings:
        try: return pd.read_csv(file_path, encoding=enc, header=1)
        except: continue
    try: return pd.read_excel(file_path, header=1)
    except: return None

def clean_name(name):
    if not isinstance(name, str): return ""
    name = re.sub(r'\s*\(\d+\)', '', name)
    prefix_pattern = r"^(Tỉnh|Thành phố|TP\.?|Quận|Huyện|Thị xã|TX\.?|Phường|Xã|Thị trấn|TT\.?)\s+"
    return re.sub(prefix_pattern, '', name, flags=re.IGNORECASE).strip()

def generate_variants(name):
    if not isinstance(name, str): return []
    name = re.sub(r'\s*\(\d+\)', '', name).strip()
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

def build_hybrid_system():
    print("⏳ Đang xây dựng hệ thống Hybrid (V2)...")
    df = load_data_robust(FILE_PATH)
    if df is None: return False

    for index, row in df.iterrows():
        # A. Rule Data
        prov = clean_name(row.get('Tỉnh, thành phố', ''))
        if prov: GAZETTEER.add(prov.lower())
        
        dist = clean_name(row.get('Quận/huyện', ''))
        if dist: 
            GAZETTEER.add(dist.lower())
            if prov:
                if dist.lower() not in MAP_PARENT: MAP_PARENT[dist.lower()] = set()
                MAP_PARENT[dist.lower()].add(prov.lower())

        comm = clean_name(row.get('Tên Xã mới', ''))
        if comm:
            GAZETTEER.add(comm.lower())
            if dist:
                if comm.lower() not in MAP_PARENT: MAP_PARENT[comm.lower()] = set()
                MAP_PARENT[comm.lower()].add(dist.lower())

        # B. FlashText Data
        raw_cols = ['Tỉnh, thành phố', 'Quận/huyện', 'Tên Xã mới', 'Tên Xã cũ', 'Tỉnh cũ']
        for col in raw_cols:
            val = row.get(col, '')
            if isinstance(val, str) and len(val) > 2:
                variants = generate_variants(val)
                KEYWORD_PROCESSOR.add_keywords_from_list(variants)
                    
    print(f"✅ Hệ thống sẵn sàng! (Map Parent: {len(MAP_PARENT)} keys)")
    return True

# --- 2. ENGINE NHẬN DIỆN (FIXED) ---

def extract_hybrid(text):
    results = []
    found_spans = set() 

    # --- LUẬT 1: ĐỊA CHỈ NHÀ ---
    street_pattern = r"(Số|Ngõ|Ngách|Hẻm|Đường|Phố|Tổ)\s+[0-9A-ZÀ-Ỹ][0-9a-zà-ỹ\/\-]*(\s+[0-9A-ZÀ-Ỹ][0-9a-zà-ỹ\/\-]*)*"
    for match in re.finditer(street_pattern, text, re.IGNORECASE):
        results.append((match.group(0), match.start(), match.end(), "LUẬT (Địa chỉ)"))
        for k in range(match.start(), match.end()): found_spans.add(k)

    # --- TÌM ỨNG VIÊN (CANDIDATES) ---
    # Regex bắt chuỗi viết hoa liên tiếp: "Hồ Gươm", "Thái Bình"
    candidate_pattern = r"\b[A-ZÀ-Ỹ][a-zA-ZÀ-Ỹà-ỹ]+(?:\s+[A-ZÀ-Ỹ][a-zA-ZÀ-Ỹà-ỹ]+)*"
    candidates = list(re.finditer(candidate_pattern, text))
    
    for match in candidates:
        word = match.group(0)
        start, end = match.span()
        if start in found_spans: continue

        # [FIX 1] Lấy last_word an toàn hơn (bỏ qua dấu câu)
        pre_text = text[max(0, start-20):start].lower()
        # Tìm tất cả các từ trong pre_text, lấy từ cuối cùng
        pre_words = re.findall(r'\w+', pre_text) 
        last_word = pre_words[-1] if pre_words else ""

        # --- LUẬT 2: LOẠI TRỪ (QUAN TRỌNG) ---
        if last_word in EXCLUSION_TERMS:
            # Đánh dấu vùng này là "Rác" để FlashText KHÔNG bắt lại nữa
            for k in range(start, end): found_spans.add(k)
            continue 

        # --- LOGIC NHẬN DIỆN ---
        is_location = False
        rule_name = ""

        # Check A: Tiền tố hành chính (Tỉnh, Huyện...)
        if re.search(r"(tỉnh|thành phố|tp\.?|quận|huyện|thị xã|phường|xã|thị trấn)$", pre_text.strip()):
            is_location = True
            rule_name = "LUẬT (Hành chính)"
        
        # Check B: Giới từ (ở, tại...)
        elif last_word in LOCATION_PREPOSITIONS:
            is_location = True
            rule_name = "LUẬT (Giới từ)"
        
        # Check C: Địa lý (Sông, Núi...) - [FIX 2] Kiểm tra cả Prefix rời và Prefix dính
        # Trường hợp 1: "ra sông Hồng" (last_word = sông)
        elif last_word in GEO_PREFIXES:
            is_location = True
            rule_name = "LUẬT (Địa lý - Tiền tố rời)"
        
        # Trường hợp 2: "ra Hồ Gươm" (Candidate = "Hồ Gươm", từ đầu tiên là "Hồ")
        first_token_of_word = word.split()[0].lower()
        if first_token_of_word in GEO_PREFIXES:
             is_location = True
             rule_name = "LUẬT (Địa lý - Nội tại)"

        # QUYẾT ĐỊNH
        if is_location:
            # Nếu là luật Địa lý thì lấy luôn (vì file Excel ko có tên sông hồ)
            # Nếu là luật khác thì check Dictionary Core cho chắc (hoặc thả lỏng nếu muốn recall cao)
            if "Địa lý" in rule_name or word.lower() in GAZETTEER:
                results.append((word, start, end, rule_name))
                for k in range(start, end): found_spans.add(k)

    # --- LUẬT 3: QUAN HỆ CHA-CON ---
    for i in range(len(candidates) - 1):
        child = candidates[i]
        parent = candidates[i+1]
        
        if child.start() in found_spans: continue

        gap = text[child.end():parent.start()]
        # Cho phép khoảng cách lỏng lẻo hơn: dấu phẩy, gạch ngang, từ "thuộc", "của"
        if not re.match(r"^\s*(,|thuộc|của|\-)\s*$", gap, re.IGNORECASE): 
            if not re.match(r"^\s*$", gap): # Hoặc không có gì (dính liền)
                continue 
        
        c_key = child.group(0).lower()
        p_key = parent.group(0).lower()

        # [FIX 3] Kiểm tra Map an toàn
        if c_key in MAP_PARENT and p_key in MAP_PARENT[c_key]:
            if child.start() not in found_spans:
                results.append((child.group(0), child.start(), child.end(), "LUẬT (Cha-Con)"))
                for k in range(child.start(), child.end()): found_spans.add(k)
            if parent.start() not in found_spans:
                results.append((parent.group(0), parent.start(), parent.end(), "LUẬT (Cha-Con)"))
                for k in range(parent.start(), parent.end()): found_spans.add(k)

    # --- FALLBACK: THƯ VIỆN ---
    all_keywords = KEYWORD_PROCESSOR.extract_keywords(text, span_info=True)
    for word, start, end in all_keywords:
        # Nếu vùng này đã bị Luật (bao gồm luật Loại trừ) xử lý -> Bỏ qua
        is_handled = False
        for k in range(start, end):
            if k in found_spans:
                is_handled = True; break
        if is_handled: continue

        if word.lower() in STOPWORDS: continue

        results.append((word, start, end, "THƯ VIỆN (Vét cạn)"))
        for k in range(start, end): found_spans.add(k)

    results.sort(key=lambda x: x[1])
    return results

if __name__ == "__main__":
    if build_hybrid_system():
        input_text = """
        1. Giao hàng đến Số 5 ngõ 12 phố Đội Cấn.
        2. Ông Thái Bình đang làm việc tại công ty Sông Đà.
        3. Tuần sau tôi đi công tác về Cà Mau.
        4. Chiều nay ra hồ Hoàn Kiếm và ghé Hồ Gươm chơi.
        5. Nhà tôi ở Trúc Bạch, Ba Đình.
        """
        print(f"\n📝 Input: {input_text}\n")
        print("🔍 KẾT QUẢ NHẬN DIỆN (MONG ĐỢI):")
        for name, start, end, method in extract_hybrid(input_text):
            print(f" - {name.ljust(20)} \t[{method}]")
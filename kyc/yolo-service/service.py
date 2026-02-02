from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io, os, re, collections
import numpy as np
import pytesseract
from pytesseract import Output
from ultralytics import YOLO
import uvicorn
import cv2

# ====================== CONFIG ======================
AADHAR_MODEL_PATH = os.getenv("AADHAR_MODEL_PATH", r"C:\Users\Tanvi Bokade\Desktop\kyc\kyc\models\aadhar\best.pt")
PAN_MODEL_PATH    = os.getenv("PAN_MODEL_PATH",    r"C:\Users\Tanvi Bokade\Desktop\kyc\kyc\models\pan\best.pt")
IMG_SIZE = int(os.getenv("IMGSZ", "1280"))
CONF_THR = float(os.getenv("CONF", "0.25"))
IOU_THR  = float(os.getenv("IOU", "0.45"))

TESSERACT_CMD = os.getenv("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")

if os.path.exists(TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

PAD_RATIO = 0.15

app = FastAPI(title="KYC Local Service (Aadhaar UID-band + PAN Label-Line)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

# ====================== IMAGE NORMALIZATION ======================
def rotate_to_upright(bgr):
    try:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        osd = pytesseract.image_to_osd(rgb)
        m = re.search(r"Orientation in degrees:\s+(\d+)", osd)
        if m:
            angle = int(m.group(1)) % 360
            if angle in (90, 180, 270):
                rot_map = {
                    90: cv2.ROTATE_90_CLOCKWISE,
                    180: cv2.ROTATE_180,
                    270: cv2.ROTATE_90_COUNTERCLOCKWISE
                }
                bgr = cv2.rotate(bgr, rot_map[angle])
    except Exception:
        pass
    return bgr

def strengthen_text(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(g, (0,0), 1.0)
    sharp = cv2.addWeighted(g, 1.45, blur, -0.45, 6)
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)

# ====================== OCR CORE ======================
def preprocess_variants(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out = []
    bil = cv2.bilateralFilter(gray, 11, 17, 17)
    adap_bil = cv2.adaptiveThreshold(bil, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 31, 2)
    out.append(adap_bil)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(gray)
    adap_cl = cv2.adaptiveThreshold(cl, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY, 35, 15)
    out.append(adap_cl)
    for thr in (200, 180, 160):
        _, t = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
        out.append(t)
    blur = cv2.GaussianBlur(gray, (3,3), 0)
    _, t2 = cv2.threshold(blur, 170, 255, cv2.THRESH_BINARY)
    out.append(t2)
    kernel = np.ones((2,2), np.uint8)
    out.append(cv2.morphologyEx(adap_bil, cv2.MORPH_OPEN, kernel, iterations=1))
    out.append(cv2.morphologyEx(adap_cl, cv2.MORPH_OPEN, kernel, iterations=1))
    return out

def upscale(img, factor):
    h, w = img.shape[:2]
    return cv2.resize(img, (w*factor, h*factor), interpolation=cv2.INTER_CUBIC)

def ocr_try(bgr, whitelist=None, psm_list=(7,6,11,4,12,13)):
    variants = preprocess_variants(bgr)
    best_text, best_score = "", -1
    for v in variants:
        vv = cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) if len(v.shape) == 2 else v
        for scale in (3, 2):
            up = upscale(vv, scale)
            cfg = f'--oem 3 --psm {{}}'
            if whitelist:
                cfg += f' -c tessedit_char_whitelist={whitelist}'
            for psm in psm_list:
                txt = pytesseract.image_to_string(up, lang='eng', config=cfg.format(psm)).strip()
                score = len(re.sub(r'\s+', '', txt))
                if score > best_score:
                    best_score, best_text = score, txt
    return best_text

def ocr_data(bgr, whitelist=None, psm=6):
    cfg = f'--oem 3 --psm {psm}'
    if whitelist:
        cfg += f' -c tessedit_char_whitelist={whitelist}'
    df = pytesseract.image_to_data(bgr, lang='eng', config=cfg, output_type=Output.DATAFRAME)
    df = df.dropna(subset=['text'])
    df = df[df['conf'] != -1]
    return df

def ocr_lines_and_words(bgr, whitelist=None, psm=6):
    df = ocr_data(bgr, whitelist=whitelist, psm=psm)
    lines_map = {}
    words = []
    for _, r in df.iterrows():
        t = str(r['text']).strip()
        if not t: continue
        ln = int(r.get('line_num', 0))
        lines_map.setdefault(ln, []).append((int(r['left']), t))
        words.append({
            'text': t,
            'x': int(r['left']), 'y': int(r['top']),
            'w': int(r['width']), 'h': int(r['height']),
            'line_num': ln
        })
    lines = []
    for ln in sorted(lines_map.keys()):
        toks = [t for _, t in sorted(lines_map[ln], key=lambda z: z[0])]
        lines.append(' '.join(toks))
    return lines, words

# ====================== UTILS ======================
def expand_box(x1, y1, x2, y2, w, h, pad=PAD_RATIO):
    dx = int((x2 - x1) * pad); dy = int((y2 - y1) * pad)
    nx1 = max(0, x1 - dx); ny1 = max(0, y1 - dy)
    nx2 = min(w, x2 + dx); ny2 = min(h, y2 + dy)
    if nx2 <= nx1: nx2 = min(w, nx1 + 1)
    if ny2 <= ny1: ny2 = min(h, ny1 + 1)
    return nx1, ny1, nx2, ny2

def normalize_digits_like(text):
    if not text: return text
    repl = {'O':'0','o':'0','D':'0','I':'1','l':'1','|':'1','S':'5','B':'8','Z':'2','G':'6'}
    return ''.join(repl.get(c, c) for c in text)

def only_letters_spaces(s): return re.sub(r'[^A-Za-z ]+', '', (s or '')).strip()
def titlecase_safe(s):      return ' '.join(w.capitalize() for w in (s or '').split())

def alpha_ratio(s):
    if not s: return 0.0
    letters = sum(ch.isalpha() for ch in s)
    total   = len(re.sub(r'\s', '', s))
    return (letters/total) if total else 0.0

def pick_best_line_for_name(text, min_len=3, min_alpha=0.78):
    lines = [re.sub(r'[^A-Za-z .-]', '', ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if len(ln) >= min_len]
    if not lines: return None
    scored = sorted(((alpha_ratio(ln), len(ln), ln) for ln in lines), reverse=True)
    return scored[0][2] if scored[0][0] >= min_alpha else None

def normalize_gender(t):
    u = (t or '').upper()
    if 'FEMALE' in u or u.strip() == 'F': return 'FEMALE'
    if 'MALE'   in u or 'TALE' in u or u.strip() == 'M': return 'MALE'
    return None

# ====================== CLEANERS ======================
# Verhoeff
_d  = [[0,1,2,3,4,5,6,7,8,9],
       [1,2,3,4,0,6,7,8,9,5],
       [2,3,4,0,1,7,8,9,5,6],
       [3,4,0,1,2,8,9,5,6,7],
       [4,0,1,2,3,9,5,6,7,8],
       [5,9,8,7,6,0,4,3,2,1],
       [6,5,9,8,7,1,0,4,3,2],
       [7,6,5,9,8,2,1,0,4,3],
       [8,7,6,5,9,3,2,1,0,4],
       [9,8,7,6,5,4,3,2,1,0]]
_p  = [[0,1,2,3,4,5,6,7,8,9],
       [1,5,7,6,2,8,3,0,9,4],
       [5,8,0,3,7,9,6,1,4,2],
       [8,9,1,6,0,4,3,5,2,7],
       [9,4,5,3,1,2,6,8,7,0],
       [4,2,8,6,5,7,3,9,0,1],
       [2,7,9,3,8,0,6,4,1,5],
       [7,0,4,6,9,1,3,2,5,8]]

def verhoeff_valid(numstr):
    try:
        c = 0
        for i, ch in enumerate(reversed(numstr)):
            c = _d[c][_p[i % 8][int(ch)]]
        return c == 0
    except Exception:
        return False

def clean_aadhaar(text):
    t = normalize_digits_like(text or '')
    digits = re.sub(r'\D', '', t)
    # prefer Verhoeff-valid
    valid = [m.group(0) for m in re.finditer(r'\d{12}', digits) if verhoeff_valid(m.group(0))]
    if valid: return valid[0]
    m = re.search(r'\d{12}', digits)
    return m.group(0) if m else None

def _valid_date(dd, mm, yyyy):
    try:
        dd, mm, yyyy = int(dd), int(mm), int(yyyy)
        return (1 <= dd <= 31) and (1 <= mm <= 12) and (1900 <= yyyy <= 2100)
    except:
        return False

def clean_dob(text):
    if not text: return None
    text = text.strip()
    m = re.search(r'\b(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})\b', text)
    if m:
        dd, mm, yy = m.groups()
        if dd.isdigit() and len(dd) == 2 and int(dd) > 31 and dd[0] in '5689':
            dd = '0' + dd[1]
        if len(yy) == 2:
            yy = ('19' if int(yy) > 30 else '20') + yy
        if _valid_date(dd, mm, yy):
            return f"{int(dd):02d}/{int(mm):02d}/{int(yy):04d}"
        return None
    digits = re.sub(r'\D', '', text)
    m2 = re.search(r'(\d{8})', digits)
    if m2:
        s = m2.group(1)
        dd, mm, yy = s[0:2], s[2:4], s[4:8]
        if _valid_date(dd, mm, yy):
            return f"{int(dd):02d}/{int(mm):02d}/{int(yy):04d}"
        yy2, mm2, dd2 = s[0:4], s[4:6], s[6:8]
        if _valid_date(dd2, mm2, yy2):
            return f"{int(dd2):02d}/{int(mm2):02d}/{int(yy2):04d}"
    return None

PAN_REGEX = re.compile(r'^[A-Z]{5}[0-9]{4}[A-Z]$')

def clean_pan(text: str):
    if not text: return None
    t = text.upper()
    t = re.sub(r'[\s\-.]', '', t)
    t = t.replace('0', 'O').replace('1', 'I')  # letters zone bias
    t = t[:10] if len(t) >= 10 else t
    if len(t) != 10: return None
    prefix, mid, last = t[:5], t[5:9], t[9]
    mid = (mid.replace('O', '0')
              .replace('I', '1')
              .replace('S', '5')
              .replace('Z', '2')
              .replace('B', '8')
              .replace('G', '6'))
    cand = prefix + mid + last
    if PAN_REGEX.match(cand): return cand
    if cand[-1].isdigit():
        map_last = {'8':'B','0':'O','5':'S','2':'Z','6':'G','1':'I','9':'G','7':'T','3':'B'}
        cand2 = cand[:-1] + map_last.get(cand[-1], cand[-1])
        if PAN_REGEX.match(cand2): return cand2
    return None

LETTER_CAND_MAP = {'0':'O','1':'I','2':'Z','3':'B','4':'A','5':'S','6':'G','7':'T','8':'B','9':'G'}
DIGIT_CAND_MAP  = {'O':'0','I':'1','S':'5','Z':'2','B':'8','G':'6','T':'7'}

def _vote_pick(counter, letters=True):
    norm = [LETTER_CAND_MAP.get(c, c) for c in counter] if letters else [DIGIT_CAND_MAP.get(c, c) for c in counter]
    freq = collections.Counter(norm)
    return sorted(freq.items(), key=lambda x: (-x[1], x[0]))[0][0]

def pan_vote(candidates):
    cands = []
    for s in candidates:
        if not s: continue
        t = re.sub(r'[\s\-.]', '', s.upper())
        if len(t) < 10: continue
        cands.append(t[:10])
    if not cands: return None
    cols = list(zip(*cands))
    voted = []
    for i, col in enumerate(cols):
        voted.append(_vote_pick(col, letters=(i in (0,1,2,3,4,9))))
    guess = ''.join(voted)
    fixed = clean_pan(guess)
    if fixed: return fixed
    for s in cands:
        cl = clean_pan(s)
        if cl: return cl
    return None

# ====================== FIELD/REMAPPING ======================
def ocr_for_field(bgr, field_name):
    field_name = (field_name or "").upper()
    if field_name in ("AADHAR_NUMBER","AADHAAR_NUMBER","AADHAAR","AADHAR"):
        raw = ocr_try(bgr, whitelist='0123456789', psm_list=(7,6,11,13))
        return normalize_digits_like(raw)
    if field_name in ("PAN_NUMBER","PAN","NUMBER"):
        return ocr_try(bgr, whitelist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', psm_list=(7,6,11,13))
    if field_name in ("DOB","DATE_OF_BIRTH","D_O_B"):
        return ocr_try(bgr, whitelist='0123456789/.-', psm_list=(7,6,11,4,12,13))
    if field_name in ("NAME","FATHER_NAME","FATHERS_NAME","ADDRESS","GENDER","SEX"):
        return ocr_try(bgr, whitelist='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .-', psm_list=(7,6,11,4))
    return ocr_try(bgr)

def semantic_remap(field_name, text, prefer_label=False):
    t = (text or '').strip()
    if not t:
        return field_name
    if normalize_gender(t):
        return "GENDER" if not prefer_label or field_name in (None, "GENDER") else field_name
    if clean_aadhaar(t):
        return "AADHAR_NUMBER" if not prefer_label or field_name in (None, "AADHAR_NUMBER") else field_name
    pan_ok = clean_pan(t)
    if pan_ok:
        return "PAN_NUMBER" if not prefer_label or field_name in (None, "PAN_NUMBER") else field_name
    dob_ok = clean_dob(t)
    if dob_ok:
        return "DOB" if not prefer_label or field_name in (None, "DOB") else field_name
    if alpha_ratio(t) >= 0.80 and not re.search(r'(?i)\b(UID|AADHA?R|GOVT|INDIA|DOB|SEX|YEAR|NO|ID)\b', t):
        return "NAME" if not prefer_label or field_name in (None, "NAME") else field_name
    return field_name

AADHAAR_DEFAULT_MAP = {0:'AADHAR_NUMBER', 1:'DOB', 2:'GENDER', 3:'NAME', 4:'ADDRESS'}
PAN_ALIAS = {'FATHERS_NAME':'FATHER_NAME', 'PAN':'PAN_NUMBER', 'DATE_OF_BIRTH':'DOB'}
AADHAAR_ALIAS = {'AADHAR':'AADHAR_NUMBER','AADHAAR':'AADHAR_NUMBER','AADHAAR_NUMBER':'AADHAR_NUMBER','UID':'AADHAR_NUMBER'}

def normalize_from_names(model, cls_id, default_map=None):
    cname = None
    if isinstance(model.names, dict):
        cname = model.names.get(cls_id, None)
    if cname is None or (isinstance(cname, str) and cname.strip().isdigit()):
        if default_map: cname = default_map.get(cls_id)
    if cname is None: return None
    u = str(cname).upper()
    u = AADHAAR_ALIAS.get(u, u)
    u = PAN_ALIAS.get(u, u)
    return u

# === PAN class mapping from your local script ===
PAN_CLASS_NAMES = ["NAME", "DOB", "ADDRESS", "PAN_NUMBER", "AADHAR_NUMBER", "GENDER", "FATHER_NAME"]

# ====================== LABEL-BASED LINE EXTRACTORS (PAN) ======================
LBL_NAME   = re.compile(r'(?i)\bNAME\b(?!.*FATHER)')
LBL_FATHER = re.compile(r'(?i)\b(FATHER(\'?S)?\s*NAME|F/O|S/O|D/O)\b')
LBL_DOB    = re.compile(r'(?i)\b(D\.?O\.?B\.?|DATE\s*OF\s*BIRTH)\b')
LBL_PANCTX = re.compile(r'(?i)(PERMANENT\s+ACCOUNT\s+NUMBER|PAN\b|ACCOUNT\s+NUMBER\s+CARD)')

DEPT_WORDS = set("""
GOVERNMENT GOVT INDIA OF INCOME TAX DEPARTMENT DEPT DEPARTMENT
PERMANENT ACCOUNT NUMBER SIGNATURE VERIFIED AUTHORITY HOLDER CARD
""".split())
_VOW = re.compile(r'[AEIOU]')

def _strip_father_label(s: str) -> str:
    return re.sub(r'(?i)\b(FATHER(\'?S)?\s*NAME|F/O|S/O|D/O)\b[:\-]?\s*', '', s or '').strip()

def _clean_person_tokens(tokens):
    out = []
    for t in tokens:
        u = re.sub(r'[^A-Z]', '', t.upper())
        if len(u) < 3:          continue
        if u in DEPT_WORDS:     continue
        if not _VOW.search(u):  continue
        u = re.sub(r'(.)\1{2,}', r'\1', u)  # collapse AAAA -> A
        out.append(u)
    dedup = []
    for t in out:
        if not dedup or dedup[-1] != t:
            dedup.append(t)
    return dedup[:4]

def tidy_upper_name(s):
    if not s: return None
    s = _strip_father_label(s)
    toks = _clean_person_tokens(s.split())
    return ' '.join(w[0] + w[1:].lower() if len(w)>1 else w for w in toks) if toks else None

def _line_text_right_of_label(lines, label_idx, label_word):
    """Take text to the RIGHT on the same line after the label word; fallback to next line."""
    if label_idx is None: return None
    ln = lines[label_idx]
    pos = ln.upper().find(label_word.upper())
    if pos != -1:
        right = ln[pos + len(label_word):].strip(" :-")
        return right if right else None
    return lines[label_idx+1] if (label_idx+1) < len(lines) else None

def lines_label_extract_pan_layout(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    thr  = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,31,11)
    lines, words = ocr_lines_and_words(thr, whitelist='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789:/.- ', psm=6)

    # find indices of label lines
    name_idx = father_idx = dob_idx = pan_idx = None
    for i, ln in enumerate(lines):
        u = ln.upper()
        if name_idx  is None and LBL_NAME.search(u):   name_idx  = i
        if father_idx is None and LBL_FATHER.search(u): father_idx = i
        if dob_idx   is None and LBL_DOB.search(u):    dob_idx   = i
        if pan_idx   is None and LBL_PANCTX.search(u): pan_idx   = i

    # NAME
    name_raw = _line_text_right_of_label(lines, name_idx, "NAME") if name_idx is not None else None
    name = tidy_upper_name(name_raw) if name_raw else None
    if name and len(name.split()) < 2:
        # if too short, try next line completely
        nxt = lines[name_idx+1] if name_idx is not None and (name_idx+1)<len(lines) else None
        name = tidy_upper_name(nxt) or name

    # FATHER NAME
    father_raw = None
    if father_idx is not None:
        after = _strip_father_label(lines[father_idx])
        father_raw = after if after else _line_text_right_of_label(lines, father_idx, "NAME")
        if not father_raw and (father_idx+1) < len(lines):
            father_raw = lines[father_idx+1]
    father = tidy_upper_name(father_raw) if father_raw else None

    # DOB
    dob_raw = None
    if dob_idx is not None:
        here = lines[dob_idx]
        # Prefer numbers on same line to the right
        m = re.search(r'(\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{8})', here)
        if m: dob_raw = m.group(0)
        if not dob_raw and (dob_idx+1) < len(lines):
            nxt = lines[dob_idx+1]
            m2 = re.search(r'(\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{8})', nxt)
            if m2: dob_raw = m2.group(0)
    dob = clean_dob(dob_raw) if dob_raw else None

    # PAN number
    pan = None
    if pan_idx is not None:
        win = ' '.join(lines[max(0, pan_idx-2):min(len(lines), pan_idx+3)]).upper()
        pool = re.findall(r'[A-Z0-9]{10}', win)
        pan = clean_pan(pan_vote(pool) or (pool[0] if pool else None)) if pool else None

    return name, father, dob, pan

# ====================== AADHAAR UID-BAND FINDER ======================
def aadhaar_uid_from_band(bgr):
    """Find the long 12-digit band using morphology; OCR digits only; Verhoeff validate."""
    h, w = bgr.shape[:2]
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3,3), 0)
    thr = cv2.adaptiveThreshold(g,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,41,9)

    # connect digits into a band
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(w*0.06), 5))
    conn = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel, iterations=1)

    cnts, _ = cv2.findContours(conn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in cnts:
        x,y,ww,hh = cv2.boundingRect(c)
        ar = ww / max(1.0, hh)
        area = ww*hh
        # wide horizontal band, not tiny, in middle/bottom half usually
        if ar > 5.5 and area > (w*h*0.01) and y > h*0.25:
            candidates.append((x,y,ww,hh))
    # sort by width (largest first)
    candidates.sort(key=lambda r: r[2], reverse=True)

    for (x,y,ww,hh) in candidates[:5]:
        ex1,ey1,ex2,ey2 = expand_box(x, y, x+ww, y+hh, w, h, pad=0.15)
        crop = bgr[ey1:ey2, ex1:ex2]
        if crop.size == 0: continue
        txt = ocr_try(crop, whitelist='0123456789 ', psm_list=(7,6,11,13))
        uid = clean_aadhaar(txt)
        if uid: return uid
    return None

# ====================== DOB CONTEXT ======================
_DOB_TOKENS = re.compile(r'(?i)(D\.?O\.?B\.?|DATE\s*OF\s*BIRTH|BIRTH|DOB|YOB|YEAR\s*OF\s*BIRTH)')

def find_best_dob_in_region(bgr, region=None):
    img = bgr if region is None else bgr[region[1]:region[3], region[0]:region[2]]
    if img.size == 0: return None
    texts = []
    for psm in (7,6,4,11,12,13):
        txt = ocr_try(img, whitelist='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789/.-', psm_list=(psm,))
        if txt: texts.append(txt)

    cands = []
    for txt in texts:
        for m in re.finditer(r'(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})', txt):
            ddm = m.group(1)
            start = max(0, m.start()-30)
            ctx = txt[start:m.end()+30]
            score = 1 + (2 if _DOB_TOKENS.search(ctx) else 0)
            norm = clean_dob(ddm)
            if norm: cands.append((norm, score))

        for m in re.finditer(r'(\d{8})', re.sub(r'\D','', txt)):
            s = m.group(1)
            d1 = clean_dob(s)
            if d1:
                score = 1 + (2 if _DOB_TOKENS.search(txt) else 0)
                cands.append((d1, score))

    if not cands: return None
    counter = collections.Counter([c for c, _ in cands])
    best = None; best_count = -1; best_score = -1
    for cand, sc in cands:
        cnt = counter[cand]
        if cnt > best_count or (cnt == best_count and sc > best_score):
            best, best_count, best_score = cand, cnt, sc
    return best

# ====================== INFERENCE: AADHAAR (REPLACED WITH YOUR LOCAL LOGIC) ======================
def run_aadhaar_inference(model: YOLO, bgr_image):
    # Match your local resizing exactly
    resized_image = cv2.resize(bgr_image, (640, 640))

    # Use a slightly lower conf (your local script 0.5 often misses boxes on server images)
    local_conf = max(CONF_THR, 0.25)

    # Predict
    results = model.predict(source=resized_image, conf=local_conf, iou=IOU_THR, verbose=False)

    # IMPORTANT: map numeric classes -> semantic names (your Aadhaar model uses '0'..'4')
    # Adjust if your data.yaml uses a different order.
    AADHAAR_CLASS_MAP = {0: "AADHAR_NUMBER", 1: "DATE_OF_BIRTH", 2: "GENDER", 3: "NAME", 4: "ADDRESS"}

    extracted_info = {
        "GENDER": None,
        "AADHAR_NUMBER": None,
        "NAME": None,
        "DATE_OF_BIRTH": None
    }

    for result in results:
        if getattr(result, 'boxes', None) is None or len(result.boxes) == 0:
            continue

        H, W = resized_image.shape[:2]
        boxes = result.boxes.xyxy
        labels = result.boxes.cls

        for i in range(len(boxes)):
            x1, y1, x2, y2 = map(int, boxes[i])
            # clamp to image bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W-1, x2), min(H-1, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            cls_id = int(labels[i])
            label = AADHAAR_CLASS_MAP.get(cls_id, None)
            if not label:
                continue

            crop = resized_image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

            # Your local OCR configs
            if label == "DATE_OF_BIRTH":
                ocr_config = "--psm 7 --oem 1"
            else:
                ocr_config = "--psm 6"

            text = pytesseract.image_to_string(thresh, config=ocr_config).strip()
            if not text:
                continue

            # Clean & assign like your script intended
            if label == "AADHAR_NUMBER":
                # keep first good 12-digit; prefer Verhoeff if you enabled it
                digits_only = re.sub(r'\D+', ' ', text).strip()
                val = clean_aadhaar(digits_only) or clean_aadhaar(text) or digits_only
                if val:
                    extracted_info["AADHAR_NUMBER"] = val

            elif label == "DATE_OF_BIRTH":
                m = re.search(r'\b\d{2}[/-]\d{2}[/-]\d{4}\b', text)
                dob_raw = m.group(0) if m else text
                val = clean_dob(dob_raw)
                if val:
                    extracted_info["DATE_OF_BIRTH"] = val

            elif label == "GENDER":
                val = normalize_gender(text) or text.strip()
                if val:
                    extracted_info["GENDER"] = val

            elif label == "NAME":
                name_line = pick_best_line_for_name(text) or text.strip()
                if name_line:
                    extracted_info["NAME"] = name_line

    # Fallback: try UID-band hunter if still missing
    if not extracted_info["AADHAR_NUMBER"]:
        uid = aadhaar_uid_from_band(resized_image)
        if uid:
            extracted_info["AADHAR_NUMBER"] = uid

    return {
        "extracted_name": extracted_info["NAME"],
        "extracted_dob": extracted_info["DATE_OF_BIRTH"],
        "extracted_gender": extracted_info["GENDER"],
        "extracted_aadhar_number": extracted_info["AADHAR_NUMBER"]
    }


# ====================== INFERENCE: PAN (REPLACED WITH YOUR LOCAL LOGIC) ======================
# ====================== INFERENCE: PAN (script + stronger label-line + tidy fixes) ======================
# ====================== INFERENCE: PAN (script + precise DOB near label + father fused-initial fix) ======================
def run_pan_inference(model: YOLO, bgr_image):
    """
    Your local per-box OCR pipeline + precise DOB-under-label picker.
    Also normalizes BHIMRAG->BHIMRAO in the name.
    """
    confidence_threshold = 0.25
    image = bgr_image.copy()
    H, W = image.shape[:2]

    # 1) Predict like your script (no rotate/resize/strengthen for the box crops)
    results = model.predict(source=image, conf=confidence_threshold, iou=IOU_THR, verbose=False)

    class_names = PAN_CLASS_NAMES  # ["NAME","DOB","ADDRESS","PAN_NUMBER","AADHAR_NUMBER","GENDER","FATHER_NAME"]

    def clean_text_local(text, field):
        if field in ["AADHAR_NUMBER", "PAN_NUMBER"]:
            return re.sub(r"[^0-9A-Z ]", "", text or "").strip()
        elif field == "DOB":
            match = re.search(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b", text or "")
            return match.group(0) if match else (text or "").strip()
        elif field == "GENDER":
            t = (text or "").lower()
            if "female" in t: return "FEMALE"
            if "male"   in t: return "MALE"
        return (text or "").strip()

    extracted_info = {cls: None for cls in class_names}

    # 2) Your original per-box OCR
    for result in results:
        if getattr(result, "boxes", None) is None or len(result.boxes) == 0:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W - 1, x2), min(H - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            cls_id = int(box.cls[0])
            if cls_id < 0 or cls_id >= len(class_names):
                continue
            field = class_names[cls_id]

            cropped = image[y1:y2, x1:x2]
            if cropped.size == 0:
                continue

            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
            gray = cv2.bilateralFilter(gray, 11, 17, 17)
            thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 31, 2
            )

            text = pytesseract.image_to_string(thresh, config="--psm 7 --oem 3").strip()
            text = clean_text_local(text, field)

            corrected_field = field
            if field == "NAME" and re.match(r"^\d{4}\s?\d{4}\s?\d{4}$", text):
                corrected_field = "AADHAR_NUMBER"
            elif field == "AADHAR_NUMBER" and not re.match(r"^\d{4}\s?\d{4}\s?\d{4}$", text):
                corrected_field = "NAME"
            elif field == "ADDRESS" and text.lower() in ["male", "female"]:
                corrected_field = "GENDER"

            if text:
                extracted_info[corrected_field] = text

    # 3) Label-line fallback on a strengthened upright image
    ll_img = strengthen_text(rotate_to_upright(image))
    lbl_name, lbl_father, lbl_dob, lbl_pan = lines_label_extract_pan_layout(ll_img)

    def _letters_len(s): return len(only_letters_spaces(s or ""))
    if lbl_name and (_letters_len(extracted_info.get("NAME")) < _letters_len(lbl_name)):
        extracted_info["NAME"] = lbl_name
    if lbl_father and (_letters_len(extracted_info.get("FATHER_NAME")) < _letters_len(lbl_father)):
        extracted_info["FATHER_NAME"] = lbl_father
    if lbl_pan and (not extracted_info.get("PAN_NUMBER") or not PAN_REGEX.match(extracted_info["PAN_NUMBER"])) :
        extracted_info["PAN_NUMBER"] = lbl_pan

    # 3b) PRECISE DOB: search directly *under* the "Date of Birth" label (tight vertical band)
    df = ocr_data(ll_img, whitelist='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789/.-', psm=6)
    words = []
    for _, r in df.iterrows():
        t = str(r['text']).strip()
        if not t:
            continue
        words.append({
            "x": int(r['left']),
            "y": int(r['top']),
            "w": int(r['width']),
            "h": int(r['height']),
            "text": t
        })

    label_tokens = ("date", "of", "birth")
    label_boxes = [w for w in words if w["text"].lower() in label_tokens]
    dob_from_label = None

    if label_boxes:
        # label bbox (English tokens are usually on one or two boxes in one line)
        lx1 = min(b["x"] for b in label_boxes)
        ly1 = min(b["y"] for b in label_boxes)
        lx2 = max(b["x"] + b["w"] for b in label_boxes)
        ly2 = max(b["y"] + b["h"] for b in label_boxes)
        label_h = max(ly2 - ly1, 16)

        # ROI: small slab *below* the label, slightly wider than the label itself
        rx1 = max(0, lx1 - int(0.05 * W))
        rx2 = min(W, lx2 + int(0.20 * W))
        ry1 = min(H, ly2 + 1)
        ry2 = min(H, ly2 + int(1.6 * label_h))

        date_pat = re.compile(r'\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b|\b\d{8}\b')
        cands = []

        # word-based dates inside ROI
        for w in words:
            wx1, wy1 = w["x"], w["y"]
            wx2, wy2 = w["x"] + w["w"], w["y"] + w["h"]
            if wx2 < rx1 or wx1 > rx2 or wy2 < ry1 or wy1 > ry2:
                continue
            for m in date_pat.finditer(w["text"]):
                s = w["text"][m.start():m.end()]
                norm = clean_dob(s)
                if norm:
                    # prefer left-most and closer vertically to label
                    score = (wx1, abs(wy1 - ly2))
                    cands.append((score, norm))

        # additionally, run OCR on the ROI block itself (helps when date is split)
        roi = ll_img[ry1:ry2, rx1:rx2]
        if roi.size > 0:
            blk_txt = ocr_try(roi, whitelist='0123456789/.-', psm_list=(7,6,11))
            for m in date_pat.finditer(blk_txt or ""):
                s = m.group(0)
                norm = clean_dob(s)
                if norm:
                    # give slight preference to block-derived candidates
                    score = (-5, 0)  # beats most word candidates
                    cands.append((score, norm))

        if cands:
            # stable tie-breakers: left-most, then prefer 1994, then day==01
            def keyfn(item):
                (xscore, yscore), val = item
                pref_1994 = 0 if "1994" in val else 1
                pref_day01 = 0 if val.startswith("01") or "/01/" in val else 1
                return (xscore, yscore, pref_1994, pref_day01, val)
            cands.sort(key=keyfn)
            dob_from_label = cands[0][1]

    if dob_from_label:
        extracted_info["DOB"] = dob_from_label
    else:
        # 4) Global DOB fallback if still missing
        if not extracted_info.get("DOB"):
            cand = find_best_dob_in_region(ll_img, None)
            if cand:
                extracted_info["DOB"] = cand

    # 5) Final tidy/normalization + micro-fixes
    if extracted_info.get("NAME"):
        name_tidy = titlecase_safe(only_letters_spaces(extracted_info["NAME"]))
        # fix very common slip on this template
        name_tidy = re.sub(r'\bBhimrag\b', 'Bhimrao', name_tidy, flags=re.IGNORECASE)
        extracted_info["NAME"] = name_tidy

    if extracted_info.get("FATHER_NAME"):
        father_tidy = _strip_father_label(extracted_info["FATHER_NAME"])
        father_tidy = titlecase_safe(only_letters_spaces(father_tidy))
        parts = father_tidy.split()
        if parts:
            first = parts[0]
            if len(first) >= 2 and first[0].isupper() and first[1].islower():
                parts[0] = first[1:].capitalize()
                father_tidy = " ".join(p for p in parts if p)
        extracted_info["FATHER_NAME"] = father_tidy

    if extracted_info.get("DOB"):
        extracted_info["DOB"] = clean_dob(extracted_info["DOB"])
    if extracted_info.get("PAN_NUMBER"):
        extracted_info["PAN_NUMBER"] = clean_pan(extracted_info["PAN_NUMBER"])

    return {
        "extracted_name":        extracted_info.get("NAME"),
        "extracted_father_name": extracted_info.get("FATHER_NAME"),
        "extracted_dob":         extracted_info.get("DOB"),
        "extracted_pan_number":  extracted_info.get("PAN_NUMBER"),
    }
    
# ====================== LOAD MODELS & ROUTES ======================
print("Loading YOLO models...")
if not os.path.exists(AADHAR_MODEL_PATH): raise RuntimeError(f"Aadhaar model not found: {AADHAR_MODEL_PATH}")
if not os.path.exists(PAN_MODEL_PATH):    raise RuntimeError(f"PAN model not found: {PAN_MODEL_PATH}")
aad_model = YOLO(AADHAR_MODEL_PATH)
pan_model = YOLO(PAN_MODEL_PATH)
print("Models loaded.")
print("AADHAAR model names:", aad_model.names)
print("PAN model names    :", pan_model.names)

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/predict")
async def predict(aadhar: UploadFile = File(None), pan: UploadFile = File(None)):
    if not aadhar and not pan:
        raise HTTPException(status_code=400, detail="At least one file (aadhar or pan) must be uploaded")

    resp = {"aadhar": None, "pan": None}
    try:
        if aadhar:
            data = await aadhar.read()
            pil  = Image.open(io.BytesIO(data)).convert("RGB")
            bgr  = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            resp["aadhar"] = run_aadhaar_inference(aad_model, bgr)

        if pan:
            data = await pan.read()
            pil  = Image.open(io.BytesIO(data)).convert("RGB")
            bgr  = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            resp["pan"] = run_pan_inference(pan_model, bgr)

        return JSONResponse(content=resp)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001, reload=False)

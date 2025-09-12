from __future__ import annotations
import os, re, json, shutil, subprocess, tempfile,hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm
from bs4 import BeautifulSoup
import fitz  # PyMuPDF
from PIL import Image, ImageOps, ImageDraw, ImageFont
import numpy as np
import random

USE_LATEXML = True                       # 建議 True
MIN_TOKEN_LEN = 2                        # 純文字最短字長
PADDING_PX = 4                           # 白邊
OUT_SIZE = (128, 128)                    # 最終統一尺寸
TRAIN_VAL_TEST = (0.8, 0.1, 0.1)         # 切分比例
RANDOM_SEED = 42
MAX_MATH_PER_DOC = 300                   # 每篇最多保留的公式數
MATH_BATCH = 100                         # 一次批次渲染幾個公式
DEDUP_PER_DOC = True 
MAX_SAMPLE = 300

@dataclass
class Item:    #最小單位
    kind: str  #類型(數學、文字)
    content: str    #內容
    doc_id: str     #檔名

def run(cmd: List[str], cwd: Optional[Path] = None, timeout: int = 30,check:bool = True)->int:  #統一呼叫 latexmlc、tectonic/pdflatex。
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout)
    if check and proc.returncode!=0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{proc.stdout}")
    return proc.returncode
    
def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

"""正規化.tex數學格式"""
def normalize_tex_marco(raw_text:str)->str:
    norm = raw_text
    norm = re.sub(r'\\beq\b',r'\\begin{equation}',norm)
    norm = re.sub(r'\\eeq\b',r'\\end{equation}',norm)
    norm = re.sub(r'\\beqa\b',r'\\begin{eqnarray}',norm)
    norm = re.sub(r'\\eeqa\b',r'\\end{eqnarray}',norm)
    norm = re.sub(r'\\eq\b',r'\\begin{equation}',norm)
    norm = re.sub(r'\\ee\b',r'\\end{equation}',norm)
    return norm

def safe_findall(pattern: str, text: str) -> list[str]:
        out = []
        for m in re.finditer(pattern, text, flags=re.S):
            try:
                out.append(m.group(1).strip())
            except Exception:
                continue
        return out


"""lateXML沒有math產出時，用regex"""
def fall_back_regex(text_src:str)->list[str]:
    maker = "<<<DOLLAR_ESC"
    tex_src_safe = text_src.replace(r"\$",maker)
    math_list:list[str] = []
    math_list+= safe_findall(r'\$\$(.+?)\$\$',tex_src_safe)     #處理 $$ $$
    math_list += safe_findall(r'\\\[(.+?)\\\]',tex_src_safe) #處理 \[ ]\
    math_list += safe_findall(r'\\\((.+?)\\\)',tex_src_safe) #處理 \( )\
    math_list += safe_findall(r'(?<!\$)\$(.+?)\$(?!\$)',tex_src_safe)  #處理 $ $

    envs = ["equation", "eqnarray", "align", "align\*", "gather", "gather\*"]
    for env in envs:
        pattern = rf'\\begin\{{{env}\}}(.+?)\\end\{{{env}\}}'
        math_list += safe_findall(pattern,tex_src_safe)
    # 去重、過濾空字串
    uniq = []
    seen = set()
    for s in math_list:
        s.replace(maker,r"\$")
        if s and s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq

def extract_latexml(tex_path: Path,logs_dir: Optional[Path] = None) -> List[Item]:
    logs_dir.mkdir(parents=True, exist_ok=True)

    DEDUP_PER_DOC = globals().get("DEDUP_PER_DOC", True)
    MIN_TOKEN_LEN = globals().get("MIN_TOKEN_LEN", 2)

    raw_tex = tex_path.read_text(encoding="utf-8",errors="ignore")
    norm_tex_src = normalize_tex_marco(raw_tex)
    items:List[Item] = []

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        html_path = td / "out.html"
        log_path = logs_dir / f"{tex_path.stem}.latexml.log"
        norm_tex_path = td / f"{tex_path.stem}_norm.tex"
        norm_tex_path.write_text(norm_tex_src, encoding="utf-8")

        cmd = [
            "latexmlc",
            "--preload=article.cls",
            "--preload=amsmath.sty",
            "--preload=amssymb.sty",
            "--preload=mathtools.sty",
            "--format=html5",
            f"--log={str(log_path)}",
            "--timeout=120",
            "--dest", str(html_path),
            str(norm_tex_path),
        ]

        rc = run(cmd,cwd=None,timeout=60,check=False)
        html = html_path.read_text(encoding="utf-8", errors="ignore") if html_path.exists() else ""
        soup = BeautifulSoup(html, "lxml") if html else None #解析HTML
    
    math_cnt = 0
    if soup:
        math_node = soup.find_all("math")
        for m in math_node: #抽取數學
            ann = m.find("annotation", attrs={"encoding": "application/x-tex"})
            if ann and ann.string:
                tex_str = ann.string.strip()
                if tex_str:
                    items.append(Item(kind="math", content=tex_str, doc_id=tex_path.stem))
                    math_cnt+=1
        #把 <math> 全移掉後抽純文字
        for tag in math_node:  
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9_\-]*", text)
        tokens = [t for t in tokens if len(t) >= MIN_TOKEN_LEN]
        for t in tokens:
            items.append(Item(kind="text", content=t, doc_id=tex_path.stem))
    
    if math_cnt == 0:
        fb_math = fall_back_regex(norm_tex_src)
        for s in fb_math:
            items.append(Item(kind="math",content=s,doc_id=tex_path.stem))
        text_simplified = re.sub(r"\\[a-zA-Z]+(\s*\{[^}]*\})*", " ", norm_tex_src)  # 砍常見命令
        text_simplified = re.sub(r"%.*", " ", text_simplified)                      # 去行註解
        text_simplified = re.sub(r"\s+", " ", text_simplified)
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9_\-]*", text_simplified)
        tokens = [t for t in tokens if len(t) >= MIN_TOKEN_LEN]
        for t in tokens:
            items.append(Item(kind="text", content=t, doc_id=tex_path.stem))

    #單篇去重
    if DEDUP_PER_DOC:
        seen: set[tuple[str, str]] = set()
        uniq: List[Item] = []
        for it in items:
            key = (it.kind, it.content)
            if key not in seen:
                seen.add(key)
                uniq.append(it)
        items = uniq

    math_n = sum(1 for it in items if it.kind == "math")
    text_n = sum(1 for it in items if it.kind == "text")
    print(f"[DEBUG] {tex_path.name}: math={math_n}, text={text_n} (dedup={DEDUP_PER_DOC}, max_math={MAX_MATH_PER_DOC})")
    return items

# --- Batch 渲染數學公式 ---
FONT = ImageFont.load_default()

def render_text_token(token: str, out_path: Path):
    img = Image.new("L", OUT_SIZE, 255)
    draw = ImageDraw.Draw(img)
    try:
        bbox = draw.textbbox((0, 0), token, font=FONT)   # Pillow >= 10
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except AttributeError:
        w, h = draw.textsize(token, font=FONT)           # 舊版 Pillow
    draw.text(((OUT_SIZE[0]-w)//2, (OUT_SIZE[1]-h)//2), token, fill=0, font=FONT)
    img.save(out_path)

"""批次渲染公式"""
def render_math_batch(math_list: List[str], outs: List[Path]):
    assert len(math_list) == len(outs)
    preamble = r"""\documentclass[preview,border=0pt]{standalone}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage[T1]{fontenc}
\begin{document}
"""
    body = "\n\\newpage\n".join(f"${m}$" for m in math_list) #把m個公式用 \newpage 分頁，組成一份 LaTeX 原始碼
    tex_src = preamble + body + "\n\\end{document}\n"

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tex_path = td / "batch.tex"
        pdf_path = td / "batch.pdf"
        tex_path.write_text(tex_src, encoding="utf-8") 

        compiler = shutil.which("tectonic") or shutil.which("pdflatex")#優先用 tectonic
        if compiler.endswith("pdflatex"):
            run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", str(tex_path)],
                timeout=120)
        else:
            run(["tectonic", str(tex_path)], timeout=120)
            
        doc = fitz.open(str(pdf_path))
        for i, out in enumerate(outs):
            page = doc[i]  #頁面
            pix = page.get_pixmap(matrix=fitz.Matrix(3, 3), alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L") #灰階圖
            img = ImageOps.autocontrast(img)                                                #自動調整對比度
            arr = np.array(img)                                                             #存成陣列
            mask = arr < 250                                                                #限定250*250範圍
            if mask.any():
                ys, xs = np.where(mask)
                img = img.crop((xs.min(), ys.min(), xs.max()+1, ys.max()+1))
            img = ImageOps.expand(img, border=PADDING_PX, fill=255)                         #填滿255*255
            img.thumbnail((OUT_SIZE[0]-2*PADDING_PX, OUT_SIZE[1]-2*PADDING_PX), Image.BICUBIC)
            canvas = Image.new("L", OUT_SIZE, 255)
            canvas.paste(img, ((OUT_SIZE[0]-img.width)//2, (OUT_SIZE[1]-img.height)//2))
            canvas.save(out)

# --- 文字 token 用 PIL 畫 ---
FONT = ImageFont.load_default()

def atom_path(atoms_dir: Path, kind: str, token: str) -> Path: #快取檔名
    return atoms_dir / kind / f"{sha1(kind + '::' + token)}.png"


def build_dataset(tex_root: Path, out_root: Path):
    random.seed(RANDOM_SEED)
    out_root.mkdir(parents=True, exist_ok=True)
    

    atoms_dir = out_root / "_atoms"
    (atoms_dir / "math").mkdir(parents=True, exist_ok=True)
    (atoms_dir / "text").mkdir(parents=True, exist_ok=True)
    logs_dir = out_root / "_logs"            # 收所有 .latexml.log
    logs_dir.mkdir(exist_ok=True)

    cache_file = out_root / "_cache_token2png.json"
    token2png: Dict[str, str] = {}
    if cache_file.exists():
        token2png = json.loads(cache_file.read_text("utf-8"))

    tex_files =sorted( [p for p in tex_root.rglob("*.tex")])[:300] #列出前300筆.tex檔
    tmp_dir = out_root / "_tmp"
    tmp_dir.mkdir(exist_ok=True)

    all_pngs: List[Tuple[str, str, str]] = []
    for tex in tqdm(tex_files, desc="Parsing LaTeX"):
        try:
            items = extract_latexml(tex, logs_dir) if USE_LATEXML else []
        except Exception as e:
            print(f"[WARN] LaTeXML failed on {tex.name}: {e}")
            continue
        
        text_new: List[Tuple[str, Path]] = []   
        math_new: List[Tuple[str, Path]] = []
        
        text_outs: List[Tuple[str, Path]] = []
        math_outs: List[Tuple[str, Path]] = []  #輸出的臨時檔

        # 分成文字與數學
        for k, it in enumerate(items):
            sub = it.kind #類型
            out_png_tmp = tmp_dir / f"{tex.stem}_{sub}_{k:05d}.png"
            key = f"{sub}::{it.content}"
            # 快取命中 → 複製
            if key in token2png and Path(token2png[key]).exists():
                shutil.copy(token2png[key], out_png_tmp)
                (text_outs if sub == "text" else math_outs).append((it.content, out_png_tmp))
            else:
                # 尚未渲染 → 暫存到 new 清單
                (text_new if sub == "text" else math_new).append((it.content, out_png_tmp))

        # 文字新 token：直接 PIL 畫，並寫入快取 atoms
        for token, out_tmp in text_new:
            try:
                cache_png = atom_path(atoms_dir, "text", token)
                if not cache_png.exists():
                    render_text_token(token, cache_png)
                shutil.copy(cache_png, out_tmp)
                token2png[f"text::{token}"] = str(cache_png)
                text_outs.append((token, out_tmp))
            except Exception as e:
                print(f"[WARN] text render failed ({tex.name}): {e}")

        # 數學新 token：批次渲染，並寫入快取 atoms
        for i in range(0, len(math_new), MATH_BATCH):
            batch = math_new[i:i+MATH_BATCH]
            tokens = [t for t, _ in batch]
            outs_tmp = [p for _, p in batch]
            try:
                # 先渲染到暫存，再 copy 到 atoms 並登記快取
                render_math_batch(tokens, outs_tmp)
                for token, out_tmp in batch:
                    cache_png = atom_path(atoms_dir, "math", token)
                    if not cache_png.exists():
                        shutil.copy(out_tmp, cache_png)
                    token2png[f"math::{token}"] = str(cache_png)
                    math_outs.append((token, out_tmp))
            except Exception as e:
                print(f"[WARN] batch render failed ({tex.name} math {i}): {e}")

        # 把本篇的臨時輸出併到 all_pngs
        for token, out_tmp in text_outs:
            all_pngs.append((str(out_tmp), "text", token))
        for token, out_tmp in math_outs:
            all_pngs.append((str(out_tmp), "math", token))

        # 增量存快取（防中途中斷）
        cache_file.write_text(json.dumps(token2png, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- 資料分割 ---
    random.shuffle(all_pngs)
    n = len(all_pngs)
    n_train = int(n*TRAIN_VAL_TEST[0])
    n_val = int(n*TRAIN_VAL_TEST[1])
    splits = {
        "train": all_pngs[:n_train],
        "val":   all_pngs[n_train:n_train+n_val],
        "test":  all_pngs[n_train+n_val:],
    }

    manifests = {}
    for split, items in splits.items():
        for label in {"math", "text"}:
            (out_root/split/label).mkdir(parents=True, exist_ok=True)
        manifest: List[Dict] = []
        for src, lab, text in items:
            dst_img = out_root / split / lab / Path(src).name
            shutil.move(src, dst_img)

            dst_txt = dst_img.with_suffix(".txt")
            dst_txt.write_text(text, encoding="utf-8")
            manifest.append({"path": str(dst_img), "label": lab, "text": text})
        mf_path = out_root / f"{split}_manifest.json"
        mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        manifests[split] = str(mf_path)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("Done. Manifests:", manifests)

if __name__ == "__main__":
    tex_root = Path("/mnt/c/Users/USER/rag_master/dataset/hep-th-2003/2003")
    out_root = Path("/mnt/c/Users/USER/rag_master/dataset/math_tex_data")
    build_dataset(tex_root, out_root)

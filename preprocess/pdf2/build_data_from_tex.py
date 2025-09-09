from __future__ import annotations
import os, re, json, shutil, subprocess, tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm
from bs4 import BeautifulSoup
import fitz  # PyMuPDF
from PIL import Image, ImageOps
import numpy as np
import random
import os, shutil

USE_LATEXML = True                       # 建議 True
MIN_TOKEN_LEN = 2                        # 純文字最短字長
PADDING_PX = 4                           # 白邊
OUT_SIZE = (128, 128)                    # 最終統一尺寸
TRAIN_VAL_TEST = (0.8, 0.1, 0.1)         # 切分比例
RANDOM_SEED = 42
TECTONIC = "tectonic"                    # 或改為絕對路徑
LATEXMLC = "latexmlc"

@dataclass
class Item:
    kind:str
    content:str
    doc_id:str

def run(cmd: List[str], cwd: Optional[Path] = None, timeout: int = 120):
    proc = subprocess.run(cmd,cwd=str(cmd) if cwd else None,stdout = subprocess.PIPE, stderr=subprocess.STDOUT,text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{proc.stdout}")

"""渲染token/公式成圖片"""
def tex_to_png(text :str,is_math:bool,out_path:Path):
    preamble = r"""\documentclass[preview,border=0pt]{standalone}
                \usepackage{amsmath,amssymb,amsfonts}
                \usepackage[T1]{fontenc}
                \begin{document}
                """  #latex文件前導

    if is_math:
        body = f"S{text}"
    else:
        body = text
    
    tex_src = preamble + body + "\n\\end{document}\n"

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tex_path = td/"unit.tex"
        pdf_path = td / "unit.pdf"
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(tex_src)
        
        # 1) LaTeX→PDF
        run([TECTONIC,"--keep-logs","--outdir",str(td),str(tex_path)])
        if not pdf_path.exists():
            raise RuntimeError("PDF not generated")
        
        # 2) PDF→PNG（用 PyMuPDF）
        doc = fitz.open(str(pdf_path))
        page = doc[0]
        zoom = 3.0
        mat = fitz.Matrix(zoom,zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L")

        # 3) 去外圍空白 + 固定 padding
        img = ImageOps.autocontrast(img)

        arr = np.array(img)
        mask = arr < 250
        if mask.any():
            ys, xs = np.where(mask)
            img = img.crop((xs.min(), ys.min(), xs.max()+1, ys.max()+1))
        # 固定白邊
        img = ImageOps.expand(img, border=PADDING_PX, fill=255)
        # 統一大小（等比縮放，居中貼到目標大小）
        img.thumbnail((OUT_SIZE[0]-2*PADDING_PX, OUT_SIZE[1]-2*PADDING_PX), Image.BICUBIC)
        canvas = Image.new("L", OUT_SIZE, 255)
        ox = (OUT_SIZE[0]-img.width)//2
        oy = (OUT_SIZE[1]-img.height)//2
        canvas.paste(img, (ox, oy))
        canvas.save(out_path)

"""用 LaTeXML 轉 HTML 後抽 math + text tokens"""
def extract_latexml(tex_path:Path)->List[Item]:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        html_path = td / "out.html"
        # 轉 HTML5，內含 <math> 與 <annotation encoding="application/x-tex">
        run([LATEXMLC, "--preload=amsmath.sty", "--format=html5",
     "--dest", str(html_path), str(tex_path)], cwd=None, timeout=180)
        html = html_path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "lxml")

    # 1) 抽數學（取 TeX 註解; 沒有就跳過）
    items: List[Item] = []
    for m in soup.find_all("math"):
        ann = m.find("annotation", attrs={"encoding":"application/x-tex"})
        if ann and ann.string:
            items.append(Item(kind="math", content=ann.string.strip(), doc_id=tex_path.stem))

    # 2) 抽純文字：把所有 <math> 先移除，再取 body 文字、切詞
    for tag in soup.find_all("math"):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    # 粗略 token：英文單詞/變數；你也可換成更精細的分詞器
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9_\-]*", text)
    tokens = [t for t in tokens if len(t) >= MIN_TOKEN_LEN]
    for t in tokens:
        items.append(Item(kind="text", content=t, doc_id=tex_path.stem))

    return items

def build_dataset(tex_root:Path,out_root:Path):
    random.seed(RANDOM_SEED)
    out_root.mkdir(parents=True, exist_ok=True)
    all_pngs: List[Tuple[str, str]] = [] 

    tex_files = [p for p in tex_root.rglob("*.tex")]
    if not tex_files:
        raise SystemExit(f"No tex found under {tex_root}")
    tmp_dir = out_root / "_tmp"
    tmp_dir.mkdir(exist_ok=True)

    for tex in tqdm(tex_files,desc="Parsing latex"):
        try:
            items = extract_latexml(tex) if USE_LATEXML else []
        except Exception as e:
            print(f"[WARN] LaTeXML failed on {tex.name}: {e}")
            continue

        for k,it in enumerate(items):
            sub = "math" if it.kind=="math" else "text"

            out_png = tmp_dir /f"{tex.stem}_{sub}_{k:05d}.png"
            try:
                tex_to_png(it.content, is_math=(sub=="math"), out_png=out_png)
                all_pngs.append((str(out_png), sub))
            except Exception as e:
                print(f"[WARN] render failed ({tex.name} #{k}): {e}")
    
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
        for label in {"math","text"}:
            (out_root/split/label).mkdir(parents = True,exist_ok=True)
        manifest: List[Dict] = []
        for src, lab in items:
            dst = out_root / split / lab / Path(src).name
            shutil.move(src, dst)
            manifest.append({"path": str(dst), "label": lab})
        mf_path = out_root / f"{split}_manifest.json"
        mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        manifests[split] = str(mf_path)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("Done. Manifests:", manifests)

def which_or_die(exe_env_key: str, default_name: str, install_hint: str) -> str:
    """
    讀環境變數 EXE 路徑，沒有就用系統 PATH 尋找；找不到就報出清楚訊息。
    用法：LATEXMLC = which_or_die("LATEXMLC", "latexmlc", "安裝 LaTeXML，或設定環境變數 LATEXMLC=.../latexmlc.exe")
    """
    cand = os.getenv(exe_env_key, default_name)
    p = shutil.which(cand)
    if p is None:
        raise RuntimeError(f"找不到執行檔：{cand}\n{install_hint}")
    return p

LATEXMLC = which_or_die(
    "LATEXMLC", "latexmlc",
    "請先安裝 LaTeXML；Windows 建議：安裝 Strawberry Perl → 在 CPAN 裝 LaTeXML，或用 WSL `sudo apt-get install latexml`。"
)
TECTONIC = which_or_die(
    "TECTONIC", "tectonic",
    "請安裝 Tectonic；Windows 可用 winget 或到官網下載，安裝後確保 `tectonic -V` 可執行。"
)


if __name__ == "__main__":
    tex_root = Path(r"C:\Users\USER\rag_master\dataset\hep-th-2003\2003") 
    out_root = Path(r"C:\Users\USER\rag_master\dataset\math_tex_data")
    build_dataset(tex_root,out_root)
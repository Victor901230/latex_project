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

USE_LATEXML = True
MIN_TOKEN_LEN = 2
PADDING_PX = 4
OUT_SIZE = (128, 128)
TRAIN_VAL_TEST = (0.8, 0.1, 0.1)
RANDOM_SEED = 42
MAX_MATH_PER_DOC = 300
MATH_BATCH = 100
ONLY_FIRST_N_TEX = 300  # 只跑前 300 篇
LATEXMLC = "latexmlc"   # 需可執行
TECTONIC = shutil.which("tectonic") or "/snap/bin/tectonic"

FORBIDDEN_RE = re.compile(
    r"(\\newcommand|\\renewcommand|\\def|\\edef|\\gdef|\\write|\\openout|\\input|\\include|\\usepackage|\\catcode|\\csname|\\endcsname|\\loop|\\repeat|\\read|\\verbatim|\\special|\\immediate|\\openin|\\closein|\\write18)",
    re.IGNORECASE,
)

ALLOWED_ENVS = {
    "equation", "equation*", "align", "align*", "aligned",
    "gather", "gather*", "multline", "multline*", "eqnarray",
    "split"
}

PREAMBLE = r"""\documentclass[preview,border=0pt]{standalone}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage[T1]{fontenc}
\begin{document}
"""

@dataclass
class Item:
    kind: str   # "math" / "text"
    content: str
    doc_id: str

def run(cmd: List[str], cwd: Optional[Path] = None, timeout: int = 30,check:bool = True)->int:  #統一呼叫 latexmlc、tectonic/pdflatex。
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout)
    if check and proc.returncode!=0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{proc.stdout}")
    return proc.returncode
    
def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

def mk_workdir_for_tectonic() -> Path:
    root = Path.home() / ".cache" / "tex_tmp"
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=str(root)))

"""正規化.tex數學格式"""
def normalize_tex_marco(s:str)->str:
    return re.sub(r"\s+\n", "\n", s).strip()

def prepare_math_body(math_src: str) -> tuple[bool, str, str]:
    raw = math_src.strip()
    if not raw:
        return (False, "", "empty")
    s = re.sub(r"(?<!\\)%.*$", "", raw, flags=re.MULTILINE).strip()
    s = normalize_tex_marco(s)
    if FORBIDDEN_RE.search(s):
        return None

    if "#" in s:
        return None
    # $..$
    if re.fullmatch(r"\$.*\$", s, flags=re.DOTALL):
        s = s[1:-1].strip()
    # \(..\)
    m = re.fullmatch(r"\\\((.*)\\\)", s, flags=re.DOTALL)
    if m:
        s = m.group(1).strip()
    #  \[..\]
    m = re.fullmatch(r"\\\[(.*)\\\]", s, flags=re.DOTALL)
    if m:
        s = m.group(1).strip()
    if "\\begin{" in s and "\\end{" in s:
        env = re.findall(r"\\begin\{([A-Za-z*]+)\}", s)
        if not env:
            return None
        if any(e not in ALLOWED_ENVS for e in env):
            return None
        return s  

    return s or None

def wrap_body(clean_src: str) -> str:
    t = clean_src.lstrip()
    if t.startswith("\\begin{"):
        return t
    return f"${clean_src}$"

def pdf_page_to_png(pdf_path: Path, page_index: int, out_path: Path):
    doc = fitz.open(str(pdf_path))
    page = doc[page_index]
    pix = page.get_pixmap(matrix=fitz.Matrix(3.0, 3.0), alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L")
    img = ImageOps.autocontrast(img)

    arr = np.array(img)
    mask = arr < 250
    if mask.any():
        ys, xs = np.where(mask)
        img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

    img = ImageOps.expand(img, border=PADDING_PX, fill=255)
    # 統一大小（等比縮放，居中）
    img.thumbnail((OUT_SIZE[0] - 2 * PADDING_PX, OUT_SIZE[1] - 2 * PADDING_PX), Image.BICUBIC)
    canvas = Image.new("L", OUT_SIZE, 255)
    ox = (OUT_SIZE[0] - img.width) // 2
    oy = (OUT_SIZE[1] - img.height) // 2
    canvas.paste(img, (ox, oy))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)

def compile_tex_to_pdf(tex_src: str, out_dir: Path, jobname: str = "unit") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_path = out_dir / f"{jobname}.tex"
    pdf_path = out_dir / f"{jobname}.pdf"
    tex_path.write_text(tex_src, encoding="utf-8")

    run([TECTONIC, "--keep-logs", "--outdir", str(out_dir), str(tex_path)], cwd=None, timeout=90)
    if not pdf_path.exists():
        raise RuntimeError(f"PDF not produced: {pdf_path}")
    return pdf_path


def extract_latexml(tex_path: Path, logs_dir: Optional[Path] = None, dedup_per_doc: bool = True) -> List[Item]:
    if logs_dir:
        logs_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        html_path = td / "out.html"
        log_path = (logs_dir / f"{tex_path.stem}.latexml.log") if logs_dir else None
        cmd = [
            LATEXMLC,
            "--preload=amsmath.sty",
            "--format=html5",
            "--dest", str(html_path),
            tex_path.name
        ]
        if log_path:
            cmd.insert(1, f"--log={str(log_path)}")
        run(cmd, cwd=tex_path.parent, timeout=180)
        html = html_path.read_text(encoding="utf-8", errors="ignore")

    soup = BeautifulSoup(html, "lxml")
    items: List[Item] = []

    # 數學
    for m in soup.find_all("math"):
        ann_tex = None
        for enc in ("application/x-tex", "TeX", "application/x-latex"):
            ann = m.find("annotation", attrs={"encoding": enc})
            if ann:
                ann_tex = ann.get_text(strip=True)
                if ann_tex:
                    break
        # 落空就用 <math> 內文（最末路的 fallback）
        if not ann_tex:
            ann_tex = m.get_text(" ", strip=True)

        if ann_tex:
            items.append(Item(kind="math", content=ann_tex, doc_id=tex_path.stem))

    # 文字：移除 math 再取 body
    for tag in soup.find_all("math"):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9_\-]*", text)
    tokens = [t for t in tokens if len(t) >= MIN_TOKEN_LEN]
    for t in tokens:
        items.append(Item(kind="text", content=t, doc_id=tex_path.stem))

    if dedup_per_doc:
        seen = set()
        uniq: List[Item] = []
        for it in items:
            key = (it.kind, it.content)
            if key not in seen:
                seen.add(key)
                uniq.append(it)
        items = uniq

    # 限制每篇數學上限
    m_cnt = 0
    trimmed: List[Item] = []
    for it in items:
        if it.kind == "math":
            if m_cnt < MAX_MATH_PER_DOC:
                trimmed.append(it)
                m_cnt += 1
        else:
            trimmed.append(it)

    print(f"[DEBUG] {tex_path.name}: math_found={sum(1 for x in trimmed if x.kind=='math')}, text={sum(1 for x in trimmed if x.kind=='text')}")
    return trimmed

"""渲染文字圖"""
def render_text_token(token: str, out_path: Path):
    img = Image.new("L", OUT_SIZE, 255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    try:
        bbox = draw.textbbox((0, 0), token, font=font)   # Pillow >= 10
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except AttributeError:
        w, h = draw.textsize(token, font=font)           # 舊版 Pillow
    draw.text(((OUT_SIZE[0]-w)//2, (OUT_SIZE[1]-h)//2), token, fill=0, font=font)
    img.save(out_path)

"""批次渲染公式"""
def render_math_batch(math_list: List[str], outs: List[Path], logs_dir: Optional[Path] = None):
    assert len(math_list) == len(outs)
    cleaned: List[Tuple[str, Path]] = []
    for src, outp in zip(math_list, outs):
        clean = prepare_math_body(src)
        if clean:
            cleaned.append((clean, outp))

    if not cleaned:
        return 0

    bodies = [wrap_body(c) for c, _ in cleaned]
    body = "\n\\newpage\n".join(bodies)
    tex_src = PREAMBLE + body + "\n\\end{document}\n"

    td = mk_workdir_for_tectonic()
    ok = 0
    try:
        pdf = compile_tex_to_pdf(tex_src, td, jobname="batch")
        for i, (_, outp) in enumerate(cleaned):
            try:
                pdf_page_to_png(pdf, i, outp)
                ok += 1
            except Exception as e:
                if logs_dir:
                    (logs_dir / "render_batch_errors.log").open("a", encoding="utf-8").write(f"{e}\n")
        return ok
    except Exception as e:
        if logs_dir:
            (logs_dir / "render_batch_errors.log").open("a", encoding="utf-8").write(f"{e}\n")
        return 0
    finally:
        shutil.rmtree(td, ignore_errors=True)

"""單獨渲染公式"""          
def render_math_single(math_src: str, out_path: Path, logs_dir: Optional[Path] = None):
    clean = prepare_math_body(math_src)
    if not clean:
        # 不安全或空白
        return False
    body = wrap_body(clean)
    tex_src = PREAMBLE + body + "\n\\end{document}\n"

    td = mk_workdir_for_tectonic()
    try:
        pdf = compile_tex_to_pdf(tex_src, td, jobname="unit")
        pdf_page_to_png(pdf, 0, out_path)
        return True
    except Exception as e:
        if logs_dir:
            (logs_dir / "render_single_errors.log").open("a", encoding="utf-8").write(f"{e}\n")
        return False
    finally:
        shutil.rmtree(td, ignore_errors=True)
    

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
    grand_total_math_ok = 0
    grand_total_math_skipped = 0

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
        
        math_found = sum(1 for it in items if it.kind == "math")
        math_skipped = 0
        math_ok = 0
        # 分成文字與數學
        for k, it in enumerate(items):
            sub = it.kind #類型
            out_png_tmp = tmp_dir / f"{tex.stem}_{sub}_{k:05d}.png"
            key = f"{sub}::{it.content}"
            
            if sub == "math":
                if not prepare_math_body(it.content):
                    math_skipped += 1
                    continue

            # 快取命中 → 複製
            if key in token2png and Path(token2png[key]).exists():
                shutil.copy(token2png[key], out_png_tmp)
                (text_outs if sub == "text" else math_outs).append((it.content, out_png_tmp))
                if sub =="math":
                    math_ok+=1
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
            ok_in_batch = 0
            try:
                ok_in_batch = render_math_batch(tokens, outs_tmp, logs_dir=logs_dir)
                # 單筆備援：只對尚未產生的檔做
                for token, out_tmp in batch[:ok_in_batch]:
                    cache_png = atom_path(atoms_dir, "math", token)
                    if not cache_png.exists():
                        shutil.copy(out_tmp, cache_png)
                    token2png[f"math::{token}"] = str(cache_png)
                    math_outs.append((token, out_tmp))
                math_ok += ok_in_batch

                # 剩下沒成功的用 single fallback
                if ok_in_batch < len(batch):
                    rest = batch[ok_in_batch:]
                    for token, out_tmp in rest:
                        if render_math_single(token, out_tmp, logs_dir=logs_dir):
                            cache_png = atom_path(atoms_dir, "math", token)
                            if not cache_png.exists():
                                shutil.copy(out_tmp, cache_png)
                            token2png[f"math::{token}"] = str(cache_png)
                            math_outs.append((token, out_tmp))
                            math_ok += 1
                        else:
                            math_skipped += 1
            except Exception as e:
                print(f"[WARN] batch render failed ({tex.name} math {i}): {e}")
                for token, out_tmp in batch:
                    if render_math_single(token, out_tmp, logs_dir=logs_dir):
                        cache_png = atom_path(atoms_dir, "math", token)
                        if not cache_png.exists():
                            shutil.copy(out_tmp, cache_png)
                        token2png[f"math::{token}"] = str(cache_png)
                        math_outs.append((token, out_tmp))
                        math_ok += 1
                    else:
                        math_skipped += 1
        # 把本篇的臨時輸出併到 all_pngs
        for token, out_tmp in text_outs:
            all_pngs.append((str(out_tmp), "text", token))
        for token, out_tmp in math_outs:
            all_pngs.append((str(out_tmp), "math", token))

        # 增量存快取（防中途中斷）
        cache_file.write_text(json.dumps(token2png, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[STATS] {tex.name} | math_found={math_found}, skipped={math_skipped}, ok={math_ok}")
        grand_total_math_ok += math_ok
        grand_total_math_skipped += math_skipped
    print(f"[TOTAL] math_ok={grand_total_math_ok}, math_skipped={grand_total_math_skipped}, total_samples={len(all_pngs)}")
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

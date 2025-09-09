from __future__ import annotations
import cv2
import numpy as np
from pdf2image import convert_from_path
from PIL import Image
from tqdm import tqdm
from pathlib import Path
from typing import Tuple, Optional
import fitz 

"""把 PDF 轉為 PIL Images 清單"""
def load_pdf(doc):
    pages_dict = {}
    for i,pages in enumerate(doc,start=1):
        zoom = 3.0
        mat = fitz.Matrix(zoom,zoom)
        pix = pages.get_pixmap(matrix=mat,alpha=False)
        img = Image.frombytes("RGB",[pix.width,pix.height],pix.samples)
        pages_dict[i] = img 
    return pages_dict

"""PIL 轉灰階 numpy（uint8, 0~255）"""
def pil_to_gray(pil_img:Image.Image) ->np.ndarray:
    return np.array(pil_img.convert("L"))

"""Otsu 二值化，回傳白底(255)/黑字(0)影像"""
def binary_otsu(gray:np.ndarray) ->np.ndarray:
    _,bw = cv2.threshold(gray,0 , 255 ,cv2.THRESH_BINARY+cv2.THRESH_OTSU) #統一白底黑字
    if(bw==0).sum()>(bw==255).sum():
        bw = 255 - bw

    return bw

"""計算投影剖面，axis=0 垂直（對每一欄求黑畫素數），axis=1 水平（對每一行求黑畫素數"""
def projection_profile_cut(bw:np.ndarray,axis =0):
    binary = (255-bw) // 255 #0、1向量化
    profile = np.sum(binary,axis=axis).astype(float)
    return profile

"""簡單移動平均平滑，避免雜訊（奇數窗）"""
def smooth_profile(profile:np.ndarray,window: int =31)->np.ndarray:
    window = max(3,window | 1)
    kernel = np.ones(window,dtype=float)/window
    return np.convolve(profile, kernel, mode="same")

"""依垂直投影剖面判斷單欄/雙欄，並回傳分割線位置"""
def find_double_split(v_profile:np.ndarray,smooth_window: int =41,min_col_width:float=0.2,valley_rel_height: float = 0.35) ->Tuple[int,Optional[int]]:
    p = smooth_profile(v_profile,smooth_window)
    W = len(p)
    if(W<10): return 1,None

    margin = int(W*0.05) #取5%當邊界，省略
    left_region = p[margin:W//2]
    right_region = p[W//2:W-margin]
    
    if right_region.size==0 or left_region.size==0 : return 1,None

    left_peak = margin+int(np.argmax(left_region))
    right_peak = W//2 +int(np.argmax(right_region))
    if(right_peak<= left_peak): return 1,None

    # 在兩峰之間找最低谷
    valley_idx_rel = int(np.argmin(p[left_peak:right_peak]))
    valley = left_peak+valley_idx_rel

    peak_height = max(p[left_peak], p[right_peak])
    valley_height = p[valley]

    #深谷
    rel = valley_height / (peak_height + 1e-6)
    #左右欄寬度
    min_col_w = int(W*min_col_width)
    condition_width = (left_peak > min_col_w) and ((W - right_peak) > min_col_w)

    is_double = (rel<valley_rel_height) and condition_width

    return (2,valley) if is_double else(1,None)

""" 在單一「欄」影像內，找出每一行的 y 範圍 (y0,y1)"""
def find_line_box(bw_col:np.ndarray,smooth_window: int = 21,thres_frac: float = 0.15,min_line_height: int = 8,min_gap:int = 8)->list[Tuple[int,int]]:
    h , w = bw_col.shape
    h_profile = projection_profile_cut(bw_col,axis=1)
    h_profile_s = smooth_profile(h_profile,window=smooth_window)

    thres = max(3.0,h_profile_s.max()*thres_frac)
    mask = h_profile_s > thres

    boxes : list[Tuple[int,int]] =[]
    in_run = False
    y0 = 0
    for y, on in enumerate(mask):
        if on and not in_run:
            in_run = True
            y0 = y
        elif (not on) and in_run:
            in_run = False
            y1 = y
            if y1-y0 >=min_line_height:
                if boxes and (y0 - boxes[-1][1] < min_gap):
                    boxes[-1] = (boxes[-1][0], y1)
                else:
                    boxes.append((y0, y1))
    if in_run:
        y1 = h
        if y1 - y0 >= min_line_height:
            if boxes and (y0 - boxes[-1][1] < min_gap):
                boxes[-1] = (boxes[-1][0], y1)
            else:
                boxes.append((y0, y1))
    return boxes 

"""在 BGR 影像上畫垂直分割線（除錯用）"""
def draw_split_line(bgr: np.ndarray, x: int, color=(0, 0, 255), thickness=2) -> np.ndarray:
    out = bgr.copy()
    cv2.line(out, (x, 0), (x, out.shape[0] - 1), color, thickness)
    return out

# ========= 視覺化 =========
def draw_split_line(bgr:np.ndarray,x:int,color = (0,0,255),thickness = 2)->np.ndarray:
    out = bgr.copy()
    cv2.line(out,(x,0),(x,out.shape[0]-1),color,thickness)
    return out

def draw_line_boxes(bgr: np.ndarray, x0: int, boxes: list[Tuple[int, int]],
                    color=(0, 255, 0), thickness=2) -> np.ndarray:
    out = bgr.copy()
    for (y0, y1) in boxes:
        cv2.rectangle(out, (x0, y0), (out.shape[1] - 1, y1), color, thickness)
    return out

"""兩張圖同高對齊"""
def concat_height(left_bgr:np.ndarray,right_bgr:np.ndarray,pad:int = 12)->np.ndarray:
    h1, w1 = left_bgr.shape[:2]
    h2, w2 = right_bgr.shape[:2]
    H = max(h1, h2)

    def resize_to_h(img,H):
        h,w = img.shape[:2]
        if h==H: return img
        scale = H/h
        return cv2.resize(img,(int(w*scale),H),interpolation=cv2.INTER_AREA)

    l = resize_to_h(left_bgr, H)
    r = resize_to_h(right_bgr, H)

    pad_block = np.full((H,pad,3),255,dtype=np.uint8)
    return np.hstack([l,pad_block,r])

"""把垂直投影剖面畫成一張寬度 width、與頁高相同的圖（白底、紅線）"""
def render_vertical_profile_image(v_profile: np.ndarray, height: int, width: int = 200) -> np.ndarray:
    
    H = height
    W = len(v_profile)
    # 正規化到 [0, width-1]
    p = v_profile.astype(float)
    p = (p - p.min()) / (p.max() - p.min() + 1e-6)
    x_vals = (p * (width - 1)).astype(int)
    img = np.full((H, width, 3), 255, np.uint8)
    # 每一列畫一點
    for x in range(W):
        y = int(H * x / W)  # 映射到垂直方向
    # 改為沿高度方向畫直線圖：用 resize trick 生成
    curve = (x_vals / (width - 1) * 255).astype(np.uint8)[None, :, None]
    curve_img = np.repeat(curve, repeats=H, axis=0)
    curve_img = np.repeat(curve_img, repeats=3, axis=2)
    curve_img = 255 - curve_img
    return curve_img

"""把水平投影剖面畫成一張高度 height、與頁寬相同的圖（白底、藍線）"""
def render_horizontal_profile_image(h_profile: np.ndarray, width: int, height: int = 200) -> np.ndarray:
    W = width
    H = height
    p = h_profile.astype(float)
    p = (p - p.min()) / (p.max() - p.min() + 1e-6)
    y_vals = (1.0 - p) * (H - 1)
    # 畫線
    img = np.full((H, W, 3), 255, np.uint8)
    pts = np.array([[x, int(y_vals[x])] for x in range(len(y_vals))], dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=False, color=(255, 0, 0), thickness=2)
    return img

def imwrite_safe(path: Path, img_bgr: np.ndarray) -> None:
    path = Path(path)
    ok = cv2.imwrite(str(path), np.ascontiguousarray(img_bgr))
    if not ok:
        # 用 PIL 備援（OpenCV 對某些 Unicode 路徑或非連續陣列可能失敗）
        if img_bgr.ndim == 3 and img_bgr.shape[2] == 3:
            pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        elif img_bgr.ndim == 2:
            pil = Image.fromarray(img_bgr)
        else:
            raise ValueError(f"Unsupported image shape: {img_bgr.shape}")
        pil.save(str(path))

def segment_page(pil_img:Image.Image,debug :bool = False)->dict[str,any]:
    gray = pil_to_gray(pil_img)
    otsu = binary_otsu(gray)

    #垂直剖面
    v_profile = projection_profile_cut(otsu,axis=0)
    ncol,split_x = find_double_split(v_profile)
    print(f"{ncol},{split_x}")
    H,W = otsu.shape
    #切分成單欄或雙欄
    if ncol ==1:
        col_range = [(0,W)]
    else:
        split_x = int(split_x)
        col_range = [(0, split_x), (split_x, W)]

    columns_out = []
    orig_bgr = cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    vis_bgr = orig_bgr.copy()

    for(x0,x1) in col_range:
        x0, x1 = int(x0), int(x1)
        col_img = otsu[:,x0:x1]
        line_boxes = find_line_box(col_img)

        columns_out.append({
            "x0": int(x0),
            "x1": int(x1),
            "lines": [(int(y0),int(y1)) for (y0,y1) in line_boxes]
        })  #儲存分界線

        cv2.rectangle(vis_bgr,(x0,0),(x1-1,H-1),(0,255,0),2)
        for (y0,y1) in line_boxes:
            cv2.rectangle(vis_bgr,(x0,y0),(x1-1,y1),(0,255,0),2)

    if ncol == 2 and split_x is not None:
        vis_bgr = draw_split_line(vis_bgr, split_x, color=(0, 0, 255), thickness=2)
    
    h_prof = projection_profile_cut(otsu,axis=1)

    return {
        "orig_bgr": orig_bgr,
        "ppc_bgr": vis_bgr,
        "v_profile": v_profile,
        "h_profile": h_prof,
        "n_columns": ncol,
        "split_x": None if split_x is None else int(split_x),
        "size": (H, W),
    }

def main():
    #PDF to image
    pdf_path = r"C:\Users\USER\Desktop\3395027.3419580.pdf"
    doc = fitz.open(pdf_path)
    pages = load_pdf(doc)
    
    out_vis_dir = r"C:\Users\USER\rag_master\dataset\ppc_vls"
    out_dir = Path(out_vis_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for page_no,pil_img in tqdm(pages.items(),desc="處理中",ncols= 100):
        seg = segment_page(pil_img,debug=True)
        # 存「原始頁」與「PPC 覆蓋圖」
        ppc_path  = out_dir / f"page_{page_no:03d}_ppc.png"
        side_path = out_dir / f"page_{page_no:03d}_side.png"
        vprof_path = out_dir / f"page_{page_no:03d}_vprof.png"
        hprof_path = out_dir / f"page_{page_no:03d}_hprof.png"

        imwrite_safe(ppc_path,  seg["ppc_bgr"])

        side = concat_height(seg["orig_bgr"], seg["ppc_bgr"], pad=12)
        imwrite_safe(side_path, side)

        H, W = seg["size"]
        v_img = render_vertical_profile_image(seg["v_profile"], height=H, width=200)
        h_img = render_horizontal_profile_image(seg["h_profile"], width=W, height=200)
        imwrite_safe(vprof_path, v_img)
        imwrite_safe(hprof_path, h_img)

        print(f"[SAVED] page {page_no}:",
              ppc_path.name, side_path.name, vprof_path.name, hprof_path.name)


    print("完成")

if __name__ =="__main__" :
    main()
from PIL import Image,ImageOps,ImageFilter
from pathlib import Path
import json
import time
from tqdm import tqdm 
from pix2tex.cli import LatexOCR



def load_image(path:Path) ->list[Path]:
    end = {".jpg",".jepg"} #接受的後檔名
    image_files = list[path] = [] #空list存檔名
    for p in path.rglob("*"):
        suffix = p.suffix.lower()
        if suffix in end:
            image_files.append(p)
    image_files = sorted(image_files) #檔名排序
    return image_files

def orc_preprocessing(path:Path) ->Image.Image: #前處理
    image = Image.open(path).convert("L")
    img = ImageOps.autocontrast(image) #自動對比度


def main():
    ocr_model = LatexOCR() #latex模型初始化
    
    folder = r"C:\Users\USER\rag_碩論\dataset\formula"
    out_path = r"C:\Users\USER\rag_碩論\dataset\latex_data\latex_data.json"
    
    images = load_image(folder)
    
    results:list[dict[str,any]] = []
    for images_path in tqdm(images,desc="轉換中",ncols=100):
        


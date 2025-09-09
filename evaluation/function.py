import re,string,unicodedata
from collections import Counter
from statistics import mean
from typing import Callable,Dict,Tuple,Iterable
from dataclasses import dataclass
import math
from typing import List, Dict, Set,Tuple

def normalize_text(s:str,drop:bool = False)->str:
    ZH_PUNCT = "，。！？：；（）《》【】「」『』、·．—…～︰" 
    PUNC_SET = set(string.punctuation) | set(ZH_PUNCT)
    if s is None:
        return ""
    s = s.lower() #小寫
    s = unicodedata.normalize("NFKC",s) #全形轉半形
    s = re.sub(r"\s+"," ",s).strip()  # 去空白
    s = "".join(ch for ch in s if ch not in PUNC_SET) #去標點符號(中英)

    return s

def char_ngram(s:str,n : int = 3):  #切割成ngram的set
    s = normalize_text(s) #正規化s
    if s:
        ngram = set()  # 用集合存放，避免重複
        for i in range(max(0,len(s)-n+1)): #以n為區間切分
            ngram.add(s[i:i+n]) # 把 n 個連續字元放入集合
        return ngram
    else:
        return set()

def jaccard(a:str,b:str,n):  #雅卡爾指數，比較樣本集的相似性與多樣性的統計量
    ngram_a = char_ngram(a)
    ngram_b = char_ngram(b)
    if not ngram_a or not ngram_b: 
        return 0.0
    
    inter = len(ngram_a&ngram_b)  #交集
    union = len(ngram_a|ngram_b)  #聯集
    
    if union is not 0:
        return inter/union
    else:
        return 0.0




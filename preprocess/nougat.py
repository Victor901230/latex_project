from nougat import NougatOCR

ocr = NougatOCR("nougat-base")  # 或 "nougat-small"
text = ocr.pdf2md(r"C:\Users\USER\Desktop\3395027.3419580.pdf")

print(text[:500])

with open(r"C:\Users\USER\rag_master\dataset\output.mmd", "w", encoding="utf-8") as f:
    f.write(text)
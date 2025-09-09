from pathlib import Path

def add_tex_suffix(root_dir: str):
    root = Path(root_dir)
    for f in root.rglob("*"):
        if f.is_file() and f.suffix == "":  # 沒有副檔名
            new_name = f.with_suffix(".tex")
            print(f"Rename: {f.name} -> {new_name.name}")
            f.rename(new_name)

if __name__ == "__main__":
    # 這裡改成你的資料夾路徑
    folder = r"C:\Users\USER\rag_master\dataset\hep-th-2003\2003"
    add_tex_suffix(folder)
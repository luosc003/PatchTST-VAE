import os

def collect_py_files(src_dir: str, output_file: str):
    # 确保输出文件夹存在 / Ensure output directory exists
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    # 收集所有 .py 文件 / Collect all .py files
    py_files = []
    for root, _, files in os.walk(src_dir):
        for file in files:
            if file.endswith(".py"):
                py_files.append(os.path.join(root, file))
    
    # 排序文件路径 / Sort files by path
    py_files.sort(key=lambda x: x.lower())

    with open(output_file, "w", encoding="utf-8") as out_f:
        for idx, file_path in enumerate(py_files, 1):
            # 读取文件内容 / Read file content
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
            except Exception as e:
                content = f"[Error reading file: {e}]"

            # 输出格式 / Output format
            out_f.write("=" * 80 + "\n")
            out_f.write(f"[{idx}] FILE: {os.path.abspath(file_path)}\n")
            out_f.write("=" * 80 + "\n")
            out_f.write(content)
            out_f.write("\n\n")  # 空两行分隔文件 / Two blank lines between files

    print(f"✅ 已完成搜集 {len(py_files)} 个 .py 文件，结果保存在 {output_file}")
    print(f"✅ Collected {len(py_files)} .py files, saved to {output_file}")


if __name__ == "__main__":
    # 示例使用 / Example usage
    src_directory = "./"                   # 目标文件夹 / Target folder
    output_filename = "./all_py_files.txt"  # 输出文件 / Output file
    collect_py_files(src_directory, output_filename)

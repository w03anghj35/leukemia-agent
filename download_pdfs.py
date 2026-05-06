"""
下载安阳市第七人民医院血液科诊疗指南页面上的所有PDF
保存到 D:\leukemia-agent\medical_docs\
"""

import os
import re
import requests
import time
from urllib.parse import urljoin

BASE_URL = "https://www.aydqyy.com.cn"
PAGE_URL = "https://www.aydqyy.com.cn/MedicalManagement/DiagnosticAndTreatmentGuidelin/article3705_1.html"
SAVE_DIR = r"D:\leukemia-agent\medical_docs"

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

os.makedirs(SAVE_DIR, exist_ok=True)


def get_pdf_links():
    """从页面中提取所有PDF链接和对应标题"""
    r = requests.get(PAGE_URL, headers=headers, timeout=15)
    r.encoding = "utf-8"
    html = r.text

    # 查找所有带文本的PDF链接
    pattern = r'<a[^>]*href=[\"\']([^\"\']*\.pdf[^\"\']*)[\"\'][^>]*>[\s]*\d+\.(.+?)(?:\.pdf)?</a>'
    matches = re.findall(pattern, html)

    pdfs = []
    for href, text in matches:
        full_url = urljoin(BASE_URL, href)
        # 清理文件名
        name = text.strip().replace("/", "_").replace("\\", "_").replace(":", "：")
        name = re.sub(r'[<>*?|]', '', name)
        pdfs.append((full_url, name))

    print(f"找到 {len(pdfs)} 个PDF文件")
    return pdfs


def download_pdf(url, filename):
    """下载单个PDF"""
    filepath = os.path.join(SAVE_DIR, filename)
    if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
        print(f"  SKIP 已存在: {filename}")
        return True

    try:
        r = requests.get(url, headers=headers, timeout=60)
        r.raise_for_status()
        with open(filepath, "wb") as f:
            f.write(r.content)
        size_kb = len(r.content) / 1024
        print(f"  OK {filename} ({size_kb:.0f} KB)")
        return True
    except Exception as e:
        print(f"  FAIL {filename}: {e}")
        return False


def main():
    pdfs = get_pdf_links()

    success = 0
    fail = 0
    for i, (url, name) in enumerate(pdfs, 1):
        # 生成文件名：序号_标题.pdf
        filename = f"{i:02d}_{name}.pdf"
        print(f"[{i}/{len(pdfs)}] ", end="")
        if download_pdf(url, filename):
            success += 1
        else:
            fail += 1
        time.sleep(0.5)  # 礼貌性延迟

    print(f"\n{'='*50}")
    print(f"下载完成! 成功: {success}, 失败: {fail}")
    print(f"保存路径: {SAVE_DIR}")


if __name__ == "__main__":
    main()

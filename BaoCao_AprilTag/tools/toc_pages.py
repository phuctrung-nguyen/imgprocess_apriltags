"""Tìm trang của từng tiêu đề trong PDF (theo thứ tự) -> json {tiêu đề: trang}."""
import json, subprocess, sys, unicodedata, re
heads, pdf, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
norm = lambda s: re.sub(r"\s+", "", unicodedata.normalize("NFC", s)).lower()
pages = [norm(subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", pdf, "-"], capture_output=True, text=True).stdout) for i in range(1, n + 1)]
res, start = {}, 3            # bỏ qua bìa, lời nói đầu, trang mục lục
for lvl, text in heads:
    key = norm(text)[:40]
    for i in range(start, n):
        if key in pages[i]:
            res[text] = i + 1; start = i; break
    else:
        print("không thấy:", text)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=0); print(len(res), "/", len(heads), "tiêu đề")

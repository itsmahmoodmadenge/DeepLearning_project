"""Turn page EMFs (from word_pages_to_png.ps1) into 3x2 contact sheets for a quick visual check."""
import glob
import sys

from PIL import Image

d = sys.argv[1]
fs = sorted(glob.glob(f"{d}/page_*.emf"))
ims = [Image.open(f).convert("RGB") for f in fs]
w = 600
h = int(w * ims[0].height / ims[0].width)
for s in range(0, len(ims), 6):
    sheet = Image.new("RGB", (w * 3, h * 2), "white")
    for k, im in enumerate(ims[s:s + 6]):
        sheet.paste(im.resize((w, h)), ((k % 3) * w, (k // 3) * h))
    sheet.save(f"{d}/sheet_{s // 6 + 1}.png")
print(len(ims), "pages")

from pathlib import Path
from PIL import Image
import argparse

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def main():
    ap = argparse.ArgumentParser(description="Convert ONE folder of images to grayscale.")
    ap.add_argument("--src", required=True, help="Folder with images, e.g., data/raw/pura")
    ap.add_argument("--dst", required=True, help="Output folder, e.g., data/raw/pura_bw")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite src in place (dangerous)")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.exists():
        raise SystemExit(f"Source not found: {src}")

    dst = src if args.overwrite else Path(args.dst)
    if not args.overwrite:
        dst.mkdir(parents=True, exist_ok=True)

    total = 0
    converted = 0
    for p in src.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            total += 1
            out = (p if args.overwrite else (dst / p.name)).with_suffix(".jpg")
            try:
                im = Image.open(p).convert("L")
                out.parent.mkdir(parents=True, exist_ok=True)
                im.save(out, format="JPEG", quality=92, optimize=True)
                converted += 1
            except Exception as e:
                print(f"[FAIL] {p}: {e}")

    print(f"Found: {total} | Converted: {converted} | Output: {dst.resolve()}")

if __name__ == "__main__":
    main()

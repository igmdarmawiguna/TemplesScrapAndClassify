
import argparse, os, shutil, uuid
from pathlib import Path
from typing import List, Tuple
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
import pandas as pd
from transformers import CLIPProcessor, CLIPModel

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def list_images(root: Path) -> List[Path]:
    return [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS and p.is_file()]

def safe_copy(src: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if dst.exists():
        stem, suf = os.path.splitext(src.name)
        dst = dst_dir / f"{stem}__{uuid.uuid4().hex[:8]}{suf}"
    shutil.copy2(str(src), str(dst))   # <--- bedanya di sini: copy2 bukan move
    return dst

def safe_move(src: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if dst.exists():
        stem, suf = os.path.splitext(src.name)
        dst = dst_dir / f"{stem}__{uuid.uuid4().hex[:8]}{suf}"
    shutil.move(str(src), str(dst))
    return dst

@torch.no_grad()
def encode_images(paths: List[Path], processor, model, device, batch_size=32) -> Tuple[np.ndarray, List[Path]]:
    embs = []
    kept_paths = []
    batch_imgs, batch_paths = [], []
    for p in tqdm(paths, desc="Membaca gambar"):
        try:
            img = Image.open(p).convert("RGB")
            batch_imgs.append(img)
            batch_paths.append(p)
        except (UnidentifiedImageError, OSError):
            continue
        if len(batch_imgs) == batch_size:
            inputs = processor(images=batch_imgs, return_tensors="pt", padding=True).to(device)
            feats = model.get_image_features(**inputs)
            feats = torch.nn.functional.normalize(feats, dim=-1)
            embs.append(feats.cpu().numpy())
            kept_paths.extend(batch_paths)
            batch_imgs, batch_paths = [], []
    if batch_imgs:
        inputs = processor(images=batch_imgs, return_tensors="pt", padding=True).to(device)
        feats = model.get_image_features(**inputs)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        embs.append(feats.cpu().numpy())
        kept_paths.extend(batch_paths)
    if not embs:
        return np.empty((0,512)), []
    return np.vstack(embs), kept_paths

@torch.no_grad()
def encode_text(texts: List[str], processor, model, device) -> np.ndarray:
    inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)
    feats = model.get_text_features(**inputs)
    feats = torch.nn.functional.normalize(feats, dim=-1)
    return feats.cpu().numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos_dir", required=True, help="Folder berisi foto Pura (positif)")
    ap.add_argument("--infer_dir", required=True, help="Folder foto yang akan diklasifikasi (old photos)")
    ap.add_argument("--out_dir", required=True, help="Folder output untuk pura/ & non_pura/")
    ap.add_argument("--model_name", default="openai/clip-vit-base-patch32")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threshold", type=float, default=None, help="Ambang manual (0..1). Jika tidak diisi, pakai --auto_p")
    ap.add_argument("--auto_p", type=float, default=0.20, help="Persentil otomatis untuk threshold (0..1). Dipakai jika --threshold None")
    ap.add_argument("--text_weight", type=float, default=0.35, help="Bobot kemiripan terhadap prompt teks 'pura'")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = CLIPModel.from_pretrained(args.model_name).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_name)

    pos_paths = list_images(Path(args.pos_dir))
    if not pos_paths:
        print("Tidak ada gambar pada --pos_dir.")
        return
    print(f"Jumlah gambar positif (pura): {len(pos_paths)}")

    # 1) Embedding gambar positif (pura)
    pos_embs, pos_paths = encode_images(pos_paths, processor, model, device, args.batch_size)
    # Centroid "pura"
    centroid = pos_embs.mean(axis=0, keepdims=True)
    centroid = centroid / np.linalg.norm(centroid, axis=1, keepdims=True)

    # 2) Prompt teks untuk memperkuat sinyal "pura"
    pura_text = [
        "A Balinese Hindu temple (pura) with candi bentar, meru, pelinggih, kori agung, or Balinese carvings.",
        "Pura Bali (tempat suci Hindu Bali) dengan arsitektur khas Bali."
    ]
    txt_embs = encode_text(pura_text, processor, model, device)
    txt_ref = txt_embs.mean(axis=0, keepdims=True)
    txt_ref = txt_ref / np.linalg.norm(txt_ref, axis=1, keepdims=True)

    # 3) Skor kemiripan internal untuk menentukan ambang otomatis
    sim_pos_cent = (pos_embs @ centroid.T).squeeze()      # cosine sim ke centroid
    sim_pos_text = (pos_embs @ txt_ref.T).squeeze()       # cosine sim ke prompt teks
    sim_pos = (1 - args.text_weight) * sim_pos_cent + args.text_weight * sim_pos_text

    if args.threshold is None:
        # Ambang otomatis: ambil persentil bawah dari distribusi "pura"
        thr = float(np.quantile(sim_pos, args.auto_p))
        print(f"Threshold otomatis (persentil {args.auto_p:.2f}): {thr:.4f}")
    else:
        thr = float(args.threshold)
        print(f"Threshold manual: {thr:.4f}")

    # 4) Klasifikasikan folder infer
    infer_paths = list_images(Path(args.infer_dir))
    if not infer_paths:
        print("Tidak ada gambar pada --infer_dir.")
        return
    print(f"Jumlah gambar testing: {len(infer_paths)}")

    out_dir = Path(args.out_dir)
    out_pura = out_dir / "pura"
    out_non = out_dir / "non_pura"
    out_dir.mkdir(parents=True, exist_ok=True)

    logs = []
    # encode bertahap agar hemat memori
    B = args.batch_size
    for i in tqdm(range(0, len(infer_paths), B), desc="Inferensi"):
        batch_paths = infer_paths[i:i+B]
        embs, kept = encode_images(batch_paths, processor, model, device, B)
        if len(kept) == 0:
            continue
        sim_cent = (embs @ centroid.T).squeeze()
        sim_txt  = (embs @ txt_ref.T).squeeze()
        sim = (1 - args.text_weight) * sim_cent + args.text_weight * sim_txt
        sim = np.atleast_1d(sim)

        for pth, s in zip(kept, sim):
            pred = "pura" if s >= thr else "non_pura"
            try:
                dst = safe_move(pth, out_pura if pred == "pura" else out_non)
                dst_str = str(dst)
            except Exception as e:
                pred = f"move_error:{e}"
                dst_str = None
            logs.append({"file": str(pth), "sim_score": float(s), "threshold": thr, "pred": pred, "moved_to": dst_str})

    df = pd.DataFrame(logs)
    df.to_csv(out_dir / "prediksi.csv", index=False)
    print(f"Selesai. Log: {out_dir / 'prediksi.csv'}")
    print(f"Hasil:\n - {out_pura}\n - {out_non}")

if __name__ == "__main__":
    main()

""" #install python
Pastikan menggunakan Python 3.9+
#install paket
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121  # ganti cu121 ke cpu jika tanpa GPU
pip install transformers pillow tqdm pandas

#install dependency
pip install torch torchvision torchaudio transformers pillow tqdm numpy pandas

#run the program
python pura_oneclass_clip.py \
  --pos_dir raw/pura \
  --infer_dir old_photos \
  --out_dir classified \
  --auto_p 0.20 \
  --batch_size 32 """


""" 
pip install torch torchvision torchaudio transformers pillow tqdm numpy pandas

python pura_oneclass_clip_prompts.py \
  --pos_dir raw/pura \
  --infer_dir old_photos \
  --out_dir classified \
  --text_prompts_file prompts_pura.txt \
  --text_weight 0.45 \
  --auto_p 0.20 \
  --batch_size 32
   
  --threshold 0.40
  --auto_p 0.40
      """
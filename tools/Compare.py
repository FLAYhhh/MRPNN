import numpy as np
import sys
import os
import math
import struct

def search_file(path, keyword):
    abs_path = ""
    for cur_path, dirs, files in os.walk(path):
        for file_name in files:
            if keyword in file_name:
                return os.path.join(cur_path, file_name)
    return abs_path

def load_bmp32(path):
    with open(path, "rb") as f:
        header = f.read(54)
        if len(header) < 54 or header[:2] != b"BM":
            raise ValueError("Not a BMP: " + path)
        data_offset = struct.unpack_from("<I", header, 10)[0]
        width = struct.unpack_from("<i", header, 18)[0]
        height = struct.unpack_from("<i", header, 22)[0]
        bpp = struct.unpack_from("<H", header, 28)[0]
        if bpp != 32:
            raise ValueError(f"Unsupported bpp {bpp} in {path}")
        top_down = height < 0
        height = abs(height)
        f.seek(data_offset)
        data = f.read(width * height * 4)
        if len(data) != width * height * 4:
            raise ValueError("Unexpected data size in " + path)
        arr = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 4))
        if not top_down:
            arr = arr[::-1, :, :]  # bottom-up to top-down
        # BGRA -> RGB float32
        rgb = arr[..., :3][:, :, ::-1].astype(np.float32)
        return rgb

def load_image(path):
    if path.lower().endswith(".bmp"):
        return load_bmp32(path)
    # fallback to PIL if available
    try:
        from PIL import Image
        img = Image.open(path).convert("RGB")
        return np.array(img, dtype=np.float32)
    except Exception as e:
        print("[Compare] PIL load failed:", e)
    raise RuntimeError("Cannot load image: " + path)

def main():
    path = sys.argv[1]
    name = sys.argv[2]
    path2 = sys.argv[3]
    name2 = sys.argv[4]

    print(f"[Compare] Search1 path={path} keyword={name}")
    full1 = search_file(path, name)
    print(f"[Compare] Found1: {full1}")
    print(f"[Compare] Search2 path={path2} keyword={name2}")
    full2 = search_file(path2, name2)
    print(f"[Compare] Found2: {full2}")

    if full1 == "" or full2 == "":
        print("[Compare] File not found")
        sys.exit(2)

    image1 = load_image(full1)
    image2 = load_image(full2)
    print(f"[Compare] image1 shape={image1.shape}, image2 shape={image2.shape}")

    if image1.shape != image2.shape:
        print("[Compare] Shape mismatch")
        sys.exit(3)

    gray1 = (image1[...,0]*0.299 + image1[...,1]*0.587 + image1[...,2]*0.114) / 255.0
    gray2 = (image2[...,0]*0.299 + image2[...,1]*0.587 + image2[...,2]*0.114) / 255.0

    diff = gray1 - gray2
    mse = np.mean(diff*diff)
    mseavg = math.sqrt(mse)
    print(mseavg * 100)

if __name__ == "__main__":
    main()

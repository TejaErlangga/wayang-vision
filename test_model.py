
from ultralytics import YOLO
from pathlib import Path

# Lokasi model
MODEL_PATH = Path("models/best.pt")

print("================================")
print("       WAYANG VISION")
print("================================")

# Memeriksa keberadaan model
if not MODEL_PATH.exists():
    print("Model tidak ditemukan!")
    raise FileNotFoundError(MODEL_PATH)

# Memuat model YOLO26n
print("\nMemuat model YOLO26n...")

model = YOLO(str(MODEL_PATH))

print("Model berhasil dimuat!")

# Menampilkan daftar kelas
print("\nDaftar karakter wayang:")

for class_id, class_name in model.names.items():
    print(f"{class_id + 1}. {class_name}")

print("\nTotal kelas:", len(model.names))
print("\nWAYANG VISION siap digunakan!")





# ==================================
# TEST DETEKSI GAMBAR
# ==================================

IMAGE_PATH = "assets/wayang_2.jpg"

print("\nMemulai pengujian deteksi...")

results = model.predict(
    source=IMAGE_PATH,
    conf=0.25,
    imgsz=640
)

result = results[0]

print("\nHasil deteksi:")

if result.boxes is not None and len(result.boxes) > 0:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(
            f"Karakter: {model.names[class_id]} | "
            f"Confidence: {confidence:.2%}"
        )

    print("\nTotal objek terdeteksi:", len(result.boxes))

    # Simpan gambar hasil deteksi
    result.save(filename="assets/hasil_deteksi.jpg")

    print("Hasil disimpan di assets/hasil_deteksi.jpg")

else:
    print("Tidak ada karakter yang terdeteksi.")

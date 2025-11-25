# face_image.py
import cv2
import sys
import os

# Lokasi folder berdasarkan lokasi file ini
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASCADE_DIR = os.path.join(BASE_DIR, "cascades")

face_xml = os.path.join(CASCADE_DIR, "haarcascade_frontalface_default.xml")
eye_xml = os.path.join(CASCADE_DIR, "haarcascade_eye.xml")

# Pastikan file XML tersedia
if not os.path.exists(face_xml):
    print("ERROR: File haarcascade_frontalface_default.xml tidak ditemukan di:", face_xml)
    sys.exit(1)

if not os.path.exists(eye_xml):
    print("ERROR: File haarcascade_eye.xml tidak ditemukan di:", eye_xml)
    sys.exit(1)

# Load cascade
face_cascade = cv2.CascadeClassifier(face_xml)
eye_cascade = cv2.CascadeClassifier(eye_xml)

# Minta user memasukkan nama file gambar
image_path = input("Masukkan nama file gambar (misal: foto.jpg): ")

# Path absolut gambar
image_full_path = os.path.join(BASE_DIR, image_path)

if not os.path.exists(image_full_path):
    print("ERROR: File gambar tidak ditemukan:", image_full_path)
    sys.exit(1)

# Baca gambar
image = cv2.imread(image_full_path)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Deteksi wajah
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(100, 100))

for (x, y, w, h) in faces:
    cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2)
    roi_gray = gray[y:y+h, x:x+w]

    # Deteksi mata dalam wajah
    eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(image, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (0, 255, 0), 2)

# Tampilkan hasil
cv2.imshow("Hasil Deteksi Wajah", image)
print("Tekan tombol apa saja untuk menutup jendela.")
cv2.waitKey(0)
cv2.destroyAllWindows()

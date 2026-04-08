import cv2 as cv
import easyocr

# Load OCR (đặt ngoài cho đỡ lag)
reader = easyocr.Reader(['en'], gpu=False)

img_path = "data/image/bienso.jpg"

def crop_plate(img, x,y,w,h, pad=10):
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, img.shape[1])
    y2 = min(y + h + pad, img.shape[0])
    return img[y1:y2, x1:x2]

def preprocess_plate(plate):
    gray = cv.cvtColor(plate, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    return binary

# Load ảnh
img = cv.imread(img_path)

if img is None:
    print("❌ Không đọc được ảnh")
    exit()

gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
_, binary = cv.threshold(gray, 90, 255, cv.THRESH_BINARY)

blur = cv.GaussianBlur(binary, (5,5), 0)
edges = cv.Canny(blur, 20, 200)

kernel = cv.getStructuringElement(cv.MORPH_RECT, (3,3))
closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)

contours, _ = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

for cnt in contours:
    x,y,w,h = cv.boundingRect(cnt)

    aspect = w/h
    area = (w*h)/(img.shape[0]*img.shape[1])

    if 2 < aspect < 6 and 0.005 < area < 0.15:
        plate = crop_plate(img, x,y,w,h)
        processed = preprocess_plate(plate)

        result = reader.readtext(processed,
            allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')

        for (_, text, conf) in result:
            if conf > 0.5:
                print("Biển số:", text)

                cv.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
                cv.putText(img,text,(x,y-10),
                           cv.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

cv.imshow("RESULT", img)
cv.waitKey(0)
cv.destroyAllWindows()
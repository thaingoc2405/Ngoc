import cv2 as cv
import easyocr

reader = easyocr.Reader(['en'], gpu=False)

def crop_plate(img, x,y,w,h, pad=10):
    return img[y-pad:y+h+pad, x-pad:x+w+pad]

def preprocess_plate(plate):
    gray = cv.cvtColor(plate, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    return binary

cap = cv.VideoCapture("data/video/baigiuxe.mp4")

if not cap.isOpened():
    print("❌ Không mở được video")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 90, 255, cv.THRESH_BINARY)

    blur = cv.GaussianBlur(binary, (5,5),0)
    edges = cv.Canny(blur, 20, 200)

    kernel = cv.getStructuringElement(cv.MORPH_RECT, (3,3))
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        x,y,w,h = cv.boundingRect(cnt)

        aspect = w/h
        area = (w*h)/(frame.shape[0]*frame.shape[1])

        if 2 < aspect < 6 and 0.005 < area < 0.15:
            plate = crop_plate(frame,x,y,w,h)
            processed = preprocess_plate(plate)

            result = reader.readtext(processed)

            for (_, text, conf) in result:
                if conf > 0.5:
                    cv.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
                    cv.putText(frame,text,(x,y-10),
                               cv.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

    cv.imshow("VIDEO", frame)

    if cv.waitKey(1) == 27:
        break

cap.release()
cv.destroyAllWindows()
import cv2
import os

def create_dataset(username, num_images=50):
    dataset_path = "dataset"
    user_path = os.path.join(dataset_path, username)
    os.makedirs(user_path, exist_ok=True)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    count = 0
    print(f"[INFO] Collecting images for {username}. Look at the camera...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            face = gray[y:y + h, x:x + w]
            cv2.imwrite(os.path.join(user_path, f"{username}_{count}.jpg"), face)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow("Collecting Images", frame)
        if cv2.waitKey(1) & 0xFF == ord('q') or count >= num_images:
            break

    print(f"[INFO] Collected {count} images for {username}")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    username = input("Enter username: ").strip()
    create_dataset(username)
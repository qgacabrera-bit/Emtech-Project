import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
import cv2
from PIL import Image, ImageTk
import os
import shutil
import threading
from datetime import datetime
import csv

from train import train_model


class FaceRecognitionApp:
    def __init__(self, window, window_title):
        self.window = window

        self.BG_COLOR = "#2E2E2E"
        self.TEXT_COLOR = "#FFFFFF"
        self.BTN_COLOR = "#4A4A4A"
        self.BTN_HOVER = "#5A5A5A"
        self.SUCCESS_COLOR = "#28A745"
        self.ERROR_COLOR = "#DC3545"
        self.FONT_HEADER = ("Segoe UI", 12, "bold")
        self.FONT_BTN = ("Segoe UI", 10, "bold")
        self.FONT_NORMAL = ("Segoe UI", 10)

        self.window.title(window_title)
        self.window.geometry("900x700")
        self.window.configure(bg=self.BG_COLOR)

        self.header_label = tk.Label(window, text="Smart Door Lock System", font=("Segoe UI", 22, "bold"),
                                     bg=self.BG_COLOR, fg=self.TEXT_COLOR)
        self.header_label.pack(pady=(20, 10))

        self.video_label = tk.Label(window, bg=self.BG_COLOR, borderwidth=2, relief="solid")
        self.video_label.pack(pady=10, padx=20, fill="both", expand=True)

        self.btn_frame = tk.Frame(window, bg=self.BG_COLOR)
        self.btn_frame.pack(pady=20)

        buttons = {
            "Add New User": self.add_user,
            "Delete User": self.delete_user,
            "Train Model": self.train_model_gui,
            "Start System": self.start_system,
            "Stop System": self.stop_system,
            "View Access Log": self.view_access_log,
            "Test System": self.test_system
        }

        self.buttons = {}
        for i, (text, command) in enumerate(buttons.items()):
            btn = tk.Button(self.btn_frame, text=text, command=command, font=self.FONT_BTN,
                            fg=self.TEXT_COLOR, bg=self.BTN_COLOR, activebackground=self.BTN_HOVER,
                            activeforeground=self.TEXT_COLOR, relief=tk.FLAT, width=18, height=1, pady=5)
            btn.grid(row=i // 4, column=i % 4, padx=10, pady=8)
            btn.bind("<Enter>", self.on_btn_enter)
            btn.bind("<Leave>", self.on_btn_leave)
            self.buttons[text] = btn

        self.buttons["Stop System"].config(state=tk.DISABLED)
        self.buttons["Start System"].config(bg=self.SUCCESS_COLOR)
        self.buttons["Delete User"].config(bg=self.ERROR_COLOR)

        self.status_label = tk.Label(window, text="Status: Idle", font=self.FONT_NORMAL, bg=self.BG_COLOR,
                                     fg=self.TEXT_COLOR, anchor='w')
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=5)

        self.cap = None
        self.is_running = False
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.is_testing = False
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.label_map = {}
        self.LOG_FILE = "access_log.csv"
        self.is_collecting = False
        self.collection_username = None
        self.collection_count = 0

        self.collection_poses = ["Center", "Left", "Right", "Up", "Down"]
        self.current_pose_index = 0
        self.images_per_pose = 15
        self.NUM_IMAGES_TO_COLLECT = self.images_per_pose * len(self.collection_poses)
        self.pose_start_time = 0
        self.pose_delay = 2

        os.makedirs("unauthorized", exist_ok=True)

        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)

    def on_btn_enter(self, e):
        if e.widget['state'] == tk.NORMAL:
            e.widget['background'] = self.BTN_HOVER

    def on_btn_leave(self, e):
        original_color = self.SUCCESS_COLOR if e.widget['text'] == 'Start System' else self.ERROR_COLOR if e.widget[
                                                                                                               'text'] == 'Delete User' else self.BTN_COLOR
        e.widget['background'] = original_color

    def add_user(self):
        username = simpledialog.askstring("Input", "Enter username:", parent=self.window)
        if not username:
            return

        self.collection_username = username
        self.collection_count = 0
        self.current_pose_index = 0
        self.pose_start_time = 0
        self.is_collecting = True

        user_path = os.path.join("dataset", self.collection_username)
        os.makedirs(user_path, exist_ok=True)

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open webcam.")
            self.stop_collection()
            return

        for btn in self.buttons.values():
            btn.config(state=tk.DISABLED)

        self.status_label.config(
            text=f"Status: Collecting images for {self.collection_username}. Please look at the camera.")
        self.update_frame()

    def delete_user(self):
        dataset_path = "dataset"
        if not os.path.exists(dataset_path) or not os.listdir(dataset_path):
            messagebox.showinfo("Info", "No users found in the dataset to delete.", parent=self.window)
            return

        users = [name for name in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, name))]

        del_window = tk.Toplevel(self.window)
        del_window.configure(bg=self.BG_COLOR)
        del_window.title("Delete User")
        del_window.geometry("350x400")

        tk.Label(del_window, text="Select user(s) to delete:", bg=self.BG_COLOR, fg=self.TEXT_COLOR,
                 font=self.FONT_HEADER).pack(pady=10)

        listbox = tk.Listbox(del_window, selectmode=tk.MULTIPLE, bg=self.BTN_COLOR, fg=self.TEXT_COLOR,
                             selectbackground=self.BTN_HOVER, relief=tk.FLAT, font=self.FONT_NORMAL)
        for user in users:
            listbox.insert(tk.END, user)
        listbox.pack(pady=5, padx=20, fill=tk.BOTH, expand=True)

        def confirm_delete():
            selected_indices = listbox.curselection()
            if not selected_indices:
                messagebox.showwarning("Warning", "No user selected", parent=del_window)
                return

            selected_users = [listbox.get(i) for i in selected_indices]

            confirm = messagebox.askyesno("Confirm Deletion",
                                          f"Are you sure you want to delete {', '.join(selected_users)}?\nThis action cannot be undone.",
                                          parent=del_window)
            if confirm:
                deleted_count = 0
                for user in selected_users:
                    user_path = os.path.join(dataset_path, user)
                    try:
                        shutil.rmtree(user_path)
                        deleted_count += 1
                    except OSError as e:
                        messagebox.showerror("Error", f"Error deleting {user}: {e}", parent=del_window)

                del_window.destroy()
                if deleted_count > 0 and messagebox.askyesno("Retrain Model",
                                                             f"Successfully deleted {deleted_count} user(s).\n\nDo you want to retrain the model now?"):
                    self.train_model_gui()

        delete_button = tk.Button(del_window, text="Delete Selected", command=confirm_delete, bg=self.ERROR_COLOR,
                                  fg=self.TEXT_COLOR, font=self.FONT_BTN, relief=tk.FLAT)
        delete_button.pack(pady=10)

        cancel_button = tk.Button(del_window, text="Cancel", command=del_window.destroy, bg=self.BTN_COLOR,
                                  fg=self.TEXT_COLOR, font=self.FONT_NORMAL, relief=tk.FLAT)
        cancel_button.pack(pady=5)

    def train_model_gui(self):
        self.status_label.config(text="Status: Training model...")
        self.window.update_idletasks()
        try:

            thread = threading.Thread(target=train_model)
            thread.start()
            thread.join()
            messagebox.showinfo("Success", "Model trained successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to train model: {e}")
        finally:
            self.status_label.config(text="Status: Idle")

    def start_system(self):
        if not os.path.exists("trainer.yml") or not os.path.exists("labels.txt"):
            messagebox.showerror("Error", "Model not found. Please train the model first.")
            return

        self.recognizer.read("trainer.yml")
        self.label_map.clear()
        with open("labels.txt", "r") as f:
            for line in f:
                id_, name = line.strip().split(",")
                self.label_map[int(id_)] = name

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open webcam.")
            return

        self.is_running = True
        for text, btn in self.buttons.items():
            btn.config(state=tk.DISABLED if text != "Stop System" else tk.NORMAL)

        self.status_label.config(text="Status: System Running...")
        self.update_frame()

    def stop_system(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        self.video_label.config(image='', bg=self.BG_COLOR)

        for text, btn in self.buttons.items():
            btn.config(state=tk.NORMAL if text != "Stop System" else tk.DISABLED)
        self.status_label.config(text="Status: Idle")

    def update_frame(self):
        if self.is_testing:
            self.update_test_frame()
        elif self.is_collecting:
            self.update_collection_frame()
        elif self.is_running:
            self.update_recognition_frame()

    def test_system(self):
        if not os.path.exists("trainer.yml") or not os.path.exists("labels.txt"):
            messagebox.showerror("Error", "Model not found. Please train the model first.")
            return

        self.recognizer.read("trainer.yml")
        self.label_map.clear()
        with open("labels.txt", "r") as f:
            for line in f:
                id_, name = line.strip().split(",")
                self.label_map[int(id_)] = name

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open webcam.")
            return

        self.is_testing = True
        self.is_running = True
        for text, btn in self.buttons.items():
            btn.config(state=tk.DISABLED if text != "Stop System" else tk.NORMAL)

        self.status_label.config(text="Status: Test Mode Running...")
        self.update_frame()

    def process_recognition_frame(self, test_mode=False):
        """
        Core logic for face detection and recognition.
        Handles both normal run and test mode.
        """
        ret, frame = self.cap.read()
        if not ret:
            self.stop_system()
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        faces_to_process = faces if test_mode else (faces[:1] if len(faces) > 0 else [])

        face_detected_in_normal_mode = False

        for (x, y, w, h) in faces_to_process:
            face_roi = gray[y:y + h, x:x + w]
            face_roi = cv2.equalizeHist(face_roi)
            face_roi = cv2.resize(face_roi, (200, 200))

            id_, confidence = self.recognizer.predict(face_roi)
            name = self.label_map.get(id_, "Unknown")

            # If confidence is below 45, assign as unknown
            if confidence < 45:
                name = "Unknown"

            threshold = 100.0

            if os.path.exists("thresholds.txt"):
                with open("thresholds.txt", "r") as f:
                    for line in f:
                        uname, tval = line.strip().split(",")
                        if uname == name:
                            threshold = float(tval)

                            if threshold < 30:
                                print(f"[DEBUG] Threshold for {name} too low ({threshold}); resetting to 100.")
                                threshold = 100.0
                            print(f"[DEBUG] Custom threshold for {name}: {threshold}")
                            break

            print(f"[DEBUG] ID: {id_} -> Name: {name}, Confidence: {confidence:.2f}, Threshold: {threshold:.1f}")


            is_authorized = confidence < threshold

            if test_mode:
                status = f"Authorized: {name}" if is_authorized else "Unknown"
                color = (0, 255, 0) if is_authorized else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, status, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            else:
                face_detected_in_normal_mode = True
                if is_authorized and name != "Unknown":
                    status = "ACCESS GRANTED"
                    color = (0, 255, 0)
                    print(f"[DEBUG] Authorized face detected: {name} (Confidence: {confidence:.2f})")
                    messagebox.showinfo("Access Granted", f"Welcome, {name}!")
                else:
                    status = "ACCESS DENIED"
                    name = "Unknown"
                    color = (0, 255, 255)
                    print(f"[DEBUG] Unauthorized or unrecognized face (Confidence: {confidence:.2f})")
                    img_name = f"unauthorized/unauth_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(img_name, frame)
                    messagebox.showwarning("Access Denied", "Unknown person detected.")

                self.log_attempt(name, status)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{name} - {status}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        self.display_image(frame)


        if test_mode:
            self.window.after(10, self.update_test_frame)
        elif face_detected_in_normal_mode:
            self.stop_system()
        else:
            self.window.after(10, self.update_recognition_frame)

    def update_recognition_frame(self):
        if not self.is_running:
            self.is_testing = False
            return
        self.process_recognition_frame(test_mode=False)

    def update_test_frame(self):
        if not self.is_running:
            self.is_testing = False
            return
        self.process_recognition_frame(test_mode=True)

    def update_collection_frame(self):
        if not self.is_collecting:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.stop_collection()
            return


        current_pose = self.collection_poses[self.current_pose_index]
        images_for_current_pose = self.collection_count % self.images_per_pose


        pose_text = f"Please look: {current_pose}"
        cv2.putText(frame, pose_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        if images_for_current_pose == 0 and self.collection_count > 0:
            if self.pose_start_time == 0:
                self.pose_start_time = cv2.getTickCount()

            elapsed_time = (cv2.getTickCount() - self.pose_start_time) / cv2.getTickFrequency()

            if elapsed_time < self.pose_delay:
                delay_text = f"Next pose in {int(self.pose_delay - elapsed_time) + 1}..."
                cv2.putText(frame, delay_text, (frame.shape[1] // 2 - 100, frame.shape[0] // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                self.display_image(frame)
                self.window.after(100, self.update_collection_frame)
                return
            else:
                self.pose_start_time = 0

        if len(faces) == 1 and (self.pose_start_time == 0):
            (x, y, w, h) = faces[0]
            face_img = gray[y:y + h, x:x + w]
            face_img = cv2.equalizeHist(face_img)
            face_img = cv2.resize(face_img, (200, 200))
            img_path = os.path.join("dataset", self.collection_username,
                                    f"{self.collection_username}_{self.collection_count + 1}.jpg")
            cv2.imwrite(img_path, face_img)
            self.collection_count += 1
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if self.collection_count % self.images_per_pose == 0 and self.collection_count < self.NUM_IMAGES_TO_COLLECT:
                self.current_pose_index += 1


        progress_text = f"Images: {self.collection_count}/{self.NUM_IMAGES_TO_COLLECT}"
        cv2.putText(frame, progress_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        self.display_image(frame)

        if self.collection_count >= self.NUM_IMAGES_TO_COLLECT:
            self.stop_collection()

            if messagebox.askyesno("Success",
                                   f"Dataset created for {self.collection_username}.\n\nDo you want to retrain the model now?"):
                self.train_model_gui()
        else:
            self.window.after(100, self.update_collection_frame)

    def display_image(self, frame):
        frame_height, frame_width, _ = frame.shape
        label_w, label_h = self.video_label.winfo_width(), self.video_label.winfo_height()

        scale = min(label_w / frame_width, label_h / frame_height)
        new_w, new_h = int(frame_width * scale), int(frame_height * scale)

        cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(cv2image).resize((new_w, new_h), Image.Resampling.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

    def stop_collection(self):
        self.is_collecting = False
        if self.cap:
            self.cap.release()

        self.video_label.config(image='', bg=self.BG_COLOR)
        self.status_label.config(text="Status: Idle")

        for text, btn in self.buttons.items():
            btn.config(state=tk.NORMAL if text != "Stop System" else tk.DISABLED)

    def log_attempt(self, name, status):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        file_exists = os.path.isfile(self.LOG_FILE)
        with open(self.LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Timestamp", "Name", "Status"])  # Write header
            writer.writerow([now, name, status])

    def view_access_log(self):
        if not os.path.exists(self.LOG_FILE):
            messagebox.showinfo("Info", "Access log is empty.", parent=self.window)
            return

        log_window = tk.Toplevel(self.window)
        log_window.configure(bg=self.BG_COLOR)
        log_window.title("Access Log")
        log_window.geometry("650x400")

        style = ttk.Style()
        style.theme_use("default")
        style.configure("Treeview", background=self.BTN_COLOR, foreground=self.TEXT_COLOR,
                        fieldbackground=self.BTN_COLOR, borderwidth=0, font=self.FONT_NORMAL)
        style.configure("Treeview.Heading", background=self.BG_COLOR, foreground=self.TEXT_COLOR,
                        font=self.FONT_HEADER, relief="flat")
        style.map("Treeview.Heading", background=[('active', self.BTN_HOVER)])

        tree_frame = tk.Frame(log_window, bg=self.BG_COLOR)
        tree_frame.pack(pady=10, padx=10, fill="both", expand=True)

        tree_scroll = tk.Scrollbar(tree_frame)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        log_tree = ttk.Treeview(tree_frame, yscrollcommand=tree_scroll.set, columns=("Timestamp", "Name", "Status"),
                                show='headings')
        tree_scroll.config(command=log_tree.yview)

        log_tree.column("Timestamp", anchor=tk.W, width=180)
        log_tree.column("Name", anchor=tk.CENTER, width=150)
        log_tree.column("Status", anchor=tk.W, width=150)

        log_tree.heading("Timestamp", text="Timestamp", anchor=tk.W)
        log_tree.heading("Name", text="Name", anchor=tk.CENTER)
        log_tree.heading("Status", text="Status", anchor=tk.W)

        log_tree.pack(fill="both", expand=True)

        def populate_tree():
            for item in log_tree.get_children():
                log_tree.delete(item)
            try:
                if os.path.exists(self.LOG_FILE):
                    with open(self.LOG_FILE, "r", newline="") as f:
                        reader = csv.reader(f)
                        header = next(reader, None)
                        log_data = list(reader)
                        for row in reversed(log_data):
                            if row: log_tree.insert("", tk.END, values=row)
            except (IOError, csv.Error) as e:
                messagebox.showerror("Error", f"Failed to read log file: {e}", parent=log_window)

        def clear_log_file():
            if messagebox.askyesno("Confirm",
                                   "Are you sure you want to clear the access log?\nThis action cannot be undone.",
                                   parent=log_window):
                if os.path.exists(self.LOG_FILE):
                    os.remove(self.LOG_FILE)
                populate_tree()

        clear_button = tk.Button(log_window, text="Clear Log", command=clear_log_file, bg=self.ERROR_COLOR,
                                 fg=self.TEXT_COLOR, font=self.FONT_BTN, relief=tk.FLAT)
        clear_button.pack(pady=(0, 10))

        populate_tree()

    def on_closing(self):
        if self.is_running:
            self.stop_system()
        if self.is_collecting:
            self.stop_collection()
        self.window.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = FaceRecognitionApp(root, "Smart Door Lock Control Panel")
    root.mainloop()
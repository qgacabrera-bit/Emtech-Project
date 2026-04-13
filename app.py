import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
import cv2
from PIL import Image, ImageTk
import os
import shutil
import threading
from datetime import datetime
import csv
import smtplib
from email.message import EmailMessage
import numpy as np

from train import train_model


class FaceRecognitionApp:
    def __init__(self, window, window_title):
        self.window = window
        self.admin_authenticated = False
        self.admin_password = os.getenv("APP_ADMIN_PASSWORD", "admin123")

        self.BG_COLOR = "#2E2E2E"
        self.TEXT_COLOR = "#FFFFFF"
        self.BTN_COLOR = "#4A4A4A"
        self.BTN_HOVER = "#5A5A5A"
        self.SUCCESS_COLOR = "#28A745"
        self.ERROR_COLOR = "#DC3545"
        self.INFO_COLOR = "#0D6EFD"
        self.FONT_HEADER = ("Segoe UI", 12, "bold")
        self.FONT_BTN = ("Segoe UI", 10, "bold")
        self.FONT_NORMAL = ("Segoe UI", 10)

        self.window.title(window_title)
        self.window.geometry("900x700")
        self.window.configure(bg=self.BG_COLOR)

        self.header_label = tk.Label(window, text="Smart Door Lock System", font=("Segoe UI", 22, "bold"),
                                     bg=self.BG_COLOR, fg=self.TEXT_COLOR)
        self.header_label.pack(pady=(20, 10))

        self.top_control_frame = tk.Frame(window, bg=self.BG_COLOR)
        self.top_control_frame.pack(pady=(0, 8), fill=tk.X)

        self.btn_frame = tk.Frame(window, bg=self.BG_COLOR)

        self.video_label = tk.Label(window, bg=self.BG_COLOR, borderwidth=2, relief="solid")
        self.video_label.pack(pady=10, padx=20, fill="both", expand=True)

        self.button_commands = {
            "Admin Mode": self.toggle_admin_mode,
            "Manage Authorized Users": self.manage_authorized_users,
            "Manage Banned Users": self.manage_banned_users,
            "Train Model": self.train_model_gui,
            "Start System": self.start_system,
            "Stop System": self.stop_system,
            "View Access Log": self.view_access_log,
            "Test System": self.test_system
        }

        self.buttons = {}
        for text, command in self.button_commands.items():
            button_parent = self.top_control_frame if text == "Stop System" else self.btn_frame
            btn = tk.Button(button_parent, text=text, command=command, font=self.FONT_BTN,
                            fg=self.TEXT_COLOR, bg=self.BTN_COLOR, activebackground=self.BTN_HOVER,
                            activeforeground=self.TEXT_COLOR, relief=tk.FLAT, width=18, height=1, pady=5)
            btn.bind("<Enter>", self.on_btn_enter)
            btn.bind("<Leave>", self.on_btn_leave)
            self.buttons[text] = btn

        self.buttons["Stop System"].config(state=tk.DISABLED)
        self._show_stop_button(False)
        self.buttons["Start System"].config(bg=self.SUCCESS_COLOR)
        self.buttons["Manage Authorized Users"].config(bg=self.INFO_COLOR)
        self.buttons["Manage Banned Users"].config(bg=self.ERROR_COLOR)
        self.admin_buttons = (
            "Manage Authorized Users",
            "Manage Banned Users",
            "Train Model",
            "View Access Log"
        )
        self._refresh_button_layout()

        self.status_label = tk.Label(window, text="Status: Idle", font=self.FONT_NORMAL, bg=self.BG_COLOR,
                                     fg=self.TEXT_COLOR, anchor='w')
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=5)
        self.btn_frame.pack(side=tk.BOTTOM, pady=10)

        self.cap = None
        self.is_running = False
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.banned_recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.model_loaded = False
        self.banned_model_loaded = False
        self.is_testing = False
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.label_map = {}
        self.banned_label_map = {}
        self.LOG_FILE = "access_log.csv"
        self.BANNED_LOG_FILE = "banned_access_log.csv"
        self.BANNED_MODEL_FILE = "banned_trainer.yml"
        self.BANNED_LABELS_FILE = "banned_labels.txt"
        self.banned_log_dir = "banned_logs"
        self.banned_dataset_path = os.getenv("BANNED_DATASET_PATH", "banned_dataset")
        self.ban_match_threshold = float(os.getenv("BANNED_MATCH_THRESHOLD", "70"))
        self.ban_alert_cooldown_seconds = int(os.getenv("BANNED_ALERT_COOLDOWN_SECONDS", "120"))
        self.last_ban_alert_times = {}
        self.session_banned_logged = set()
        self.is_collecting = False
        self.collection_username = None
        self.collection_count = 0
        self.collection_dataset_root = "dataset"
        self.collection_is_banned = False

        self.collection_poses = ["Center", "Left", "Right", "Up", "Down"]
        self.current_pose_index = 0
        self.images_per_pose = 15
        self.NUM_IMAGES_TO_COLLECT = self.images_per_pose * len(self.collection_poses)
        self.pose_start_time = 0
        self.pose_delay = 2

        os.makedirs("unauthorized", exist_ok=True)
        os.makedirs(self.banned_log_dir, exist_ok=True)
        os.makedirs(self.banned_dataset_path, exist_ok=True)

        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)

    def on_btn_enter(self, e):
        if e.widget['state'] == tk.NORMAL:
            e.widget['background'] = self.BTN_HOVER

    def on_btn_leave(self, e):
        original_color = self.SUCCESS_COLOR if e.widget['text'] == 'Start System' else self.INFO_COLOR if e.widget[
                                                                                                             'text'] == 'Manage Authorized Users' else self.ERROR_COLOR if e.widget['text'] == 'Manage Banned Users' else self.BTN_COLOR
        e.widget['background'] = original_color

    def toggle_admin_mode(self):
        if self.admin_authenticated:
            self.admin_authenticated = False
            self._set_admin_buttons_state(False)
            self._refresh_button_layout()
            self.status_label.config(text="Status: Idle")
            self.buttons["Admin Mode"].config(text="Admin Mode")
            return

        password = simpledialog.askstring("Admin Authentication", "Enter admin password:",
                                          parent=self.window, show="*")
        if password is None:
            return

        if password == self.admin_password:
            self.admin_authenticated = True
            self._set_admin_buttons_state(True)
            self._refresh_button_layout()
            self.status_label.config(text="Status: Admin Mode Enabled")
            self.buttons["Admin Mode"].config(text="Exit Admin")
            messagebox.showinfo("Success", "Admin mode enabled.", parent=self.window)
        else:
            messagebox.showerror("Error", "Invalid admin password.", parent=self.window)

    def _set_admin_buttons_state(self, enabled):
        state = tk.NORMAL if enabled else tk.DISABLED
        for button_name in self.admin_buttons:
            self.buttons[button_name].config(state=state)

    def _refresh_button_layout(self):
        for button in self.buttons.values():
            button.grid_forget()

        visible_buttons = ["Admin Mode"]
        if self.admin_authenticated:
            visible_buttons.extend([
                "Manage Authorized Users",
                "Manage Banned Users",
                "Train Model",
                "View Access Log"
            ])
        visible_buttons.extend(["Start System", "Test System"])

        for i, button_name in enumerate(visible_buttons):
            self.buttons[button_name].grid(row=i // 4, column=i % 4, padx=10, pady=8)

    def _show_stop_button(self, show):
        stop_btn = self.buttons["Stop System"]
        if show:
            stop_btn.pack(pady=2)
            stop_btn.config(state=tk.NORMAL)
        else:
            stop_btn.pack_forget()
            stop_btn.config(state=tk.DISABLED)

    def ensure_admin_mode(self):
        if self.admin_authenticated:
            return True

        messagebox.showwarning("Admin Required", "Enable Admin Mode to use this action.", parent=self.window)
        return False

    def add_user(self):
        if not self.ensure_admin_mode():
            return

        username = simpledialog.askstring("Input", "Enter username:", parent=self.window)
        if not username:
            return

        self.start_user_collection(username=username, dataset_root="dataset", is_banned=False)

    def manage_authorized_users(self):
        if not self.ensure_admin_mode():
            return
        self.open_user_manager_window(dataset_root="dataset", title="Authorized User Manager", is_banned=False)

    def manage_banned_users(self):
        if not self.ensure_admin_mode():
            return
        self.open_user_manager_window(dataset_root=self.banned_dataset_path, title="Banned User Manager", is_banned=True)

    def open_user_manager_window(self, dataset_root, title, is_banned):
        os.makedirs(dataset_root, exist_ok=True)

        manager_window = tk.Toplevel(self.window)
        manager_window.configure(bg=self.BG_COLOR)
        manager_window.title(title)
        manager_window.geometry("420x480")

        tk.Label(manager_window, text=title, bg=self.BG_COLOR, fg=self.TEXT_COLOR,
                 font=self.FONT_HEADER).pack(pady=10)

        listbox = tk.Listbox(manager_window, selectmode=tk.MULTIPLE, bg=self.BTN_COLOR, fg=self.TEXT_COLOR,
                             selectbackground=self.BTN_HOVER, relief=tk.FLAT, font=self.FONT_NORMAL)
        listbox.pack(pady=5, padx=20, fill=tk.BOTH, expand=True)

        action_frame = tk.Frame(manager_window, bg=self.BG_COLOR)
        action_frame.pack(pady=10)

        def refresh_users():
            listbox.delete(0, tk.END)
            users = sorted([
                name for name in os.listdir(dataset_root)
                if os.path.isdir(os.path.join(dataset_root, name))
            ])
            for user in users:
                listbox.insert(tk.END, user)

        def add_user_from_manager():
            prompt = "Enter banned person's name:" if is_banned else "Enter username:"
            username = simpledialog.askstring("Input", prompt, parent=manager_window)
            if not username:
                return

            self.start_user_collection(username=username, dataset_root=dataset_root, is_banned=is_banned)
            manager_window.destroy()

        def delete_selected_users():
            selected_indices = listbox.curselection()
            if not selected_indices:
                messagebox.showwarning("Warning", "No user selected", parent=manager_window)
                return

            selected_users = [listbox.get(i) for i in selected_indices]
            label = "banned users" if is_banned else "authorized users"

            confirm = messagebox.askyesno(
                "Confirm Deletion",
                f"Delete {', '.join(selected_users)} from {label}?\nThis action cannot be undone.",
                parent=manager_window
            )
            if not confirm:
                return

            deleted_count = 0
            for user in selected_users:
                user_path = os.path.join(dataset_root, user)
                try:
                    shutil.rmtree(user_path)
                    deleted_count += 1
                except OSError as e:
                    messagebox.showerror("Error", f"Error deleting {user}: {e}", parent=manager_window)

            if deleted_count == 0:
                return

            if is_banned:
                if self.train_banned_model():
                    messagebox.showinfo("Success", f"Deleted {deleted_count} banned user(s). Banned model refreshed.", parent=manager_window)
                else:
                    messagebox.showinfo("Success", f"Deleted {deleted_count} banned user(s). No banned model available (need at least 2 banned images).", parent=manager_window)
            else:
                self.sync_authorized_model_after_deletion(deleted_count, manager_window)

            refresh_users()

        tk.Button(action_frame, text="Add", command=add_user_from_manager, bg=self.SUCCESS_COLOR,
                  fg=self.TEXT_COLOR, font=self.FONT_BTN, relief=tk.FLAT, width=10).grid(row=0, column=0, padx=5)
        tk.Button(action_frame, text="Delete", command=delete_selected_users, bg=self.ERROR_COLOR,
                  fg=self.TEXT_COLOR, font=self.FONT_BTN, relief=tk.FLAT, width=10).grid(row=0, column=1, padx=5)
        tk.Button(action_frame, text="Refresh", command=refresh_users, bg=self.BTN_COLOR,
                  fg=self.TEXT_COLOR, font=self.FONT_BTN, relief=tk.FLAT, width=10).grid(row=0, column=2, padx=5)

        tk.Button(manager_window, text="Close", command=manager_window.destroy, bg=self.BTN_COLOR,
                  fg=self.TEXT_COLOR, font=self.FONT_NORMAL, relief=tk.FLAT).pack(pady=(0, 10))

        refresh_users()

    def add_banned_user(self):
        if not self.ensure_admin_mode():
            return

        username = simpledialog.askstring("Input", "Enter banned person's name:", parent=self.window)
        if not username:
            return

        self.start_user_collection(username=username, dataset_root=self.banned_dataset_path, is_banned=True)

    def start_user_collection(self, username, dataset_root, is_banned):
        self.collection_username = username
        self.collection_dataset_root = dataset_root
        self.collection_is_banned = is_banned

        self.collection_count = 0
        self.current_pose_index = 0
        self.pose_start_time = 0
        self.is_collecting = True

        user_path = os.path.join(self.collection_dataset_root, self.collection_username)
        os.makedirs(user_path, exist_ok=True)

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open webcam.")
            self.stop_collection()
            return

        for btn in self.buttons.values():
            btn.config(state=tk.DISABLED)

        role_text = "banned user" if self.collection_is_banned else "authorized user"
        self.status_label.config(
            text=f"Status: Collecting images for {role_text} {self.collection_username}. Please look at the camera.")
        self.update_frame()

    def delete_user(self):
        if not self.ensure_admin_mode():
            return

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

    def delete_banned_user(self):
        if not self.ensure_admin_mode():
            return

        dataset_path = self.banned_dataset_path
        if not os.path.exists(dataset_path) or not os.listdir(dataset_path):
            messagebox.showinfo("Info", "No banned users found in the dataset to delete.", parent=self.window)
            return

        users = [name for name in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, name))]
        if not users:
            messagebox.showinfo("Info", "No banned users found in the dataset to delete.", parent=self.window)
            return

        del_window = tk.Toplevel(self.window)
        del_window.configure(bg=self.BG_COLOR)
        del_window.title("Delete Banned User")
        del_window.geometry("350x400")

        tk.Label(del_window, text="Select banned user(s) to delete:", bg=self.BG_COLOR, fg=self.TEXT_COLOR,
                 font=self.FONT_HEADER).pack(pady=10)

        listbox = tk.Listbox(del_window, selectmode=tk.MULTIPLE, bg=self.BTN_COLOR, fg=self.TEXT_COLOR,
                             selectbackground=self.BTN_HOVER, relief=tk.FLAT, font=self.FONT_NORMAL)
        for user in users:
            listbox.insert(tk.END, user)
        listbox.pack(pady=5, padx=20, fill=tk.BOTH, expand=True)

        def confirm_delete():
            selected_indices = listbox.curselection()
            if not selected_indices:
                messagebox.showwarning("Warning", "No banned user selected", parent=del_window)
                return

            selected_users = [listbox.get(i) for i in selected_indices]

            confirm = messagebox.askyesno(
                "Confirm Deletion",
                f"Are you sure you want to delete {', '.join(selected_users)} from banned users?\nThis action cannot be undone.",
                parent=del_window
            )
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
                if deleted_count > 0:
                    if self.train_banned_model():
                        messagebox.showinfo("Success", f"Deleted {deleted_count} banned user(s). Banned model refreshed.", parent=self.window)
                    else:
                        messagebox.showinfo("Success", f"Deleted {deleted_count} banned user(s). No banned model available (need at least 2 banned images).", parent=self.window)

        delete_button = tk.Button(del_window, text="Delete Selected", command=confirm_delete, bg=self.ERROR_COLOR,
                                  fg=self.TEXT_COLOR, font=self.FONT_BTN, relief=tk.FLAT)
        delete_button.pack(pady=10)

        cancel_button = tk.Button(del_window, text="Cancel", command=del_window.destroy, bg=self.BTN_COLOR,
                                  fg=self.TEXT_COLOR, font=self.FONT_NORMAL, relief=tk.FLAT)
        cancel_button.pack(pady=5)

    def train_model_gui(self):
        if not self.ensure_admin_mode():
            return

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

    def sync_authorized_model_after_deletion(self, deleted_count, parent_window):
        remaining_images = 0
        dataset_root = "dataset"

        if os.path.isdir(dataset_root):
            for name in os.listdir(dataset_root):
                person_path = os.path.join(dataset_root, name)
                if not os.path.isdir(person_path):
                    continue
                for file_name in os.listdir(person_path):
                    if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                        remaining_images += 1

        if remaining_images < 2:
            if os.path.exists("trainer.yml"):
                os.remove("trainer.yml")
            if os.path.exists("labels.txt"):
                os.remove("labels.txt")

            self.model_loaded = False
            self.label_map.clear()
            messagebox.showinfo(
                "Model Updated",
                f"Deleted {deleted_count} authorized user(s).\n\nNot enough images remain to train a model, so the old model was cleared.",
                parent=parent_window,
            )
            return

        self.status_label.config(text="Status: Retraining model after deletion...")
        self.window.update_idletasks()
        try:
            train_model()
            self.load_model()
            messagebox.showinfo(
                "Model Updated",
                f"Deleted {deleted_count} authorized user(s).\n\nAuthorized model retrained successfully.",
                parent=parent_window,
            )
        except Exception as e:
            messagebox.showerror("Error", f"Deleted users but failed to retrain model: {e}", parent=parent_window)
        finally:
            self.status_label.config(text="Status: Idle")

    def start_system(self):
        self.session_banned_logged.clear()

        self.model_loaded = False
        if os.path.exists("trainer.yml") and os.path.exists("labels.txt"):
            self.load_model()
        self.load_banned_model()

        if not self.model_loaded and not self.banned_model_loaded:
            messagebox.showerror("Error", "No trained models found. Add and train at least one authorized or banned user.")
            return

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open webcam.")
            return

        self.is_running = True
        self._show_stop_button(False)
        for text, btn in self.buttons.items():
            if text != "Stop System":
                btn.config(state=tk.DISABLED)

        self.status_label.config(text="Status: System Running...")
        self.update_frame()

    def stop_system(self):
        self.is_running = False
        self.is_testing = False
        self.session_banned_logged.clear()
        self._show_stop_button(False)
        if self.cap:
            self.cap.release()
        self.video_label.config(image='', bg=self.BG_COLOR)

        for text, btn in self.buttons.items():
            if text != "Stop System":
                btn.config(state=tk.NORMAL)
        self._set_admin_buttons_state(self.admin_authenticated)
        self.status_label.config(text="Status: Idle")

    def update_frame(self):
        if self.is_testing:
            self.update_test_frame()
        elif self.is_collecting:
            self.update_collection_frame()
        elif self.is_running:
            self.update_recognition_frame()

    def test_system(self):
        self.model_loaded = False
        self.banned_model_loaded = False
        self.session_banned_logged.clear()
        if os.path.exists("trainer.yml") and os.path.exists("labels.txt"):
            self.load_model()
        self.load_banned_model()

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open webcam.")
            return

        self.is_testing = True
        self.is_running = True
        self._show_stop_button(True)
        for text, btn in self.buttons.items():
            if text != "Stop System":
                btn.config(state=tk.DISABLED)

        self.status_label.config(text="Status: Test Mode Running...")
        self.update_frame()

    def load_model(self):
        self.recognizer.read("trainer.yml")
        self.label_map.clear()
        with open("labels.txt", "r") as f:
            for line in f:
                id_, name = line.strip().split(",")
                self.label_map[int(id_)] = name
        self.model_loaded = True

    def train_banned_model(self):
        self.banned_label_map.clear()
        self.banned_model_loaded = False

        if not os.path.isdir(self.banned_dataset_path):
            return False

        face_samples = []
        ids = []
        current_id = 0

        for name in sorted(os.listdir(self.banned_dataset_path)):
            person_path = os.path.join(self.banned_dataset_path, name)
            if not os.path.isdir(person_path):
                continue

            self.banned_label_map[current_id] = name
            for file_name in os.listdir(person_path):
                if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue

                img_path = os.path.join(person_path, file_name)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                img = cv2.equalizeHist(img)
                img = cv2.resize(img, (200, 200))
                face_samples.append(img)
                ids.append(current_id)

            current_id += 1

        if len(face_samples) < 2:
            if os.path.exists(self.BANNED_MODEL_FILE):
                os.remove(self.BANNED_MODEL_FILE)
            if os.path.exists(self.BANNED_LABELS_FILE):
                os.remove(self.BANNED_LABELS_FILE)
            print("[WARN] Banned model not trained: need at least 2 face samples in banned dataset.")
            return False

        try:
            self.banned_recognizer.train(face_samples, np.array(ids))
            self.banned_recognizer.write(self.BANNED_MODEL_FILE)
            with open(self.BANNED_LABELS_FILE, "w") as f:
                for id_, name in self.banned_label_map.items():
                    f.write(f"{id_},{name}\n")
            self.banned_model_loaded = True
            return True
        except cv2.error as e:
            print(f"[ERROR] Failed to train banned model: {e}")
            self.banned_model_loaded = False
            return False

    def load_banned_model(self):
        self.banned_label_map.clear()
        self.banned_model_loaded = False

        if os.path.exists(self.BANNED_MODEL_FILE) and os.path.exists(self.BANNED_LABELS_FILE):
            try:
                self.banned_recognizer.read(self.BANNED_MODEL_FILE)
                with open(self.BANNED_LABELS_FILE, "r") as f:
                    for line in f:
                        id_, name = line.strip().split(",")
                        self.banned_label_map[int(id_)] = name
                self.banned_model_loaded = True
                return
            except Exception as e:
                print(f"[WARN] Could not load banned model files, retraining from dataset: {e}")

        self.train_banned_model()

    def predict_banned_face(self, face_roi):
        if not self.banned_model_loaded:
            return False, None, None

        banned_id, banned_confidence = self.banned_recognizer.predict(face_roi)
        banned_name = self.banned_label_map.get(banned_id)

        if banned_name is None:
            return False, None, None

        return banned_confidence < self.ban_match_threshold, banned_name, banned_confidence

    def save_banned_snapshot(self, frame, banned_name):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = banned_name.replace(" ", "_")
        img_name = f"ban_{safe_name}_{timestamp}.jpg"
        img_path = os.path.join(self.banned_log_dir, img_name)
        cv2.imwrite(img_path, frame)
        return img_path, timestamp

    def should_send_ban_alert(self, banned_name):
        now = datetime.now()
        last_sent = self.last_ban_alert_times.get(banned_name)
        if last_sent and (now - last_sent).total_seconds() < self.ban_alert_cooldown_seconds:
            return False
        self.last_ban_alert_times[banned_name] = now
        return True

    def send_ban_alert_email(self, banned_name, timestamp, image_path):
        smtp_host = os.getenv("SMTP_HOST")
        smtp_port = int(os.getenv("SMTP_PORT", "587"))
        smtp_user = os.getenv("SMTP_USER")
        smtp_password = os.getenv("SMTP_PASSWORD")
        smtp_use_tls = os.getenv("SMTP_USE_TLS", "true").lower() == "true"
        mail_from = os.getenv("ALERT_EMAIL_FROM", smtp_user if smtp_user else "")
        mail_to_raw = os.getenv("ALERT_EMAIL_TO", "")
        recipients = [email.strip() for email in mail_to_raw.split(",") if email.strip()]

        if not smtp_host or not recipients or not mail_from:
            print("[WARN] Ban alert email skipped: missing SMTP_HOST/ALERT_EMAIL_TO/ALERT_EMAIL_FROM.")
            return

        msg = EmailMessage()
        msg["Subject"] = f"Banned Person Detected: {banned_name}"
        msg["From"] = mail_from
        msg["To"] = ", ".join(recipients)
        msg.set_content(
            f"A banned person was detected by Smart Door Lock System.\n\n"
            f"Name: {banned_name}\n"
            f"Timestamp: {timestamp}\n"
            f"Snapshot: {image_path}\n"
        )

        try:
            with open(image_path, "rb") as img_file:
                img_data = img_file.read()
            msg.add_attachment(img_data, maintype="image", subtype="jpeg", filename=os.path.basename(image_path))
        except OSError as e:
            print(f"[WARN] Could not attach banned snapshot: {e}")

        try:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
                if smtp_use_tls:
                    server.starttls()
                if smtp_user and smtp_password:
                    server.login(smtp_user, smtp_password)
                server.send_message(msg)
            print(f"[INFO] Ban alert email sent for {banned_name}")
        except Exception as e:
            print(f"[ERROR] Failed to send ban alert email: {e}")

    def log_banned_attempt(self, timestamp, banned_name, image_path, confidence):
        file_exists = os.path.isfile(self.BANNED_LOG_FILE)
        with open(self.BANNED_LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Timestamp", "Name", "Confidence", "ImagePath"])
            writer.writerow([timestamp, banned_name, f"{confidence:.2f}", image_path])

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

        if test_mode and not self.model_loaded and not self.banned_model_loaded:
            overlay_text = f"Test Mode - Camera OK | Faces detected: {len(faces)}"
            cv2.putText(frame, overlay_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
                cv2.putText(frame, "Unknown", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            self.display_image(frame)
            self.window.after(10, self.update_test_frame)
            return

        faces_to_process = faces if test_mode else (faces[:1] if len(faces) > 0 else [])

        face_detected_in_normal_mode = False

        for (x, y, w, h) in faces_to_process:
            face_roi = gray[y:y + h, x:x + w]
            face_roi = cv2.equalizeHist(face_roi)
            face_roi = cv2.resize(face_roi, (200, 200))

            is_banned, banned_name, banned_confidence = self.predict_banned_face(face_roi)

            if is_banned:
                status = f"ACCESS DENIED - BANNED: {banned_name}"
                color = (0, 0, 255)
                print(f"[DEBUG] Banned face detected: {banned_name} (Confidence: {banned_confidence:.2f})")

                if (not test_mode) and banned_name not in self.session_banned_logged:
                    image_path, timestamp = self.save_banned_snapshot(frame, banned_name)
                    self.log_banned_attempt(timestamp, banned_name, image_path, banned_confidence)

                    if self.should_send_ban_alert(banned_name):
                        self.send_ban_alert_email(banned_name, timestamp, image_path)

                    self.session_banned_logged.add(banned_name)

                if not test_mode:
                    messagebox.showwarning("Access Denied", f"Banned person detected: {banned_name}")
                    self.log_attempt(banned_name, status)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, status, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if not test_mode:
                    face_detected_in_normal_mode = True
                continue

            if self.model_loaded:
                id_, confidence = self.recognizer.predict(face_roi)
                name = self.label_map.get(id_, "Unknown")
            else:
                id_, confidence = -1, 9999.0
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
            img_path = os.path.join(self.collection_dataset_root, self.collection_username,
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
            was_banned_collection = self.collection_is_banned
            collected_name = self.collection_username
            self.stop_collection()

            if was_banned_collection:
                if self.train_banned_model():
                    messagebox.showinfo("Success",
                                        f"Banned dataset created for {collected_name}. Banned model trained and refreshed.")
                else:
                    messagebox.showinfo("Success",
                                        f"Banned dataset created for {collected_name}. Need at least 2 banned images to train a model.")
            else:
                if messagebox.askyesno("Success",
                                       f"Dataset created for {collected_name}.\n\nDo you want to retrain the model now?"):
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
        self._show_stop_button(False)
        if self.cap:
            self.cap.release()

        self.collection_dataset_root = "dataset"
        self.collection_is_banned = False

        self.video_label.config(image='', bg=self.BG_COLOR)
        self.status_label.config(text="Status: Idle")

        for text, btn in self.buttons.items():
            btn.config(state=tk.DISABLED if text == "Stop System" else tk.NORMAL)
        self._set_admin_buttons_state(self.admin_authenticated)

    def log_attempt(self, name, status):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        file_exists = os.path.isfile(self.LOG_FILE)
        with open(self.LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Timestamp", "Name", "Status"])  # Write header
            writer.writerow([now, name, status])

    def view_access_log(self):
        if not self.ensure_admin_mode():
            return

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
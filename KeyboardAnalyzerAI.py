import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
import os
from vmbpy import *
from queue import Queue
from typing import Optional
import sys
from skimage.metrics import structural_similarity as ssim
import pyodbc
from PIL import Image, ImageTk
import threading
import time
from math import cos, sin, pi
import re
from ultralytics import YOLO
import torch

#spinner

class CircularSpinner(tk.Canvas):
    def __init__(self, parent, radius=15, width=3, color='#899fad'):
        self.radius = radius
        self.width = width
        self.color = color
        self.size = 2 * (radius + width)
        
        tk.Canvas.__init__(self, parent, 
                          width=self.size, 
                          height=self.size,
                          highlightthickness=0)
        
        self.center = radius + width
        self.angle = 0
        self.dots = 8
        self.dot_radius = 3
        self.active_dot = 0
        self.running = False
        self.animation_id = None
        
        # Create all dots (initially hidden)
        self.dot_items = []
        for i in range(self.dots):
            angle = 2 * pi * i / self.dots
            x = self.center + (radius - 5) * cos(angle)
            y = self.center + (radius - 5) * sin(angle)
            dot = self.create_oval(x-self.dot_radius, y-self.dot_radius,
                                 x+self.dot_radius, y+self.dot_radius,
                                 fill='', outline='')
            self.dot_items.append(dot)
    
    def start(self):
        if not self.running:
            self.running = True
            self.active_dot = 0
            self._animate()
    
    def stop(self):
        self.running = False
        if self.animation_id:
            self.after_cancel(self.animation_id)
            self.animation_id = None
        # Hide all dots when stopped
        for dot in self.dot_items:
            self.itemconfig(dot, fill='', outline='')
    
    def _animate(self):
        if not self.running:
            return
            
        # Hide all dots
        for dot in self.dot_items:
            self.itemconfig(dot, fill='', outline='')
        
        # Show the active dot with full color
        self.itemconfig(self.dot_items[self.active_dot], 
                       fill=self.color, outline=self.color)
        
        # Show adjacent dots with fading color
        for i in range(1, 3):
            prev_idx = (self.active_dot - i) % self.dots
            next_idx = (self.active_dot + i) % self.dots
            
            # Calculate fading color
            intensity = int(255 * (1 - i/3))
            faded_color = self._fade_color(self.color, intensity)
            
            self.itemconfig(self.dot_items[prev_idx], 
                          fill=faded_color, outline=faded_color)
            self.itemconfig(self.dot_items[next_idx], 
                          fill=faded_color, outline=faded_color)
        
        # Move to next dot
        self.active_dot = (self.active_dot + 1) % self.dots
        self.animation_id = self.after(100, self._animate)
    
    def _fade_color(self, hex_color, intensity):
        """Helper to create faded color"""
        rgb = []
        for i in (1, 3, 5):
            decimal = int(hex_color[i:i+2], 16)
            rgb.append(int(decimal * (intensity/255)))
        
        return '#%02x%02x%02x' % tuple(rgb)

class DatasetHandler:
    """Handler for dataset camera capture"""
    def __init__(self, app):
        self.app = app
        self.frame_queue = Queue(1)
    
    def __call__(self, cam: Camera, stream: Stream, frame: Frame):
        if frame.get_status() == FrameStatus.Complete:
            # Convert frame to OpenCV format
            display = frame.convert_pixel_format(PixelFormat.Bgr8)
            self.frame_queue.put(display.as_opencv_image(), True)
        cam.queue_frame(frame)
    
    def get_frame(self):
        try:
            return self.frame_queue.get_nowait()
        except:
            return None

class SearchableDropdown(ttk.Frame):
    def __init__(self, parent, values, label_text=None, width=25, height=5):
        super().__init__(parent)
        self.values = values
        self.filtered_values = values.copy()
        self._entry_var = tk.StringVar()
        
        # Create label if provided
        if label_text:
            self.label = ttk.Label(self, text=label_text)
            self.label.pack(side=tk.TOP, anchor=tk.W, padx=5, pady=2)
        
        # Create entry field
        self.entry = ttk.Entry(self, textvariable=self.entry_var, width=width)
        self.entry.pack(side=tk.TOP, fill=tk.X, padx=5, pady=(0,5))
        
        # Create dropdown listbox
        self.listbox_frame = ttk.Frame(self, padding=(0))
        self.listbox = tk.Listbox(
            self.listbox_frame, 
            height=height,
            width=width,
            selectbackground="#4a98f7",
            selectforeground="white",
            activestyle="none",
            relief="solid",
            highlightthickness=0
        )
        self.scrollbar = ttk.Scrollbar(self.listbox_frame, orient=tk.VERTICAL)
        
        # Pack listbox and scrollbar
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0,0))
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Configure scrollbar
        self.listbox.config(yscrollcommand=self.scrollbar.set)
        self.scrollbar.config(command=self.listbox.yview)
        
        # Populate initial values
        self.update_listbox()
        
        # Bind events
        self.entry.bind("<KeyRelease>", self.on_keyrelease)
        self.entry.bind("<Down>", self.on_down)
        self.entry.bind("<Up>", self.on_up)
        self.entry.bind("<Return>", self.on_return)
        self.entry.bind("<Tab>", self.on_tab)
        self.entry.bind("<Escape>", self.hide_dropdown)
        self.entry.bind("<FocusIn>", self.on_focus_in)
        self.entry.bind("<FocusOut>", self.on_focus_out)
        self.listbox.bind("<Button-1>", self.on_listbox_click)
        self.listbox.bind("<Return>", self.on_listbox_return)
        self.listbox.bind("<Escape>", self.hide_dropdown)
        
        # Track dropdown state
        self.dropdown_shown = False
        self.listbox_frame.pack_forget()

    @property
    def entry_var(self):
        return self._entry_var
        
    @entry_var.setter
    def entry_var(self, var):
        self._entry_var = var
        self.entry.config(textvariable=var)

    def on_focus_in(self, event):
        """Show dropdown when entry gets focus"""
        # Reset filtered values to show all options
        self.filtered_values = self.values.copy()
        self.update_listbox()
        
        if not self.dropdown_shown and self.filtered_values:
            self.show_dropdown()

    def on_focus_out(self, event):
        """Hide dropdown when focus leaves, with small delay"""
        if self.dropdown_shown:
            self.after(150, self.hide_dropdown)

    def on_keyrelease(self, event):
        """Filter values as user types"""
        # Skip if arrow keys or other special keys
        if event.keysym in ('Up', 'Down', 'Return', 'Escape', 'Tab'):
            return
            
        search_term = self.entry_var.get().lower()
        self.filtered_values = [
            val for val in self.values 
            if search_term in val.lower()
        ]
        self.update_listbox()
        
        if self.filtered_values:
            if not self.dropdown_shown:
                self.show_dropdown()
            # Select first item automatically
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(0)
            self.listbox.activate(0)
        else:
            self.hide_dropdown()

    def update_listbox(self):
        """Update listbox with filtered values"""
        self.listbox.delete(0, tk.END)
        for value in self.filtered_values:
            self.listbox.insert(tk.END, value)
    
    def show_dropdown(self):
        """Show the dropdown list"""
        if not self.dropdown_shown and self.filtered_values:
            self.listbox_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=(0,5))
            self.dropdown_shown = True
            # Select first item by default
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(0)
            self.listbox.activate(0)

    def hide_dropdown(self):
        """Hide the dropdown list"""
        if self.dropdown_shown:
            self.listbox_frame.pack_forget()
            self.dropdown_shown = False
            # Reset filtered values when hiding
            self.filtered_values = self.values.copy()
            self.update_listbox()
    
    def on_down(self, event):
        """Handle down arrow key"""
        if not self.dropdown_shown:
            self.show_dropdown()
            return "break"
        
        if self.listbox.size() > 0:
            current = self.listbox.curselection()
            if not current:
                idx = 0
            else:
                idx = min(current[0] + 1, self.listbox.size() - 1)
            
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(idx)
            self.listbox.activate(idx)
            self.listbox.see(idx)
        return "break"
    
    def on_up(self, event):
        """Handle up arrow key"""
        if not self.dropdown_shown:
            self.show_dropdown()
            return "break"
        
        if self.listbox.size() > 0:
            current = self.listbox.curselection()
            if not current:
                idx = self.listbox.size() - 1
            else:
                idx = max(current[0] - 1, 0)
            
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(idx)
            self.listbox.activate(idx)
            self.listbox.see(idx)
        return "break"
    
    def on_return(self, event):
        """Handle return key in entry"""
        if self.dropdown_shown and self.listbox.curselection():
            self.select_value()
            return "break"
        return None
    
    def on_tab(self, event):
        """Handle tab key"""
        if self.dropdown_shown and self.listbox.curselection():
            self.select_value()
        return None  # Allow default tab behavior
    
    def on_listbox_click(self, event):
        """Handle mouse click in listbox"""
        index = self.listbox.nearest(event.y)
        if index >= 0:
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(index)
            self.listbox.activate(index)
            self.select_value()
    
    def on_listbox_return(self, event):
        """Handle return key in listbox"""
        self.select_value()
        return "break"
    
    def select_value(self):
        """Select current item and close dropdown"""
        if self.listbox.curselection():
            selected = self.listbox.get(self.listbox.curselection())
            self.entry_var.set(selected)
            self.hide_dropdown()
            self.entry.focus()
            self.entry.event_generate("<<ComboboxSelected>>")
    
    def get(self):
        """Get current value"""
        return self.entry_var.get()
    
    def set(self, value):
        """Set current value"""
        self.entry_var.set(value)
        # Reset filtered values to show all options when value is set (especially when clearing)
        self.filtered_values = self.values.copy()
        self.update_listbox()
    
class KeyboardDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Keyboard Detection System")
        self.root.geometry("1400x900")  # Increased window size
        self.is_capturing_dataset = False
        self.is_comparing = False

        # Initialize YOLO model for keyboard detection
        self.keyboard_model = YOLO('yolov8n.pt')  # Using pretrained model
        # For better accuracy, you can train a custom model on keyboard images and use:
        # self.keyboard_model = YOLO('path/to/custom_keyboard_model.pt')

        # Initialize dropdown data attributes
        self.all_makes = []
        self.all_models = []
        self.all_layouts = []
        self.all_languages = []

        style = ttk.Style()
        style.configure('TEntry', padding=5)
        style.configure('TCombobox', padding=5)
        style.configure('TListbox', padding=5)

        # Load paths from database
        paths = self.get_application_paths()
        self.dataset_path = paths['dataset']
        self.save_path = paths['feature_pattern']
        self.result_save_path = paths['results']

        # Load dropdown data before creating widgets
        self.load_dropdown_data()

        # Verify network paths are accessible
        self.check_network_path_accessibility()
        
        # Variables
        self.camera = None
        self.vmb_system = None
        self.serial_number = tk.StringVar()
        self.make = tk.StringVar()
        self.model = tk.StringVar()
        self.layout = tk.StringVar()
        self.language = tk.StringVar()
        self.result_text = tk.StringVar()
        self.camera_status = tk.StringVar(value="Camera: Off")
        self.model_verdict = tk.StringVar(value="Model Detection: Waiting")
        self.loading = False
        
        # Dataset variables
        self.dataset_make = tk.StringVar()
        self.dataset_model = tk.StringVar()
        self.dataset_layout = tk.StringVar()
        self.dataset_language = tk.StringVar()
        self.dataset_status = tk.StringVar(value="")
        
        # Create main frames
        self.create_widgets()
        
        # Focus on serial number entry when window opens
        self.serial_entry.focus_set()
        
        # Bind Enter key to trigger the scan
        self.serial_entry.bind('<Return>', lambda event: self.process_serial_number())

    def extract_keyboard(self, image_path, is_reference=False):
        """
        Improved keyboard extraction that aggressively removes:
        - Touchpad areas
        - Branding stickers
        - Non-keyboard regions
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image at {image_path}")

        # Run YOLO detection to find keyboard
        results = self.keyboard_model(img)
        
        keyboard_boxes = []
        for result in results:
            for box in result.boxes:
                if box.cls == 66:  # Keyboard class
                    keyboard_boxes.append(box.xyxy[0].cpu().numpy())
        
        if not keyboard_boxes:
            print("Warning: No keyboard detected in image")
            return img, image_path

        largest_box = max(keyboard_boxes, key=lambda box: (box[2]-box[0])*(box[3]-box[1]))
        x1, y1, x2, y2 = map(int, largest_box)
        
        # Initial conservative crop with padding
        kbd_height = y2 - y1
        kbd_width = x2 - x1
        pad_w = int(0.05 * kbd_width)  # 5% padding
        pad_h = int(0.05 * kbd_height)  # 5% padding
        
        # Get padded keyboard area
        keyboard_img = img[max(0,y1-pad_h):min(img.shape[0],y2+pad_h), 
                        max(0,x1-pad_w):min(img.shape[1],x2+pad_w)]
        
        # Convert to HSV for better color segmentation
        hsv = cv2.cvtColor(keyboard_img, cv2.COLOR_BGR2HSV)
        
        # Create mask for key areas - more aggressive for dataset images
        if is_reference:
            # For reference images (clean keyboard shots)
            lower = np.array([0, 0, 200])
            upper = np.array([180, 30, 255])
        else:
            # For test images (may have different lighting)
            lower = np.array([0, 0, 100])
            upper = np.array([180, 50, 200])
        
        mask = cv2.inRange(hsv, lower, upper)
        
        # Additional processing for dataset images to remove non-key elements
        if is_reference:
            # Morphological operations to clean up the mask
            kernel = np.ones((3,3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
            
            # Find contours of key areas
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Combine all key contours
                all_points = np.concatenate(contours)
                x, y, w, h = cv2.boundingRect(all_points)
                
                # Expand slightly to ensure all keys are included
                x, y = max(0, x-15), max(0, y-15)  # Increased padding for dataset
                w, h = min(keyboard_img.shape[1]-x, w+30), min(keyboard_img.shape[0]-y, h+30)
                
                # Apply final crop
                keyboard_img = keyboard_img[y:y+h, x:x+w]
                
                # Additional check to remove bottom area (where touchpad might be)
                keyboard_img = keyboard_img[:int(h*0.9), :]  # Remove bottom 10%
        
        # Save with appropriate naming
        base, ext = os.path.splitext(image_path)
        suffix = "_ref_cropped" if is_reference else "_cropped"
        cropped_path = f"{base}{suffix}{ext}"
        cv2.imwrite(cropped_path, keyboard_img)
        
        return keyboard_img, cropped_path

    def sanitize_filename_component(self, text):
        """Sanitize a string to be used as part of a filename"""
        if not text:
            return ""
        # Replace spaces and special characters with empty string
        return re.sub(r'[^\w]', '', str(text))

    def check_network_path_accessibility(self):
        """Check if network paths are accessible"""
        paths = [
            (self.dataset_path, "Dataset"),
            (self.save_path, "Feature Pattern"),
            (self.result_save_path, "Results")
        ]
        
        for path, name in paths:
            try:
                # Try to list directory to check accessibility
                if not os.path.exists(path):
                    raise ValueError(f"{name} path not accessible: {path}")
                # Try to create a test file to check write permissions
                test_file = os.path.join(path, 'test.tmp')
                with open(test_file, 'w') as f:
                    f.write('test')
                os.remove(test_file)
            except Exception as e:
                messagebox.showerror("Path Error", 
                    f"Cannot access {name} path at {path}\n"
                    f"Error: {str(e)}\n\n"
                    "Please ensure:\n"
                    "1. The network path exists and is shared\n"
                    "2. You have proper permissions\n"
                    "3. The path is correctly formatted (e.g., \\\\server\\share)")
                self.root.destroy()
                sys.exit(1)
    
    def get_application_paths(self):
        """Fetch all application paths from the database"""
        conn_str = (
            'DRIVER={ODBC Driver 17 for SQL Server};'
            'SERVER=192.168.2.6;'
            'DATABASE=TrackingModule;'
            'UID=sa;'
            'PWD=a2ca2ca2c;'
        )
        
        paths = {
            'dataset': None,
            'feature_pattern': None,
            'results': None
        }
        
        try:
            conn = pyodbc.connect(conn_str)
            cursor = conn.cursor()
            
            cursor.execute("SELECT PathType, PathValue FROM KeyboardAnalyzerPaths")
            rows = cursor.fetchall()
            
            for row in rows:
                path_type = row.PathType.lower()
                path_value = row.PathValue
                
                # Convert to proper network path format if needed
                if path_value.startswith('192.168.'):
                    # First replace forward slashes with backslashes
                    path_value = path_value.replace("/", "\\")
                    # Then add the UNC prefix
                    path_value = "\\\\" + path_value
                
                if path_type == 'dataset':
                    paths['dataset'] = path_value
                elif path_type == 'featurepattern':
                    paths['feature_pattern'] = path_value
                elif path_type == 'results':
                    paths['results'] = path_value
                    
            # Verify all paths were loaded
            for key, value in paths.items():
                if value is None:
                    raise ValueError(f"Missing path for {key} in database")
                    
        except Exception as e:
            messagebox.showerror("Database Error", 
                f"Critical: Could not fetch paths from database.\n{str(e)}")
            self.root.destroy()  # Close application if paths not available
            sys.exit(1)
        finally:
            if 'conn' in locals():
                conn.close()
        
        return paths
    
    def reset_dataset_form(self):
        """Reset all fields in the dataset tab"""
        # Clear all variables
        self.dataset_make.set('')
        self.dataset_model.set('')
        self.dataset_layout.set('')
        self.dataset_language.set('')
        self.dataset_status.set('')
        
        # Reset model dropdown to disabled state and clear its values
        self.model_dropdown.entry.config(state="disabled")
        self.model_dropdown.values = []
        self.model_dropdown.filtered_values = []
        self.model_dropdown.update_listbox()
        
        # Reset other dropdowns to show all options
        self.make_dropdown.filtered_values = self.make_dropdown.values.copy()
        self.make_dropdown.update_listbox()
        
        self.layout_dropdown.filtered_values = self.layout_dropdown.values.copy()
        self.layout_dropdown.update_listbox()
        
        self.language_dropdown.filtered_values = self.language_dropdown.values.copy()
        self.language_dropdown.update_listbox()
        
        # Clear the preview image by creating a blank image
        blank_img = Image.new('RGB', (100, 100), (240, 240, 240))
        blank_photo = ImageTk.PhotoImage(blank_img)
        self.preview_label.img = blank_photo  # Keep a reference to prevent garbage collection
        self.preview_label.config(image=blank_photo)
        
        # Set focus back to make dropdown
        self.make_dropdown.entry.focus_set()
    
    def save_inspection_result(self, serial_number, model_verdict, user_verdict=None):
        """Save the inspection result to the database"""
        conn_str = (
            'DRIVER={ODBC Driver 17 for SQL Server};'
            'SERVER=192.168.2.6;'
            'DATABASE=TrackingModule;'
            'UID=sa;'
            'PWD=a2ca2ca2c;'
        )
        
        try:
            conn = pyodbc.connect(conn_str)
            cursor = conn.cursor()
            
            # Determine if the model was correct (only if user provided verdict)
            is_correct = None
            if user_verdict:
                is_correct = 1 if model_verdict == user_verdict else 0
            
            # Get the current timestamp
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            
            # Insert the inspection result
            cursor.execute("""
                INSERT INTO KeyboardInspectionResults (
                    SerialNumber, InspectionDateTime, ModelVerdict, UserVerdict, 
                    IsCorrect, ImageName, Make, Model, Layout, Language
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, 
            serial_number,
            timestamp,  # Current datetime
            model_verdict,
            user_verdict,
            is_correct,
            self.result_image_name,
            self.make.get(),
            self.model.get(),
            self.layout.get(),
            self.language.get())
            
            conn.commit()
            print("Successfully saved inspection result to database")  # Debug print
            
        except pyodbc.Error as e:
            print(f"Error saving to database: {str(e)}")  # More detailed error
            # Try to get more detailed error information
            if 'conn' in locals():
                try:
                    print("SQL Server error:", e.args[1])  # SQL Server specific error message
                except:
                    pass
        except Exception as e:
            print(f"General error saving to database: {str(e)}")
        finally:
            if 'conn' in locals():
                conn.close()

    def show_loading(self, show=True):
        """Show or hide the loading indicator"""
        if show:
            self.loading = True
            self.loading_spinner.pack(side=tk.LEFT, padx=(10, 5))
            self.loading_spinner.start()
            # Disable buttons during processing
            self.pass_btn.config(state=tk.DISABLED)
            self.fail_btn.config(state=tk.DISABLED)
        else:
            self.loading = False
            self.loading_spinner.stop()
            self.loading_spinner.pack_forget()
        
        self.root.update()

    def reset_application(self):
        """Reset all fields for a new keyboard inspection"""
        # Clear all variables
        self.serial_number.set("")
        self.make.set("")
        self.model.set("")
        self.layout.set("")
        self.language.set("")
        self.result_text.set("")
        self.model_verdict.set("Model Detection: Waiting")
        self.final_status.set("Status: Waiting for Inspection")
        self.status_label.config(foreground='black')
        
        # Clear images
        blank_img = Image.new('RGB', (100, 100), (240, 240, 240))
        blank_photo = ImageTk.PhotoImage(blank_img)
        
        self.captured_label.img = blank_photo
        self.captured_label.config(image=blank_photo)
        
        self.comparison_label.img = blank_photo
        self.comparison_label.config(image=blank_photo)
        
        # Disable buttons
        self.pass_btn.config(state=tk.DISABLED)
        self.fail_btn.config(state=tk.DISABLED)
        
        # Set focus back to serial number entry
        self.serial_entry.focus_set()
        # Enable the serial entry
        self.serial_entry.config(state='normal')
        self.is_comparing = False

    def pass_keyboard(self):
        """Handle PASS button click"""
        # Save user verdict to database
        self.save_inspection_result(self.serial_number.get(), 
                                "PASS" if "PASS" in self.model_verdict.get() else "FAIL",
                                "PASS")
        
        messagebox.showinfo("Result", "Keyboard PASSED inspection")
        self.reset_application()

    def fail_keyboard(self):
        """Handle FAIL button click"""
        # Save user verdict to database
        self.save_inspection_result(self.serial_number.get(), 
                                "PASS" if "PASS" in self.model_verdict.get() else "FAIL",
                                "FAIL")
        
        messagebox.showinfo("Result", "Keyboard FAILED inspection")
        self.reset_application()

    def process_serial_number(self):
        if self.is_comparing:  # Don't allow processing while comparison is happening
            return
        
        # Clear existing data before processing new serial number
        self.make.set("")
        self.model.set("")
        self.layout.set("")
        self.language.set("")
        self.result_text.set("")
        self.model_verdict.set("Model Detection: Waiting")
        self.final_status.set("Status: Processing serial number...")
        self.status_label.config(foreground='black')
        
        # Clear images
        blank_img = Image.new('RGB', (100, 100), (240, 240, 240))
        blank_photo = ImageTk.PhotoImage(blank_img)
        
        self.captured_label.img = blank_photo
        self.captured_label.config(image=blank_photo)
        
        self.comparison_label.img = blank_photo
        self.comparison_label.config(image=blank_photo)
        
        # Disable buttons
        self.pass_btn.config(state=tk.DISABLED)
        self.fail_btn.config(state=tk.DISABLED)
        
        serial = self.serial_number.get().strip()
        if not serial:
            messagebox.showwarning("Warning", "Please enter or scan a serial number")
            return
        
        # Disable the button and set flag
        self.serial_entry.config(state='disabled')
        self.is_comparing = True
        
        self.result_text.set(f"Processing serial number: {serial}")
        self.root.update()
        
        try:
            # Fetch keyboard details from the database
            make, model, layout, language = self.get_keyboard_details(serial)
            
            if not all([make, model, layout, language]):
                self.final_status.set("Status: No details found for serial number")
                self.status_label.config(foreground='red')
                self.result_text.set(f"No details found for Serial Number {serial}")
                # Reset the state if details not found
                self.serial_entry.config(state='normal')
                self.is_comparing = False
                return
            
            # Sanitize the values from database
            make = self.sanitize_filename_component(make)
            model = self.sanitize_filename_component(model)
            layout = self.sanitize_filename_component(layout)
            language = self.sanitize_filename_component(language)

            # Update the UI with the sanitized values
            self.make.set(make)
            self.model.set(model)
            self.layout.set(layout)
            self.language.set(language)

            # Construct the reference image path
            self.ref_image_path = self.construct_image_path(make, model, layout, language)
            if not os.path.exists(self.ref_image_path):
                self.final_status.set("Status: Reference image not found")
                self.status_label.config(foreground='red')
                self.result_text.set(f"Reference image not found at path: {self.ref_image_path}")
                # Reset the state if reference image not found
                self.serial_entry.config(state='normal')
                self.is_comparing = False
                return
            
            self.final_status.set("Status: Ready to capture keyboard image")
            self.status_label.config(foreground='black')
            self.result_text.set(f"Ready to capture keyboard image for {make} {model} ({layout} {language})")
            
            # Automatically start camera capture
            self.capture_image_from_camera()
            
        except Exception as e:
            self.final_status.set("Status: Error processing serial number")
            self.status_label.config(foreground='red')
            messagebox.showerror("Error", f"An error occurred: {str(e)}")
            # Reset the state on any error
            self.serial_entry.config(state='normal')
            self.is_comparing = False

    def get_keyboard_details(self, serial_number):
        # Updated database connection settings with SQL Server authentication
        conn_str = (
            'DRIVER={ODBC Driver 17 for SQL Server};'
            'SERVER=192.168.2.6;'
            'DATABASE=TrackingModule;'
            'UID=sa;'
            'PWD=a2ca2ca2c;'
        )

        # Connect to the database
        try:
            conn = pyodbc.connect(conn_str)
            cursor = conn.cursor()
            
            # Updated query to fetch the keyboard details from production database
            cursor.execute("""
                SELECT TOP 1
                    rc.MakeName, 
                    REPLACE(rc.ModelName,'Touch','') AS ModelName, 
                    ISNULL(i.KeyboardLayout, 'Unknown') AS KeyboardLayout, 
                    ISNULL(i.KeyboardLng, 'Unknown') AS KeyboardLng
                FROM ReceiptSerialNo rc 
                LEFT JOIN EDNIFFDatabase.dbo.Units u ON rc.InhouseSerialNo = u.InHouseNumber
                LEFT JOIN EDNIFFDatabase.dbo.SystemInfoes i ON i.UnitId = u.Id 
                WHERE rc.InhouseSerialNo = ?
                ORDER BY i.Id DESC
            """, serial_number)

            row = cursor.fetchone()
            if row:
                make, model, layout, language = row
                
                # Check for missing or unknown values
                missing_fields = []
                if not make or make.strip() == "":
                    missing_fields.append("Make")
                if not model or model.strip() == "":
                    missing_fields.append("Model")
                if not layout or layout.strip() == "" or layout == "Unknown":
                    missing_fields.append("Layout")
                if not language or language.strip() == "" or language == "Unknown":
                    missing_fields.append("Language")
                
                if missing_fields:
                    messagebox.showwarning("Incomplete Data", 
                                        f"The following keyboard details are missing or unknown: {', '.join(missing_fields)}")
                    return None, None, None, None
                
                return make, model, layout, language
            else:
                messagebox.showerror("Error", f"No details found for Serial Number {serial_number}")
                return None, None, None, None
        except pyodbc.Error as e:
            messagebox.showerror("Database Error", f"Database connection error: {e}")
            return None, None, None, None
        finally:
            # Ensure connection is closed
            if 'conn' in locals():
                conn.close()

    def construct_image_path(self, make, model, layout, language):
        base_path = self.dataset_path
        # Sanitize all components
        make = self.sanitize_filename_component(make)
        model = self.sanitize_filename_component(model)
        layout = self.sanitize_filename_component(layout)
        language = self.sanitize_filename_component(language)
        
        # Construct the image name
        image_name = f"{make}{model}{layout}{language}.jpg"
        return os.path.join(base_path, image_name)
    
    def capture_image_from_camera(self):
        self.result_text.set("Preparing Camera")
        self.camera_status.set("Camera: Starting")
        self.root.update()

        # Construct the image name
        serial = self.serial_number.get().strip()
        make = self.make.get().replace(" ", "")
        model = self.model.get().replace(" ", "")
        layout = self.layout.get().replace(" ", "")
        language = self.language.get().replace(" ", "")
        
        image_name = f"{self.sanitize_filename_component(serial)}_" \
                    f"{self.sanitize_filename_component(make)}{self.sanitize_filename_component(model)}_" \
                    f"{self.sanitize_filename_component(layout)}_" \
                    f"{self.sanitize_filename_component(language)}.jpg"
        self.captured_image_path = os.path.join(self.save_path, image_name)
        
        # Camera settings
        opencv_display_format = PixelFormat.Bgr8
        
        class Handler:
            def __init__(self, app):
                self.app = app
                self.display_queue = Queue(10)
            
            def get_image(self):
                return self.display_queue.get(True)
            
            def __call__(self, cam: Camera, stream: Stream, frame: Frame):
                if frame.get_status() == FrameStatus.Complete:
                    if frame.get_pixel_format() == opencv_display_format:
                        display = frame
                    else:
                        display = frame.convert_pixel_format(opencv_display_format)
                    
                    self.display_queue.put(display.as_opencv_image(), True)
                
                cam.queue_frame(frame)
        
        def get_camera(camera_id: Optional[str]) -> Camera:
            with VmbSystem.get_instance() as vmb:
                if camera_id:
                    try:
                        return vmb.get_camera_by_id(camera_id)
                    except VmbCameraError:
                        messagebox.showerror("Camera Error", f"Failed to access Camera '{camera_id}'.")
                        return None
                else:
                    cams = vmb.get_all_cameras()
                    if not cams:
                        messagebox.showerror("Camera Error", "No Cameras accessible.")
                        return None
                    return cams[0]
        
        def setup_camera(cam: Camera):
            with cam:
                try:
                    cam.ExposureAuto.set('Continuous')
                    cam.ExposureTime.set(1000)
                except (AttributeError, VmbFeatureError):
                    pass
                
                try:
                    cam.BalanceWhiteAuto.set('Continuous')
                except (AttributeError, VmbFeatureError):
                    pass
                
                try:
                    stream = cam.get_streams()[0]
                    stream.GVSPAdjustPacketSize.run()
                    while not stream.GVSPAdjustPacketSize.is_done():
                        pass
                except (AttributeError, VmbFeatureError):
                    pass
        
        def setup_pixel_format(cam: Camera):
            cam_formats = cam.get_pixel_formats()
            cam_color_formats = intersect_pixel_formats(cam_formats, COLOR_PIXEL_FORMATS)
            convertible_color_formats = tuple(f for f in cam_color_formats
                                        if opencv_display_format in f.get_convertible_formats())
            cam_mono_formats = intersect_pixel_formats(cam_formats, MONO_PIXEL_FORMATS)
            convertible_mono_formats = tuple(f for f in cam_mono_formats
                                        if opencv_display_format in f.get_convertible_formats())
            
            if opencv_display_format in cam_formats:
                cam.set_pixel_format(opencv_display_format)
            elif convertible_color_formats:
                cam.set_pixel_format(convertible_color_formats[0])
            elif convertible_mono_formats:
                cam.set_pixel_format(convertible_mono_formats[0])
            else:
                messagebox.showerror("Camera Error", "Camera does not support an OpenCV compatible format.")
                return False
            return True
        
        # Create camera preview window with same layout as webcam version
        self.camera_window = tk.Toplevel(self.root)
        self.camera_window.title("Camera Preview")
        self.camera_window.protocol("WM_DELETE_WINDOW", self.close_camera_preview)

        
        # Set same fixed window size as webcam version
        window_width = 640
        window_height = 520  # Same as webcam version
        
        # Center the window
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        
        self.camera_window.geometry(f"{window_width}x{window_height}+{x}+{y}")
        self.camera_window.resizable(False, False)
        
        # Main container - same as webcam version
        container = ttk.Frame(self.camera_window)
        container.pack(fill=tk.BOTH, expand=True)
        
        # Camera frame - same as webcam frame
        camera_frame = ttk.Frame(container)
        camera_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 5))
        
        # Camera label - same as webcam label
        self.camera_label = ttk.Label(camera_frame)
        self.camera_label.pack(fill=tk.BOTH, expand=True)
        
        # Button frame - same as webcam version
        button_frame = ttk.Frame(container, height=40)
        button_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=(0, 5))
        button_frame.pack_propagate(False)
        
        # Capture button - same as webcam version
        self.camera_capture = tk.BooleanVar(value=False)
        capture_btn = ttk.Button(
            button_frame, 
            text="Capture Image", 
            command=lambda: self.camera_capture.set(True)
        )
        capture_btn.pack(pady=0)
        
        # Start camera with same layout
        self.root.after(100, lambda: self.run_camera_capture(Handler(self), get_camera, setup_camera, setup_pixel_format))

    def close_camera_preview(self):
        self.camera_running = False  # Signal the loop to exit

        if hasattr(self, 'camera'):
            try:
                self.camera.stop_streaming()
            except:
                pass
            try:
                self.camera.close()
            except:
                pass

        if hasattr(self, 'vmb_system'):
            try:
                self.vmb_system.shutdown()
            except:
                pass

        self.camera_status.set("Camera: Off")
        if hasattr(self, 'camera_window') and self.camera_window.winfo_exists():
            self.camera_window.destroy()
        
        # Always re-enable the entry and reset comparison flag
        self.serial_entry.config(state='normal')
        self.is_comparing = False

   
    def run_camera_capture(self, handler, get_camera_func, setup_camera_func, setup_pixel_format_func):
        try:
            # Start VMB system context
            vmb = VmbSystem.get_instance()
            vmb.__enter__()
            
            # Get camera
            cam = get_camera_func(None)
            if cam is None:
                self.camera_window.destroy()
                vmb.__exit__(None, None, None)
                # Re-enable the entry and reset comparison flag
                self.serial_entry.config(state='normal')
                self.is_comparing = False
                return
                
            # Start camera context
            cam.__enter__()
            self.camera_status.set("Camera: On")
            self.root.update()
        
            try:
                setup_camera_func(cam)
                if not setup_pixel_format_func(cam):
                    self.camera_window.destroy()
                    cam.__exit__(None, None, None)
                    vmb.__exit__(None, None, None)
                    # Re-enable the entry and reset comparison flag
                    self.serial_entry.config(state='normal')
                    self.is_comparing = False
                    return
                
                # Start streaming
                cam.start_streaming(handler=handler, buffer_count=10)
                
                # Store references
                self.camera = cam
                self.vmb_system = vmb
                
                # Update preview with same sizing logic as webcam
                self.camera_running = True
                self.update_camera_preview(handler, cam)
                
            except Exception as e:
                messagebox.showerror("Camera Error", f"Camera operation failed: {str(e)}")
                cam.__exit__(None, None, None)
                vmb.__exit__(None, None, None)
                self.camera_window.destroy()
                self.camera_status.set("Camera: Off")
                # Re-enable the entry and reset comparison flag
                self.serial_entry.config(state='normal')
                self.is_comparing = False
            
        except Exception as e:
            messagebox.showerror("Camera Error", f"Failed to initialize camera: {str(e)}")
            self.camera_window.destroy()
            self.camera_status.set("Camera: Off")
            # Re-enable the entry and reset comparison flag
            self.serial_entry.config(state='normal')
            self.is_comparing = False
    
    def update_camera_preview(self, handler, cam):
        if not self.camera_running:
            return  # Exit loop if camera is no longer running

        if self.camera_capture.get():
            try:
                captured_image = handler.get_image()
                self.captured_image_path = os.path.join(self.save_path, "detected_keyboard.jpg")
                cv2.imwrite(self.captured_image_path, captured_image)

                # Extract keyboard from captured image
                keyboard_img, cropped_path = self.extract_keyboard(self.captured_image_path)
                self.captured_image_path = cropped_path

                cam.stop_streaming()
                cam.__exit__(None, None, None)
                self.vmb_system.__exit__(None, None, None)
                self.camera_status.set("Camera: Off")
                self.camera_running = False

                self.camera_window.destroy()
                self.result_text.set(f"Captured image saved at {self.captured_image_path}")
                self.display_captured_image(self.captured_image_path)
                self.compare_with_reference()
                return
            except Exception as e:
                messagebox.showerror("Capture Error", f"Failed to capture image: {str(e)}")
                self.camera_status.set("Camera: Off")
                self.camera_running = False
                self.camera_window.destroy()
                return

        try:
            display = handler.get_image()
            if display is not None:
                display = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                label_width = self.camera_label.winfo_width()
                label_height = self.camera_label.winfo_height()

                if label_width > 0 and label_height > 0:
                    h, w = display.shape[:2]
                    aspect = w / h
                    if label_width / aspect <= label_height:
                        new_w = label_width
                        new_h = int(label_width / aspect)
                    else:
                        new_h = label_height
                        new_w = int(label_height * aspect)

                    frame_resized = cv2.resize(display, (new_w, new_h))
                    img = Image.fromarray(frame_resized)
                    img_tk = ImageTk.PhotoImage(image=img)

                    self.camera_label.img = img_tk
                    self.camera_label.config(image=img_tk)

            if self.camera_running:
                self.root.after(10, lambda: self.update_camera_preview(handler, cam))

        except Exception:
            # Safe fallback: stop camera if any issue
            self.close_camera_preview()

    def open_image_viewer(self, image_path):
        """Open an image in a separate viewer window with proper scaling and fixed zoom"""
        if not os.path.exists(image_path):
            messagebox.showerror("Error", f"Image not found at: {image_path}")
            return
        
        try:
            # Create a new top-level window
            viewer = tk.Toplevel(self.root)
            viewer.title("Image Viewer")
            
            # Load the image
            self.viewer_img = Image.open(image_path)
            original_width, original_height = self.viewer_img.size
            
            # Get screen dimensions (with some padding)
            screen_width = viewer.winfo_screenwidth() - 100
            screen_height = viewer.winfo_screenheight() - 100
            
            # Calculate ratio to fit screen
            width_ratio = screen_width / original_width
            height_ratio = screen_height / original_height
            scale_factor = min(width_ratio, height_ratio)
            
            # Calculate new dimensions
            new_width = int(original_width * scale_factor)
            new_height = int(original_height * scale_factor)
            
            # Resize the image to fit screen
            self.viewer_img_resized = self.viewer_img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            self.viewer_img_tk = ImageTk.PhotoImage(self.viewer_img_resized)
            
            # Create a canvas with scrollbars
            canvas = tk.Canvas(viewer, width=new_width, height=new_height, 
                            scrollregion=(0, 0, new_width, new_height))
            
            # Only add scrollbars if image is larger than display area
            if new_width > screen_width or new_height > screen_height:
                vsb = ttk.Scrollbar(viewer, orient="vertical", command=canvas.yview)
                hsb = ttk.Scrollbar(viewer, orient="horizontal", command=canvas.xview)
                canvas.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
                vsb.pack(side="right", fill="y")
                hsb.pack(side="bottom", fill="x")
                canvas.pack(side="left", fill="both", expand=True)
            else:
                canvas.pack()
            
            # Add the image to the canvas
            canvas.create_image(0, 0, anchor="nw", image=self.viewer_img_tk)
            
            # Keep a reference to the image
            canvas.image = self.viewer_img_tk
            
            # Set window size (slightly larger than image to account for window borders)
            window_width = min(new_width + 20, screen_width)
            window_height = min(new_height + 40, screen_height)  # Extra space for title bar
            
            viewer.geometry(f"{window_width}x{window_height}")
            
            # Center the window on screen
            x_pos = (screen_width - window_width) // 2
            y_pos = (screen_height - window_height) // 2
            viewer.geometry(f"+{x_pos}+{y_pos}")
            
            # Mouse wheel zoom functionality - fixed version
            def zoom(event):
                try:
                    scale = 1.0
                    if event.delta > 0:
                        scale *= 1.1
                    elif event.delta < 0:
                        scale /= 1.1
                    
                    # Get current scroll positions
                    x = canvas.canvasx(0)
                    y = canvas.canvasy(0)
                    
                    # Resize the image
                    width = int(self.viewer_img_resized.width * scale)
                    height = int(self.viewer_img_resized.height * scale)
                    img_resized = self.viewer_img.resize((width, height), Image.Resampling.LANCZOS)
                    img_tk = ImageTk.PhotoImage(img_resized)
                    
                    # Update the image on canvas
                    canvas.delete("all")
                    canvas.create_image(0, 0, anchor="nw", image=img_tk)
                    canvas.config(scrollregion=(0, 0, width, height))
                    
                    # Update references
                    canvas.image = img_tk
                    self.viewer_img_resized = img_resized
                    
                    # Scroll to the previous position
                    canvas.xview_moveto(x/width)
                    canvas.yview_moveto(y/height)
                except Exception as e:
                    print(f"Error in zoom: {str(e)}")
            
            # Bind mouse wheel for zooming
            canvas.bind("<MouseWheel>", zoom)
            
            # Double click to reset zoom
            def reset_zoom(event):
                try:
                    # Reset to original scale
                    width = new_width
                    height = new_height
                    img_resized = self.viewer_img.resize((width, height), Image.Resampling.LANCZOS)
                    img_tk = ImageTk.PhotoImage(img_resized)
                    
                    # Update the image on canvas
                    canvas.delete("all")
                    canvas.create_image(0, 0, anchor="nw", image=img_tk)
                    canvas.config(scrollregion=(0, 0, width, height))
                    
                    # Update references
                    canvas.image = img_tk
                    self.viewer_img_resized = img_resized
                except Exception as e:
                    print(f"Error in reset_zoom: {str(e)}")
            
            canvas.bind("<Double-Button-1>", reset_zoom)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open image: {str(e)}")

    def _bind_image_click_events(self):
        """Bind click events to the image labels"""
        def make_click_handler(image_path):
            return lambda event: self.open_image_viewer(image_path)
        
        # Bind click event to captured image
        if hasattr(self, 'captured_image_path'):
            self.captured_label.bind("<Button-1>", 
                                make_click_handler(self.captured_image_path))
        
        # Bind click event to comparison image
        if hasattr(self, 'result_image_name'):
            result_image_path = os.path.join(self.result_save_path, self.result_image_name)
            self.comparison_label.bind("<Button-1>", 
                                    make_click_handler(result_image_path))

    def resize_image_to_fit(self, image, max_width, max_height):
        """Resize an image to fit within given dimensions while maintaining aspect ratio"""
        original_width, original_height = image.size
        ratio = min(max_width/original_width, max_height/original_height)
        new_width = int(original_width * ratio)
        new_height = int(original_height * ratio)
        return image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    

    def display_captured_image(self, image_path):
        try:
            # Open the image
            img = Image.open(image_path)
            
            # Get the size of the canvas (available space)
            canvas_width = self.captured_canvas.winfo_width()
            canvas_height = self.captured_canvas.winfo_height()
            
            # If the canvas hasn't been rendered yet, use default size
            if canvas_width < 1 or canvas_height < 1:
                canvas_width = 400
                canvas_height = 300
                
            # Resize the image to fit the canvas while maintaining aspect ratio
            img.thumbnail((canvas_width, canvas_height), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(img)
            
            # Update the label
            self.captured_label.img = img_tk  # Keep a reference
            self.captured_label.config(image=img_tk)
            
            # Resize the inner frame to match the image size
            self.captured_inner_frame.config(width=img.width, height=img.height)
            
            # Update the canvas scroll region
            self.captured_canvas.configure(scrollregion=self.captured_canvas.bbox("all"))
            
            # Bind click event to open in viewer
            self._bind_image_click_events()
            
        except Exception as e:
            messagebox.showerror("Image Error", f"Failed to display captured image: {str(e)}")

    def display_comparison_image(self, image_path):
        try:
            # Open the image
            img = Image.open(image_path)
            
            # Get the size of the canvas (available space)
            canvas_width = self.comparison_canvas.winfo_width()
            canvas_height = self.comparison_canvas.winfo_height()
            
            # If the canvas hasn't been rendered yet, use default size
            if canvas_width < 1 or canvas_height < 1:
                canvas_width = 400
                canvas_height = 300
                
            # Resize the image to fit the canvas while maintaining aspect ratio
            img.thumbnail((canvas_width, canvas_height), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(img)
            
            # Update the label
            self.comparison_label.img = img_tk  # Keep a reference
            self.comparison_label.config(image=img_tk)
            
            # Resize the inner frame to match the image size
            self.comparison_inner_frame.config(width=img.width, height=img.height)
            
            # Update the canvas scroll region
            self.comparison_canvas.configure(scrollregion=self.comparison_canvas.bbox("all"))
            
            # Bind click event to open in viewer
            self._bind_image_click_events()
            
        except Exception as e:
            messagebox.showerror("Image Error", f"Failed to display comparison image: {str(e)}")  
    
    def compare_with_reference(self):
        if not hasattr(self, 'captured_image_path') or not os.path.exists(self.captured_image_path):
            messagebox.showerror("Error", "No captured image found. Please capture an image first.")
            return
        
        if not hasattr(self, 'ref_image_path') or not os.path.exists(self.ref_image_path):
            messagebox.showerror("Error", "Reference image not found.")
            return
        
        # Show loading indicator and disable buttons
        self.show_loading(True)
        self.result_text.set("Comparing Images")
        self.model_verdict.set("Model Detection: Processing")
        self.root.update()
        
        # Run comparison in a separate thread
        threading.Thread(target=self._perform_comparison_thread, daemon=True).start()

    def _perform_comparison_thread(self):
        """Thread target for performing the comparison"""
        try:
            # Perform the comparison (this runs in the background thread)
            result = self._perform_comparison()
            
            # Schedule UI updates to run in the main thread
            self.root.after(0, self._handle_comparison_result, result)
        except Exception as e:
            self.root.after(0, messagebox.showerror, "Error", f"Error during comparison: {str(e)}")
            self.root.after(0, self.show_loading, False)

    def _handle_comparison_result(self, result):
        """Handle the comparison result in the main thread"""
        try:
            faulty_regions, faulty_regions_path = result
            
            if len(faulty_regions) > 0:
                self.model_verdict.set("Model Detection: FAIL (Defects Found)")
                self.final_status.set("FAILED - Defects Found")
                self.status_label.config(foreground='red')
                verdict = "FAIL"
            else:
                self.model_verdict.set("Model Detection: PASS (No Defects)")
                self.final_status.set("PASSED - No Defects Found")
                self.status_label.config(foreground='green')
                verdict = "PASS"

            # Save the model verdict to database
            self.save_inspection_result(self.serial_number.get(), verdict)
            
            self.result_text.set(f"Comparison complete. Faulty regions image saved at {faulty_regions_path}")

            # Display both images side by side
            self.display_captured_image(self.captured_image_path)
            self.display_comparison_image(faulty_regions_path)
            
            # Bind click events to open images in viewer
            self._bind_image_click_events()
            
        except Exception as e:
            messagebox.showerror("Error", f"Error handling comparison: {str(e)}")
            self.final_status.set("Error during inspection")
            self.status_label.config(foreground='black')
        finally:
            # Always reset these states, even if an error occurs
            self.show_loading(False)
            self.serial_entry.config(state='normal')
            self.is_comparing = False
            self.pass_btn.config(state=tk.NORMAL)
            self.fail_btn.config(state=tk.NORMAL)

    def _perform_comparison(self):
        try:
            # Extract keyboard from reference image
            ref_img, ref_cropped_path = self.extract_keyboard(self.ref_image_path)
            
            # Extract keyboard from test image
            test_img, test_cropped_path = self.extract_keyboard(self.captured_image_path)
            
            # Update paths to use cropped images
            self.ref_image_path = ref_cropped_path
            self.captured_image_path = test_cropped_path
            
            # Convert images to grayscale
            gray_ref = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
            gray_test = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
            
            # Detect features and keypoints using ORB
            orb = cv2.ORB_create()
            keypoints_ref, descriptors_ref = orb.detectAndCompute(gray_ref, None)
            keypoints_test, descriptors_test = orb.detectAndCompute(gray_test, None)
            
            # Match features using BFMatcher
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(descriptors_ref, descriptors_test)
            matches = sorted(matches, key=lambda x: x.distance)
            
            # Draw the matches (for visualization)
            matched_img = cv2.drawMatches(ref_img, keypoints_ref, test_img, keypoints_test, matches, None)
            
            # Save the matched image
            matched_img_path = os.path.join(self.save_path, "matched_image.jpg")
            cv2.imwrite(matched_img_path, matched_img)
            
            # Extract points for homography
            src_pts = np.float32([keypoints_ref[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([keypoints_test[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            
            # Calculate homography
            M, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
            
            # Warp the test image to align with the reference image
            aligned_test = cv2.warpPerspective(test_img, M, (gray_ref.shape[1], gray_ref.shape[0]))
            
            # Save the aligned test image
            aligned_test_path = os.path.join(self.save_path, "aligned_test_image.jpg")
            cv2.imwrite(aligned_test_path, aligned_test)
            
            # Convert the aligned test image to grayscale
            aligned_test_gray = cv2.cvtColor(aligned_test, cv2.COLOR_BGR2GRAY)
            
            # Calculate absolute difference between the aligned test image and the reference
            diff = cv2.absdiff(gray_ref, aligned_test_gray)
            
            # Threshold the difference to highlight regions with significant changes
            _, diff_thresholded = cv2.threshold(diff, 50, 255, cv2.THRESH_BINARY)
            
            # Find contours of the differences
            contours, _ = cv2.findContours(diff_thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Filter faulty regions based on SSIM
            faulty_regions = self.filter_faulty_regions(diff, gray_ref, aligned_test_gray, contours)

            # Determine if keyboard passed or failed based on faulty regions
            if len(faulty_regions) > 0:
                self.model_verdict.set("Model Detection: FAIL (Defects Found)")
                verdict = "FAIL"
            else:
                self.model_verdict.set("Model Detection: PASS (No Defects)")
                verdict = "PASS"

            # Draw the faulty regions on the image (in red)
            # Create result image
            result_img = aligned_test.copy()
            
            # For each faulty region, draw what should be there (from reference image)
            for contour in faulty_regions:
                # Get the bounding rectangle of the difference area
                x, y, w, h = cv2.boundingRect(contour)
                
                # Extract the reference key from the correct position
                ref_key_region = ref_img[y:y+h, x:x+w]
                
                # Create a mask for the key shape (assuming keys are lighter than background)
                gray_ref_region = cv2.cvtColor(ref_key_region, cv2.COLOR_BGR2GRAY)
                _, key_mask = cv2.threshold(gray_ref_region, 200, 255, cv2.THRESH_BINARY)
                
                # Draw only the key shape (what should be there) in red
                result_img[y:y+h, x:x+w][key_mask > 0] = (0, 0, 255)  # Set key pixels to red

            # Add verdict text to the image
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(result_img, f"Model Prediction: {verdict}", 
                    (20, 40), font, 2.0, 
                    (0, 255, 0) if verdict == "PASS" else (0, 0, 255), 
                    2, cv2.LINE_AA)
            
            # Generate filename with serial number and current timestamp
            serial = self.serial_number.get().strip()
            timestamp = time.strftime("%Y%m%d_%H%M%S")  # saving the image
            self.result_image_name = f"{self.sanitize_filename_component(serial)}_{timestamp}.jpg"

            # Save the image with the drawn faulty regions and verdict
            faulty_regions_path = os.path.join(self.result_save_path, self.result_image_name)
            cv2.imwrite(faulty_regions_path, result_img)
            self.result_text.set(f"Comparison complete. Faulty regions image saved at {faulty_regions_path}")

            # Display both images side by side
            self.display_captured_image(self.captured_image_path)
            self.display_comparison_image(faulty_regions_path)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error during comparison: {str(e)}")
        finally:
            # Hide loading indicator and enable buttons
            self.show_loading(False)
            self.pass_btn.config(state=tk.NORMAL)
            self.fail_btn.config(state=tk.NORMAL)
        return faulty_regions, faulty_regions_path

    
    def filter_faulty_regions(self, diff_img, gray_ref, aligned_test_gray, contours, threshold=0.6):
        faulty_contours = []
        for contour in contours:
            if cv2.contourArea(contour) > 600:  # Ignore small differences   
                x, y, w, h = cv2.boundingRect(contour)
                region_ref = gray_ref[y:y + h, x:x + w]
                region_test = aligned_test_gray[y:y + h, x:x + w]

                # Compute SSIM for the region
                similarity = self.compute_ssim(region_ref, region_test)

                # If similarity is below the threshold, mark it as faulty
                if similarity < threshold:
                    faulty_contours.append(contour)

        return faulty_contours
    
    def compute_ssim(self, region_ref, region_test, win_size=3):
        # Ensure regions are the same size
        if region_ref.shape != region_test.shape:
            return 0  # Return 0 if regions don't match in size

        # Check if the region is too small for the default window size
        min_side = min(region_ref.shape)
        if min_side < win_size:
            win_size = min_side  # Adjust win_size to be the smallest dimension of the region

        # Ensure the window size is odd
        if win_size % 2 == 0:
            win_size += 1  # Make the window size odd

        return ssim(region_ref, region_test, win_size=win_size)

    def create_widgets(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Create tabs
        self.inspection_tab = ttk.Frame(self.notebook)
        self.dataset_tab = ttk.Frame(self.notebook)
        
        self.notebook.add(self.inspection_tab, text="Keyboard Inspection")
        self.notebook.add(self.dataset_tab, text="Keyboard Dataset")
        
        # Build the inspection tab
        self.build_inspection_tab()
        
        # Build the dataset tab
        self.build_dataset_tab()
    
    def build_inspection_tab(self):
        # Create a main container frame
        main_frame = ttk.Frame(self.inspection_tab)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create a canvas with scrollbar
        canvas = tk.Canvas(main_frame, borderwidth=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        
        # Pack the scrollbar first (so it doesn't resize the canvas)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Configure the canvas
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Create a frame inside the canvas to hold all widgets
        content_frame = ttk.Frame(canvas)
        # canvas.create_window((0, 0), window=content_frame, anchor="nw")
        def resize_content_frame(event):
            canvas.itemconfig(canvas_window, width=event.width)

        canvas_window = canvas.create_window((0, 0), window=content_frame, anchor="nw")
        canvas.bind("<Configure>", resize_content_frame)
            
        # Function to update the scroll region
        def update_scroll_region(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
        
        content_frame.bind("<Configure>", update_scroll_region)
        
        # Bind mousewheel to scroll
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        # Status bar at top
        status_frame = ttk.Frame(content_frame)
        status_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(status_frame, textvariable=self.camera_status, font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        ttk.Label(status_frame, textvariable=self.model_verdict, font=('Arial', 10)).pack(side=tk.LEFT, padx=20)

        # Loading spinner
        self.loading_spinner = CircularSpinner(status_frame, radius=12, width=3, color='#899fad')
        self.loading_spinner.pack(side=tk.LEFT, padx=(10, 5))
        self.loading_spinner.pack_forget()
        
        # Serial number section
        serial_frame = ttk.LabelFrame(content_frame, text="Serial Number", padding="10")
        serial_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(serial_frame, text="Enter/Scan Serial Number:").pack(side=tk.LEFT, padx=5)
        self.serial_entry = ttk.Entry(serial_frame, textvariable=self.serial_number, width=30)
        self.serial_entry.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        scan_btn = ttk.Button(serial_frame, text="Process", command=self.process_serial_number)
        scan_btn.pack(side=tk.LEFT, padx=5)
        
        # Keyboard details section - Modified to be side by side with Final Status
        details_container = ttk.Frame(content_frame)
        details_container.pack(fill=tk.X, pady=5)

        # Keyboard details frame (left side)
        details_frame = ttk.LabelFrame(details_container, text="Keyboard Details", padding="10")
        details_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        ttk.Label(details_frame, text="Make:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Label(details_frame, textvariable=self.make).grid(row=0, column=1, sticky=tk.W, padx=5, pady=2)
        
        ttk.Label(details_frame, text="Model:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Label(details_frame, textvariable=self.model).grid(row=1, column=1, sticky=tk.W, padx=5, pady=2)
        
        ttk.Label(details_frame, text="Layout:").grid(row=2, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Label(details_frame, textvariable=self.layout).grid(row=2, column=1, sticky=tk.W, padx=5, pady=2)
        
        ttk.Label(details_frame, text="Language:").grid(row=3, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Label(details_frame, textvariable=self.language).grid(row=3, column=1, sticky=tk.W, padx=5, pady=2)

        # Final Status section (right side)
        status_frame = ttk.LabelFrame(details_container, text="Final Status", padding="10")
        status_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 0))

        self.final_status = tk.StringVar(value="Waiting for Inspection")
        self.status_label = ttk.Label(
            status_frame, 
            textvariable=self.final_status, 
            font=('Arial', 12, 'bold'),
            anchor=tk.CENTER,
            wraplength=300  # Allow text to wrap if needed
        )
        self.status_label.pack(fill=tk.BOTH, expand=True, pady=20)
        
        # Pass/Fail buttons
        button_frame = ttk.Frame(content_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        btn_container = ttk.Frame(button_frame)
        btn_container.pack()
        
        self.pass_btn = ttk.Button(btn_container, text="PASS", style="Green.TButton", state=tk.DISABLED, command=self.pass_keyboard)
        self.pass_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.fail_btn = ttk.Button(btn_container, text="FAIL", style="Red.TButton", state=tk.DISABLED, command=self.fail_keyboard)
        self.fail_btn.pack(side=tk.LEFT, padx=(5, 0))
        
        # Configure button styles
        self.root.style = ttk.Style()
        self.root.style.configure("Green.TButton", foreground="black", background="green")
        self.root.style.configure("Red.TButton", foreground="black", background="red")

        # Result display
        result_frame = ttk.LabelFrame(content_frame, text="Results", padding="10")
        result_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.result_label = ttk.Label(result_frame, textvariable=self.result_text, wraplength=800)
        self.result_label.pack(fill=tk.X, pady=5)
        
        # Image display area
        self.image_frame = ttk.Frame(result_frame)
        self.image_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left frame for captured image with scrollbars
        self.captured_frame = ttk.LabelFrame(self.image_frame, text="Captured Image", padding="5")
        self.captured_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        # Create canvas and scrollbars for captured image
        self.captured_canvas = tk.Canvas(self.captured_frame)
        self.captured_scroll_y = ttk.Scrollbar(self.captured_frame, orient="vertical", command=self.captured_canvas.yview)
        self.captured_scroll_x = ttk.Scrollbar(self.captured_frame, orient="horizontal", command=self.captured_canvas.xview)
        self.captured_canvas.configure(yscrollcommand=self.captured_scroll_y.set, xscrollcommand=self.captured_scroll_x.set)
        
        # Pack scrollbars and canvas
        self.captured_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.captured_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        self.captured_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Create frame inside canvas for the image
        self.captured_inner_frame = ttk.Frame(self.captured_canvas)
        self.captured_canvas.create_window((0, 0), window=self.captured_inner_frame, anchor="nw")
        
        # Bind canvas configure event to update scroll region
        self.captured_inner_frame.bind("<Configure>", lambda e: self.captured_canvas.configure(scrollregion=self.captured_canvas.bbox("all")))
        
        # Add the label for the image inside the inner frame
        self.captured_label = ttk.Label(self.captured_inner_frame)
        self.captured_label.pack()
        
        # Right frame for comparison image with scrollbars
        self.comparison_frame = ttk.LabelFrame(self.image_frame, text="Comparison Result", padding="5")
        self.comparison_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        # Create canvas and scrollbars for comparison image
        self.comparison_canvas = tk.Canvas(self.comparison_frame)
        self.comparison_scroll_y = ttk.Scrollbar(self.comparison_frame, orient="vertical", command=self.comparison_canvas.yview)
        self.comparison_scroll_x = ttk.Scrollbar(self.comparison_frame, orient="horizontal", command=self.comparison_canvas.xview)
        self.comparison_canvas.configure(yscrollcommand=self.comparison_scroll_y.set, xscrollcommand=self.comparison_scroll_x.set)
        
        # Pack scrollbars and canvas
        self.comparison_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.comparison_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        self.comparison_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Create frame inside canvas for the image
        self.comparison_inner_frame = ttk.Frame(self.comparison_canvas)
        self.comparison_canvas.create_window((0, 0), window=self.comparison_inner_frame, anchor="nw")
        
        # Bind canvas configure event to update scroll region
        self.comparison_inner_frame.bind("<Configure>", lambda e: self.comparison_canvas.configure(scrollregion=self.comparison_canvas.bbox("all")))
        
        # Add the label for the image inside the inner frame
        self.comparison_label = ttk.Label(self.comparison_inner_frame)
        self.comparison_label.pack()

    # OUTER MOST SCROLLBAR IN THE DATASET TAB
    # def build_dataset_tab(self):
    #     # Create a main container frame
    #     main_frame = ttk.Frame(self.dataset_tab)
    #     main_frame.pack(fill=tk.BOTH, expand=True)
        
    #     # Create a canvas with scrollbar
    #     canvas = tk.Canvas(main_frame, borderwidth=0, highlightthickness=0)
    #     scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        
    #     # Pack the scrollbar first (so it doesn't resize the canvas)
    #     scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    #     canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
    #     # Configure the canvas
    #     canvas.configure(yscrollcommand=scrollbar.set)
        
    #     # Create a frame inside the canvas to hold all widgets
    #     content_frame = ttk.Frame(canvas)
        
    #     def resize_content_frame(event):
    #         canvas.itemconfig(canvas_window, width=event.width)

    #     canvas_window = canvas.create_window((0, 0), window=content_frame, anchor="nw")
    #     canvas.bind("<Configure>", resize_content_frame)
            
    #     # Function to update the scroll region
    #     def update_scroll_region(event):
    #         canvas.configure(scrollregion=canvas.bbox("all"))
        
    #     content_frame.bind("<Configure>", update_scroll_region)
        
    #     # Bind mousewheel to scroll
    #     def _on_mousewheel(event):
    #         canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
    #     canvas.bind_all("<MouseWheel>", _on_mousewheel)

    #     # Keyboard details section
    #     details_frame = ttk.LabelFrame(content_frame, text="Keyboard Details", padding="10")
    #     details_frame.pack(fill=tk.X, pady=5)
        
    #     # Make dropdown
    #     ttk.Label(details_frame, text="Make:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
    #     self.make_dropdown = SearchableDropdown(details_frame, self.all_makes)
    #     self.make_dropdown.grid(row=0, column=1, sticky=tk.EW, padx=5, pady=5)
    #     self.make_dropdown.entry_var = self.dataset_make
        
    #     # Model dropdown
    #     ttk.Label(details_frame, text="Model:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
    #     self.model_dropdown = SearchableDropdown(details_frame, [], label_text=None, width=25, height=5)
    #     self.model_dropdown.grid(row=1, column=1, sticky=tk.EW, padx=5, pady=5)
    #     self.model_dropdown.entry.config(state="disabled")
    #     self.model_dropdown.entry_var = self.dataset_model
        
    #     # Layout dropdown
    #     ttk.Label(details_frame, text="Layout:").grid(row=2, column=0, sticky=tk.W, padx=5, pady=5)
    #     self.layout_dropdown = SearchableDropdown(details_frame, self.all_layouts)
    #     self.layout_dropdown.grid(row=2, column=1, sticky=tk.EW, padx=5, pady=5)
    #     self.layout_dropdown.entry_var = self.dataset_layout
        
    #     # Language dropdown
    #     ttk.Label(details_frame, text="Language:").grid(row=3, column=0, sticky=tk.W, padx=5, pady=5)
    #     self.language_dropdown = SearchableDropdown(details_frame, self.all_languages)
    #     self.language_dropdown.grid(row=3, column=1, sticky=tk.EW, padx=5, pady=5)
    #     self.language_dropdown.entry_var = self.dataset_language
        
    #     # Configure grid weights
    #     details_frame.columnconfigure(1, weight=1)
        
    #     # Button frame
    #     button_frame = ttk.Frame(content_frame)
    #     button_frame.pack(fill=tk.X, pady=10)
        
    #     # Create a container frame for the buttons to keep them together
    #     btn_container = ttk.Frame(button_frame)
    #     btn_container.pack()
        
    #     # Capture button
    #     self.capture_btn = ttk.Button(btn_container, text="Capture Keyboard", 
    #                                 command=self.capture_for_dataset)
    #     self.capture_btn.pack(side=tk.LEFT, padx=(0, 5))
        
    #     # Add Clear button
    #     clear_btn = ttk.Button(btn_container, text="Clear Form", 
    #                         command=self.reset_dataset_form)
    #     clear_btn.pack(side=tk.LEFT, padx=(5, 0))
        
    #     # Status label
    #     self.dataset_status_label = ttk.Label(content_frame, textvariable=self.dataset_status, font=('Arial', 10))
    #     self.dataset_status_label.pack(fill=tk.X, pady=5)
        
    #     # Image preview frame
    #     self.preview_frame = ttk.LabelFrame(content_frame, text="Preview", padding="5")
    #     self.preview_frame.pack(fill=tk.BOTH, expand=True)
        
    #     # Create canvas and scrollbars for preview image
    #     self.preview_canvas = tk.Canvas(self.preview_frame)
    #     self.preview_scroll_y = ttk.Scrollbar(self.preview_frame, orient="vertical", command=self.preview_canvas.yview)
    #     self.preview_scroll_x = ttk.Scrollbar(self.preview_frame, orient="horizontal", command=self.preview_canvas.xview)
    #     self.preview_canvas.configure(yscrollcommand=self.preview_scroll_y.set, xscrollcommand=self.preview_scroll_x.set)
        
    #     # Pack scrollbars and canvas
    #     self.preview_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
    #     self.preview_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
    #     self.preview_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
    #     # Create frame inside canvas for the image
    #     self.preview_inner_frame = ttk.Frame(self.preview_canvas)
    #     self.preview_canvas.create_window((0, 0), window=self.preview_inner_frame, anchor="nw")
        
    #     # Bind canvas configure event to update scroll region
    #     self.preview_inner_frame.bind("<Configure>", lambda e: self.preview_canvas.configure(scrollregion=self.preview_canvas.bbox("all")))
        
    #     # Add the label for the image inside the inner frame
    #     self.preview_label = ttk.Label(self.preview_inner_frame)
    #     self.preview_label.pack()

    #     # Set initial blank image
    #     blank_img = Image.new('RGB', (100, 100), (240, 240, 240))
    #     blank_photo = ImageTk.PhotoImage(blank_img)
    #     self.preview_label.img = blank_photo
    #     self.preview_label.config(image=blank_photo)

    #     self.make_dropdown.entry.bind("<<ComboboxSelected>>", self.on_make_selected)

    #     # Load initial data for dropdowns
    #     self.load_dropdown_data()

    
    def build_dataset_tab(self):
        # Create a main container frame
        main_frame = ttk.Frame(self.dataset_tab)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create a frame to hold all widgets (removed canvas and scrollbar)
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)  # Added some padding

        # Keyboard details section
        details_frame = ttk.LabelFrame(content_frame, text="Keyboard Details", padding="10")
        details_frame.pack(fill=tk.X, pady=5)
        
        # Make dropdown
        ttk.Label(details_frame, text="Make:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        self.make_dropdown = SearchableDropdown(details_frame, self.all_makes)
        self.make_dropdown.grid(row=0, column=1, sticky=tk.EW, padx=5, pady=5)
        self.make_dropdown.entry_var = self.dataset_make
        
        # Model dropdown
        ttk.Label(details_frame, text="Model:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        self.model_dropdown = SearchableDropdown(details_frame, [], label_text=None, width=25, height=5)
        self.model_dropdown.grid(row=1, column=1, sticky=tk.EW, padx=5, pady=5)
        self.model_dropdown.entry.config(state="disabled")
        self.model_dropdown.entry_var = self.dataset_model
        
        # Layout dropdown
        ttk.Label(details_frame, text="Layout:").grid(row=2, column=0, sticky=tk.W, padx=5, pady=5)
        self.layout_dropdown = SearchableDropdown(details_frame, self.all_layouts)
        self.layout_dropdown.grid(row=2, column=1, sticky=tk.EW, padx=5, pady=5)
        self.layout_dropdown.entry_var = self.dataset_layout
        
        # Language dropdown
        ttk.Label(details_frame, text="Language:").grid(row=3, column=0, sticky=tk.W, padx=5, pady=5)
        self.language_dropdown = SearchableDropdown(details_frame, self.all_languages)
        self.language_dropdown.grid(row=3, column=1, sticky=tk.EW, padx=5, pady=5)
        self.language_dropdown.entry_var = self.dataset_language
        
        # Configure grid weights
        details_frame.columnconfigure(1, weight=1)
        
        # Button frame
        button_frame = ttk.Frame(content_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        # Create a container frame for the buttons to keep them together
        btn_container = ttk.Frame(button_frame)
        btn_container.pack()
        
        # Capture button
        self.capture_btn = ttk.Button(btn_container, text="Capture Keyboard", 
                                    command=self.capture_for_dataset)
        self.capture_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        # Add Clear button
        clear_btn = ttk.Button(btn_container, text="Clear Form", 
                            command=self.reset_dataset_form)
        clear_btn.pack(side=tk.LEFT, padx=(5, 0))
        
        # Status label
        self.dataset_status_label = ttk.Label(content_frame, textvariable=self.dataset_status, font=('Arial', 10))
        self.dataset_status_label.pack(fill=tk.X, pady=5)
        
        # Image preview frame (keep its own scrollbars)
        self.preview_frame = ttk.LabelFrame(content_frame, text="Preview", padding="5")
        self.preview_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create canvas and scrollbars for preview image
        self.preview_canvas = tk.Canvas(self.preview_frame)
        self.preview_scroll_y = ttk.Scrollbar(self.preview_frame, orient="vertical", command=self.preview_canvas.yview)
        self.preview_scroll_x = ttk.Scrollbar(self.preview_frame, orient="horizontal", command=self.preview_canvas.xview)
        self.preview_canvas.configure(yscrollcommand=self.preview_scroll_y.set, xscrollcommand=self.preview_scroll_x.set)
        
        # Pack scrollbars and canvas
        self.preview_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.preview_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        self.preview_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Create frame inside canvas for the image
        self.preview_inner_frame = ttk.Frame(self.preview_canvas)
        self.preview_canvas.create_window((0, 0), window=self.preview_inner_frame, anchor="nw")
        
        # Bind canvas configure event to update scroll region
        self.preview_inner_frame.bind("<Configure>", lambda e: self.preview_canvas.configure(scrollregion=self.preview_canvas.bbox("all")))
        
        # Add the label for the image inside the inner frame
        self.preview_label = ttk.Label(self.preview_inner_frame)
        self.preview_label.pack()

        # Set initial blank image
        blank_img = Image.new('RGB', (100, 100), (240, 240, 240))
        blank_photo = ImageTk.PhotoImage(blank_img)
        self.preview_label.img = blank_photo
        self.preview_label.config(image=blank_photo)

        self.make_dropdown.entry.bind("<<ComboboxSelected>>", self.on_make_selected)

        # Load initial data for dropdowns
        self.load_dropdown_data()

    def load_dropdown_data(self):
        """Load data for all dropdowns from the database"""
        conn_str = (
            'DRIVER={ODBC Driver 17 for SQL Server};'
            'SERVER=192.168.2.6;'
            'DATABASE=TrackingModule;'
            'UID=sa;'
            'PWD=a2ca2ca2c;'
        )
        
        try:
            conn = pyodbc.connect(conn_str)
            cursor = conn.cursor()
            
            # Load makes (type=1)
            cursor.execute("SELECT ProductName FROM PartProducts WHERE type=1")
            self.all_makes = [row.ProductName for row in cursor.fetchall()]
            
            # Load layouts
            cursor.execute("SELECT name FROM KeyboardLayout")
            self.all_layouts = [row.name for row in cursor.fetchall()]
            
            # Load languages
            cursor.execute("SELECT name FROM KeyboardLanguage")
            self.all_languages = [row.name for row in cursor.fetchall()]
            
        except pyodbc.Error as e:
            messagebox.showerror("Database Error", f"Failed to load dropdown data: {str(e)}")
        finally:
            if 'conn' in locals():
                conn.close()

    def validate_dropdown_selections(self):
        """Validate that all dropdown selections are in the available options"""
        # Get current selections
        make = self.dataset_make.get().strip()
        model = self.dataset_model.get().strip()
        layout = self.dataset_layout.get().strip()
        language = self.dataset_language.get().strip()
        
        # Check if make is valid
        if make and make not in self.all_makes:
            messagebox.showerror("Invalid Selection", f"'{make}' is not a valid Make option")
            return False
        
        # Check if model is valid (only if make is valid)
        if make and model and model not in self.all_models:
            messagebox.showerror("Invalid Selection", f"'{model}' is not a valid Model option for {make}")
            return False
        
        # Check if layout is valid
        if layout and layout not in self.all_layouts:
            messagebox.showerror("Invalid Selection", f"'{layout}' is not a valid Layout option")
            return False
        
        # Check if language is valid
        if language and language not in self.all_languages:
            messagebox.showerror("Invalid Selection", f"'{language}' is not a valid Language option")
            return False
        
        return True

    def open_dataset_image_viewer(self, image_path):
        """Open the dataset image in a properly sized viewer window"""
        if not os.path.exists(image_path):
            messagebox.showerror("Error", f"Image not found at: {image_path}")
            return
        
        try:
            # Create a new top-level window
            viewer = tk.Toplevel(self.root)
            viewer.title("Dataset Image Viewer")
            
            # Load the image
            img = Image.open(image_path)
            original_width, original_height = img.size
            
            # Calculate maximum display dimensions (80% of screen size)
            screen_width = viewer.winfo_screenwidth()
            screen_height = viewer.winfo_screenheight()
            max_display_width = int(screen_width * 0.8)
            max_display_height = int(screen_height * 0.8)
            
            # Calculate scaling factor to fit image to display area
            width_ratio = max_display_width / original_width
            height_ratio = max_display_height / original_height
            scale_factor = min(width_ratio, height_ratio)
            
            # Calculate new dimensions
            new_width = int(original_width * scale_factor)
            new_height = int(original_height * scale_factor)
            
            # Resize the image
            img_resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(img_resized)
            
            # Create a canvas with scrollbars (only if needed)
            canvas = tk.Canvas(viewer, width=new_width, height=new_height, 
                            scrollregion=(0, 0, new_width, new_height))
            
            # Only add scrollbars if image is larger than display area
            if new_width > max_display_width or new_height > max_display_height:
                vsb = ttk.Scrollbar(viewer, orient="vertical", command=canvas.yview)
                hsb = ttk.Scrollbar(viewer, orient="horizontal", command=canvas.xview)
                canvas.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
                vsb.pack(side="right", fill="y")
                hsb.pack(side="bottom", fill="x")
                canvas.pack(side="left", fill="both", expand=True)
            else:
                canvas.pack()
            
            # Add the image to the canvas
            canvas.create_image(0, 0, anchor="nw", image=img_tk)
            
            # Keep a reference to the image
            canvas.image = img_tk
            
            # Set window size (slightly larger than image to account for window borders)
            window_width = min(new_width + 20, max_display_width)
            window_height = min(new_height + 40, max_display_height)  # Extra space for title bar
            
            viewer.geometry(f"{window_width}x{window_height}")
            
            # Center the window on screen
            x_pos = (screen_width - window_width) // 2
            y_pos = (screen_height - window_height) // 2
            viewer.geometry(f"+{x_pos}+{y_pos}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open image: {str(e)}")

    def on_make_selected(self, event=None):
        """When a make is selected, load the corresponding models"""
        selected_make = self.dataset_make.get()
        
        # Clear the model dropdown when make changes
        self.model_dropdown.set('')
        self.model_dropdown.values = []
        self.model_dropdown.filtered_values = []
        self.model_dropdown.update_listbox()
        
        if not selected_make:
            self.model_dropdown.entry.config(state="disabled")
            return
        
        # Enable model dropdown immediately
        self.model_dropdown.entry.config(state="normal")
        
        conn_str = (
            'DRIVER={ODBC Driver 17 for SQL Server};'
            'SERVER=192.168.2.6;'
            'DATABASE=TrackingModule;'
            'UID=sa;'
            'PWD=a2ca2ca2c;'
        )
        
        try:
            conn = pyodbc.connect(conn_str)
            cursor = conn.cursor()
            
            # First get the make ID
            cursor.execute("SELECT id FROM PartProducts WHERE type=1 AND ProductName=?", selected_make)
            make_id = cursor.fetchone()
            if not make_id:
                return
                
            # Then get all models for this make (type=2 and parentId=make_id)
            cursor.execute("""
                SELECT mo.ProductName 
                FROM PartProducts mo 
                WHERE mo.type=2 AND mo.ParentId=?
            """, make_id.id)
            
            self.all_models = [row.ProductName for row in cursor.fetchall()]
            # Update both values and filtered_values in the dropdown
            self.model_dropdown.values = self.all_models
            self.model_dropdown.filtered_values = self.all_models.copy()
            self.model_dropdown.update_listbox()
            self.model_dropdown.entry.config(state="normal")
            self.dataset_model.set('')  # Clear the model variable
            
            # Force the dropdown to show if there are values
            if self.all_models:
                self.model_dropdown.show_dropdown()
                
        except pyodbc.Error as e:
            messagebox.showerror("Database Error", f"Failed to load models: {str(e)}")
        finally:
            if 'conn' in locals():
                conn.close()

    def capture_for_dataset(self):
        """Capture an image for the keyboard dataset"""
        if self.is_capturing_dataset:
            print("Capture already in progress. Ignoring this request.")
            return
            
        # First validate the dropdown selections
        if not self.validate_dropdown_selections():
            return
        
        # Get the values from the dropdowns
        make = self.dataset_make.get().strip()
        model = self.dataset_model.get().strip()
        layout = self.dataset_layout.get().strip()
        language = self.dataset_language.get().strip()
        
        # Debug print to see what values we're getting
        print(f"Make: {make}, Model: {model}, Layout: {layout}, Language: {language}")
        
        if not make or not layout or not language:
            messagebox.showwarning("Warning", "Please fill in all keyboard details")
            return
            
        self.dataset_status.set("Preparing Camera")
        self.root.update()
        
        # Sanitize all components
        make_sanitized = self.sanitize_filename_component(make)
        model_sanitized = self.sanitize_filename_component(model)
        layout_sanitized = self.sanitize_filename_component(layout)
        language_sanitized = self.sanitize_filename_component(language)
        
        # Create the image name without spaces or special characters
        image_name = f"{make_sanitized}{model_sanitized}{layout_sanitized}{language_sanitized}.jpg"
        self.dataset_image_path = os.path.join(self.dataset_path, image_name)
        
        # Check if image already exists
        if os.path.exists(self.dataset_image_path):
            if not messagebox.askyesno("Confirm", f"Image {image_name} already exists. Overwrite?"):
                return
        
        self.is_capturing_dataset = True
        self.capture_btn.config(state='disabled')
        
        try:
            # Start camera in a separate thread
            threading.Thread(target=self._run_dataset_camera_capture, daemon=True).start()
        except Exception as e:
            # If any error occurs during thread start, ensure we clean up
            self.is_capturing_dataset = False
            self.capture_btn.config(state='normal')
            messagebox.showerror("Error", f"Failed to start capture: {str(e)}")

    def _request_dataset_capture(self):
        """Set the capture flag when the capture button is pressed"""
        self.dataset_capture_requested = True

    def _display_captured_dataset_image(self, frame):
        """Display the captured image in the dataset tab"""
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        img = self.resize_image_to_fit(img, self.preview_frame.winfo_width(), self.preview_frame.winfo_height())
        img_tk = ImageTk.PhotoImage(img)
        
        self.preview_label.img = img_tk
        self.preview_label.config(image=img_tk)
        
        # Bind click event to open in viewer
        if hasattr(self, 'dataset_image_path'):
            self.preview_label.bind("<Button-1>", 
                                lambda e: self.open_dataset_image_viewer(self.dataset_image_path))

    def _run_dataset_camera_capture(self):
        opencv_display_format = PixelFormat.Bgr8

        class DatasetHandler:
            def __init__(self, app):
                self.app = app
                self.display_queue = Queue(10)

            def get_image(self):
                return self.display_queue.get(True)

            def __call__(self, cam: Camera, stream: Stream, frame: Frame):
                if frame.get_status() == FrameStatus.Complete:
                    if frame.get_pixel_format() == opencv_display_format:
                        display = frame
                    else:
                        display = frame.convert_pixel_format(opencv_display_format)
                    self.display_queue.put(display.as_opencv_image(), True)
                cam.queue_frame(frame)

        def setup_dataset_camera(cam: Camera):
            with cam:
                try:
                    cam.ExposureAuto.set('Continuous')
                    cam.ExposureTime.set(1000)
                except (AttributeError, VmbFeatureError):
                    pass

                try:
                    cam.BalanceWhiteAuto.set('Continuous')
                except (AttributeError, VmbFeatureError):
                    pass

                try:
                    stream = cam.get_streams()[0]
                    stream.GVSPAdjustPacketSize.run()
                    while not stream.GVSPAdjustPacketSize.is_done():
                        pass
                except (AttributeError, VmbFeatureError):
                    pass

        def setup_dataset_pixel_format(cam: Camera):
            cam_formats = cam.get_pixel_formats()
            cam_color_formats = intersect_pixel_formats(cam_formats, COLOR_PIXEL_FORMATS)
            convertible_color_formats = tuple(f for f in cam_color_formats if opencv_display_format in f.get_convertible_formats())
            cam_mono_formats = intersect_pixel_formats(cam_formats, MONO_PIXEL_FORMATS)
            convertible_mono_formats = tuple(f for f in cam_mono_formats if opencv_display_format in f.get_convertible_formats())

            if opencv_display_format in cam_formats:
                cam.set_pixel_format(opencv_display_format)
            elif convertible_color_formats:
                cam.set_pixel_format(convertible_color_formats[0])
            elif convertible_mono_formats:
                cam.set_pixel_format(convertible_mono_formats[0])
            else:
                messagebox.showerror("Camera Error", "Camera does not support OpenCV compatible format.")
                return False
            return True

        try:
            # Start VmbSystem
            vmb = VmbSystem.get_instance()
            vmb.__enter__()

            cams = vmb.get_all_cameras()
            if not cams:
                # No camera found - re-enable the button
                self.root.after(0, lambda: [
                    messagebox.showerror("Error", "No camera found"),
                    setattr(self, 'is_capturing_dataset', False),
                    self.capture_btn.config(state='normal')
                ])
                vmb.__exit__(None, None, None)
                return
            cam = cams[0]
            cam.__enter__()

            setup_dataset_camera(cam)
            if not setup_dataset_pixel_format(cam):
                cam.__exit__(None, None, None)
                vmb.__exit__(None, None, None)
                return

            handler = DatasetHandler(self)
            cam.start_streaming(handler=handler, buffer_count=10)

            self.dataset_window = tk.Toplevel(self.root)
            self.dataset_window.title("Dataset Capture - Preview")
            self.dataset_window.geometry("800x600")
            self.dataset_window.resizable(False, False)

            preview_label = ttk.Label(self.dataset_window)
            preview_label.pack(fill=tk.BOTH, expand=True)

            self.dataset_capture_requested = False

            capture_btn = ttk.Button(self.dataset_window, text="Capture", command=self._request_dataset_capture)
            capture_btn.pack(pady=10)

            running = True

            def on_close():
                nonlocal running
                running = False
                try:
                    cam.stop_streaming()
                except:
                    pass
                try:
                    cam.__exit__(None, None, None)
                except:
                    pass
                try:
                    vmb.__exit__(None, None, None)
                except:
                    pass
                if self.dataset_window.winfo_exists():
                    self.dataset_window.destroy()
                self.is_capturing_dataset = False
                self.capture_btn.config(state='normal') 
                self.dataset_status.set("")


            self.dataset_window.protocol("WM_DELETE_WINDOW", on_close)

            def update_preview():
                if not running:
                    return
                try:
                    frame = handler.get_image()
                    if frame is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img = Image.fromarray(rgb)

                        w, h = preview_label.winfo_width(), preview_label.winfo_height()
                        if w > 0 and h > 0:
                            img = self.resize_image_to_fit(img, w, h)
                            img_tk = ImageTk.PhotoImage(img)
                            preview_label.img = img_tk
                            preview_label.config(image=img_tk)
                        if self.dataset_capture_requested:
                            # save the image
                            cv2.imwrite(self.dataset_image_path, frame)
                            # Extract keyboard from captured image
                            keyboard_img, cropped_path = self.extract_keyboard(self.dataset_image_path)
                            self.dataset_image_path = cropped_path
                            #update ui status
                            self.dataset_status.set(f"Image saved as {os.path.basename(self.dataset_image_path)}")
                            # Display the captured image in the preview tab
                            self.root.after(0, self._display_captured_dataset_image, keyboard_img)
                            # Reset the capture flag
                            self.dataset_capture_requested = False
                            self.dataset_window.destroy()
                            cam.stop_streaming()
                            cam.__exit__(None, None, None)
                            vmb.__exit__(None, None, None)

                            self.capture_btn.config(state='normal')
                            self.is_capturing_dataset = False
                            return
                except:
                    pass
                self.root.after(10, update_preview)

            update_preview()

        except Exception as e:
           # On any error, ensure we clean up and re-enable the button
            self.root.after(0, lambda: [
                messagebox.showerror("Camera Error", f"Failed to start dataset capture: {str(e)}"),
                setattr(self, 'is_capturing_dataset', False),
                self.capture_btn.config(state='normal')
            ])
            try:
                if 'cam' in locals():
                    cam.__exit__(None, None, None)
                if 'vmb' in locals():
                    vmb.__exit__(None, None, None)
            except:
                pass
            self.is_capturing_dataset = False

# Create the root window
root = tk.Tk()

# Create an instance of the app
app = KeyboardDetectionApp(root)

# Start the Tkinter event loop to run the app
root.mainloop()
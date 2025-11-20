# 🍫 Chocolate IN/OUT Detection System (YOLO-based)

A real-time computer vision system using **YOLOv8** that detects chocolates through a webcam, tracks **IN** and **OUT** events, measures **duration**, displays **confidence**, and saves **screenshots + logs** automatically.

This project works like a **mini CCTV AI monitoring system**.

---

## 📌 Features

### ✔ Real-time chocolate detection  
Detects chocolates using a trained YOLO model (`best.pt`).

### ✔ IN–OUT Tracking  
Tracks when chocolate enters the geofence and when it leaves.

### ✔ Auto Screenshot Capture  
Saves a **full-frame** image only at IN time (one-time save).

### ✔ Duration Timer  
Shows how long the chocolate stays inside the frame.

### ✔ JSON Logging  
Stores:
- in_time  
- out_time  
- duration_seconds  
- image path  

### ✔ Confidence Score  
Displays label + accuracy (e.g., `kacha_pop 0.92`)

### ✔ Smooth Webcam (CCTV Mode)  
Optimized for fast real-time performance.

---

## 🖼️ Demo Screenshots

### **Detection Example**
(Add your image files here)

![Demo](saved_images/demo_detection.jpg)

### **Real-Time IN Timer**

![Timer](saved_images/demo_timer.jpg)

---

## 🎥 Video Demo
(Add a video to your repo as `demo.mp4` and link it here)

[▶ Watch Demo Video](demo.mp4)

---

## 📂 Folder Structure

chocolate_detection/
│── best.pt # YOLO trained model
│── chocolate_detection.py # Main code
│── main.py # detection code
│── chocolate_log.json # IN/OUT records
│── saved_images/
│ └── chocolate_timestamp.jpg
│── README.md


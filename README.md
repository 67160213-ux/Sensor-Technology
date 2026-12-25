# TGAM AI Emotion Recognition – Raspberry Pi Edge AI

ระบบตรวจจับและจำแนกกลุ่มอารมณ์ **Positive (เชิงบวก)** และ **Negative (เชิงลบ)** แบบ Real-time จากสัญญาณคลื่นสมอง (EEG) ด้วยเซนเซอร์ **TGAM / NeuroSky** ประมวลผลบน **Raspberry Pi 4 Model B (64-bit)** พร้อมระบบเก็บข้อมูล ติดป้ายกำกับ ฝึกโมเดลแบบ Cross-Subject และ Web Dashboard ผ่าน Local Wi-Fi (ทำงาน Offline 100% หลังติดตั้ง)

---

## 1. Project Overview
โปรเจกต์นี้พัฒนาขึ้นเพื่อศึกษาและประมวลผลสัญญาณ EEG ช่องสัญญาณเดียว (Single-channel Forehead Fp1) จากโมดูล TGAM สำหรับจำแนกกลุ่มอารมณ์ 2 กลุ่ม (**Class 0: Negative**, **Class 1: Positive**) พร้อมกลไกปฏิเสธการทำนาย (**Reject Option: `UNCERTAIN` / `INVALID_SIGNAL`**) เมื่อสัญญาณรบกวนสูงหรือความมั่นใจของโมเดลต่ำกว่าเกณฑ์

## 2. Project Objectives
- รับข้อมูล Raw EEG, Signal Quality, Attention, Meditation และ Band Power จริงจาก TGAM
- กรองสัญญาณรบกวนแบบ Causal สำหรับ Real-time (ไม่ใช้ข้อมูลอนาคต) และตรวจจับ Artifact
- เก็บข้อมูลแบบ Trial-based พร้อม Self-report Label โดยแยกข้อมูล `NEUTRAL` / `UNKNOWN` ออกจากการฝึก Binary Classifier หลัก
- ฝึกและประเมินโมเดลแบบ **Cross-Subject (Leave-One-Subject-Out)** เพื่อทดสอบกับบุคคลใหม่โดยไม่เกิด Data Leakage
- Deploy บน Raspberry Pi 4 พร้อม Web Dashboard ที่เข้าใช้งานได้จากคอมพิวเตอร์และมือถือในเครือข่ายเดียวกัน

## 3. System Architecture
```text
TGAM Brainwave Sensor
   ↓ (USB Serial / Bluetooth RFCOMM / UART)
ThinkGear Binary Parser (0xAA 0xAA, Checksum Verified)
   ↓
Signal Validation & Causal Noise Filtering (DC + 50Hz Notch + 1–40Hz Bandpass)
   ↓
Single-Channel Artifact Detection & Signal Quality Assessment
   ↓
Sliding Window Segmentation (4s, 50% Overlap)
   ↓
Feature Extraction (Time Domain + Welch PSD Frequency Domain)
   ↓
Feature Scaler + Binary ML Classifier + Confidence Threshold (Reject Option)
   ↓
FastAPI Backend + SQLite + WebSocket (/ws/live)
   ↓
Web Dashboard (6 Pages via Local Wi-Fi)
```

## 4. Hardware Requirements
- **Main Computer**: Raspberry Pi 4 Model B (แนะนำ RAM 4GB ขึ้นไป)
- **Storage**: microSD Card 32GB+ (Raspberry Pi OS 64-bit)
- **Sensor**: TGAM / NeuroSky Brainwave Sensor (TGAM1 / TGAM2.9 / MindWave Mobile)
- **Interface**: USB-to-TTL Adapter (CP2102/CH340), Bluetooth SPP (`/dev/rfcomm0`), หรือ GPIO UART 3.3V

## 5. Software Requirements
- Raspberry Pi OS (64-bit / ARM64)
- Python 3.11+
- ไลบรารีใน `requirements.txt` (`fastapi`, `uvicorn`, `pyserial`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `joblib`, `psutil`, `matplotlib`, `pytest`)

## 6. Project Structure
```text
TGAM-Emotion-AI/
├── backend/
│   ├── main.py                  # FastAPI + WebSocket + Static Frontend Entry Point
│   ├── config.py                # SystemSettings & Path Configuration
│   ├── database.py              # SQLite Schema & Connections
│   ├── state.py                 # Singleton Service Container
│   ├── sensor/                  # serial_manager, thinkgear_parser, sensor_connection, raw_data_collector
│   ├── processing/              # noise_filter, artifact_detection, signal_quality, segmentation, signal_visualization
│   ├── features/                # feature_extraction, feature_selection, feature_scaling, window_manager
│   ├── collection/              # emotion_labeling, participant_manager, trial_manager, recording_manager, dataset_manager
│   ├── ai/                      # model_loader, inference_pipeline, realtime_predictor, prediction_manager
│   ├── api/                     # sensor_routes, recording_routes, training_routes, prediction_routes, settings_routes, system_routes
│   └── websocket/manager.py     # Thread-safe WebSocket Manager
├── frontend/                    # 6-Page Modern AI Web Dashboard (HTML/CSS/JS + Canvas)
├── training/                    # train.py, evaluate.py, model_comparison.py, model_export.py
├── trained_models/              # emotion_model.pkl, scaler.pkl, feature_columns.json, evaluation_report.json
├── scripts/                     # collect_data.py, train.py, start.sh
├── tools/                       # check_sensor.py
├── deploy/                      # tgam-ai.service
├── tests/                       # test_tgam_pipeline.py
├── requirements.txt
└── README.md
```

## 7. วิธีติดตั้ง Raspberry Pi OS และ Dependencies
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-venv python3-pip git bluetooth bluez
git clone <repository-url> TGAM-Emotion-AI
cd TGAM-Emotion-AI
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 8. วิธีเชื่อมต่อ TGAM
- **USB-TTL**: ต่อ `TX` ของ TGAM → `RX` ของ USB-TTL และ `GND` → `GND` เสียบเข้าพอร์ต USB ของ Raspberry Pi
- **Bluetooth (RFCOMM)**:
  ```bash
  bluetoothctl
  # scan on -> pair <MAC> -> trust <MAC> -> quit
  sudo rfcomm bind 0 <MAC>
  ```
- **GPIO UART**: ต่อที่ขา RX (GPIO 15) **ต้องใช้ระดับลอจิก 3.3V เท่านั้น**

## 9. วิธีตรวจสอบ Serial Port และ Baud Rate
ห้ามเดา Baud Rate ให้ตรวจสอบจากฮาร์ดแวร์จริงด้วยคำสั่ง:
```bash
python tools/check_sensor.py --probe
```
หรือระบุพอร์ตและ Baud Rate โดยตรง:
```bash
python tools/check_sensor.py --port /dev/ttyUSB0 --baud 57600
# บน Windows:
python tools/check_sensor.py --port COM3 --baud 57600
```

## 10. วิธีรับ Raw EEG
ระบบจะถอดรหัส ThinkGear Binary Frame (`0xAA 0xAA`) พร้อมตรวจ Checksum และแยก `Raw EEG (0x80)`, `Poor Signal (0x02)`, `Attention (0x04)`, `Meditation (0x05)` และ `ASIC EEG Power (0x83)` โดยอัตโนมัติใน `backend/sensor/thinkgear_parser.py`

## 11. วิธีตรวจสอบ Raw EEG
- ดูกราฟคลื่นสมองแบบ Real-time ได้ที่หน้า **Home Dashboard** หรือ **Data Collection**
- ตรวจสอบค่า `Signal Quality` (ควรเป็น `GOOD` หรือ `poor_signal == 0`) และ `Measured Sampling Rate`

## 12. วิธีเก็บข้อมูล Positive
1. ให้ผู้เข้าร่วมพักในสภาพแวดล้อมสงบและยินยอมเข้าร่วม (Informed Consent)
2. เปิดสื่อกระตุ้นอารมณ์เชิงบวก (เช่น วิดีโอ/ภาพที่ผ่อนคลายหรือมีความสุข)
3. รันคำสั่งหรือกดบันทึกจากหน้า **Data Collection**:
   ```bash
   python scripts/collect_data.py --participant P001 --label positive --duration 60
   ```

## 13. วิธีเก็บข้อมูล Negative
1. ให้ผู้เข้าร่วมพักจนกลับสู่สภาวะปกติ
2. เปิดสื่อกระตุ้นอารมณ์เชิงลบที่ไม่ก่ออันตรายหรือความทุกข์รุนแรง
3. บันทึกข้อมูล:
   ```bash
   python scripts/collect_data.py --participant P001 --label negative --duration 60
   ```

## 14. วิธีเก็บ Baseline
```bash
python scripts/collect_data.py --participant P001 --label baseline --duration 45
```

## 15. วิธีตรวจสอบและกำหนด Label
- หลังจบแต่ละ Trial ให้สอบถามความรู้สึกจริงของผู้เข้าร่วม (Self-report)
- หากอารมณ์ไม่ชัดเจน ให้เลือก `NEUTRAL (-1)` หรือ `UNKNOWN (-2)` เพื่อไม่ให้นำไป Train ใน Binary Classifier หลัก

## 16. วิธีสร้าง Dataset
ประมวลผลไฟล์ Raw CSV ทั้งหมดผ่าน Pipeline เดียวกัน (Causal Filtering + Artifact Rejection + Windowing + Feature Extraction) และป้องกันข้อมูลซ้ำ:
```bash
python scripts/train.py --build-dataset
```
หรือกดปุ่ม **Build Feature Dataset** บนหน้าเว็บ **Data Collection**

## 17. วิธีกรอง Noise
ระบบใช้ `EEGNoiseFilter` (`backend/processing/noise_filter.py`) ประกอบด้วย:
1. Baseline / DC Correction
2. Notch Filter 50 Hz (ลดสัญญาณรบกวนไฟบ้าน)
3. Butterworth Band-pass Filter 1–40 Hz (Order 4)
4. โหมด Real-time ใช้ **Causal IIR (`sosfilt` + `zi`)** เพื่อไม่ให้ใช้ข้อมูลอนาคต

## 18. วิธี Train Model
```bash
python scripts/train.py
```
ระบบจะเปรียบเทียบ Logistic Regression, Random Forest, SVM (RBF) และ KNN ด้วย **Leave-One-Subject-Out (LOSO)** โดยแยกบุคคลระหว่าง Train และ Test อย่างเคร่งครัด

## 19. วิธีประเมิน Model
ดูรายงานผล Cross-Subject (Accuracy, Precision, Recall, F1-score, Specificity, ROC-AUC และ Confusion Matrix) ได้ที่หน้า **Model Evaluation** หรือไฟล์ `trained_models/evaluation_report.json`

## 20. วิธี Export Model
เมื่อ Train เสร็จ ระบบจะ Export ไฟล์ทั้งหมดไปยัง `trained_models/`:
- `emotion_model.pkl`
- `scaler.pkl`
- `feature_columns.json`
- `model_metadata.json`
- `evaluation_report.json`

## 21. วิธีติดตั้ง Model บน Raspberry Pi
หากฝึกโมเดลบน PC ให้คัดลอกโฟลเดอร์ `trained_models/` มายัง Raspberry Pi:
```bash
scp -r trained_models/ pi@raspberrypi.local:~/TGAM-Emotion-AI/
```

## 22. วิธีเปิด Backend
```bash
chmod +x scripts/start.sh
./scripts/start.sh
```

## 23. วิธีเปิดเว็บไซต์
เปิดเบราว์เซอร์บน Raspberry Pi หรือเครื่องอื่นในเครือข่ายเดียวกัน:
```text
http://raspberrypi.local:8000
```

## 24. วิธีเข้าผ่าน IP Address
ตรวจสอบ IP ของ Raspberry Pi ด้วย `hostname -I` แล้วเปิด:
```text
http://<RASPBERRY_PI_IP>:8000
```

## 25. วิธีเปิดระบบอัตโนมัติเมื่อ Boot
```bash
sudo cp deploy/tgam-ai.service /etc/systemd/system/tgam-ai.service
sudo systemctl daemon-reload
sudo systemctl enable tgam-ai.service
sudo systemctl start tgam-ai.service
```

## 26. วิธีปิดระบบ
- หากเปิดผ่าน Terminal: กด `Ctrl + C`
- หากเปิดผ่าน Systemd Service:
  ```bash
  sudo systemctl stop tgam-ai.service
  ```

## 27. วิธีแก้ไขปัญหา
- **Permission denied บน `/dev/ttyUSB0`**: รัน `sudo usermod -aG dialout $USER` แล้ว Logout/Login ใหม่
- **ไม่มี Raw EEG (`raw_samples_parsed == 0`)**: ตรวจสอบ Baud Rate ด้วย `python tools/check_sensor.py --probe` (TGAM โหมด Raw มักใช้ `57600`)
- **ขึ้น `INVALID_SIGNAL` ตลอด**: ตรวจสอบ Contact ของขั้วหน้าผาก (Fp1) และคลิปหนีบหู (Reference/Ground)

## 28. ข้อจำกัดของระบบ
- **TGAM เป็น Single-Channel EEG** ไม่สามารถแยกแหล่งสัญญาณรบกวนเชิงพื้นที่ด้วย ICA ได้อย่างสมบูรณ์ และมีข้อจำกัดในการจำแนกอารมณ์ที่ซับซ้อน
- EEG ไม่ได้วัดอารมณ์โดยตรง โมเดลทำนายแนวโน้มจากรูปแบบคลื่นสมองต่อ Window และต้องมีสถานะ `UNCERTAIN` เมื่อความมั่นใจต่ำกว่าเกณฑ์

## 29. แนวทางพัฒนาต่อ
- เพิ่มจำนวนผู้เข้าร่วมทดลอง (15–30+ คน) เพื่อลดความแปรปรวนระหว่างบุคคล
- ทดลอง Subject-Independent Domain Adaptation หรือ Calibration Baseline 30 วินาทีสำหรับบุคคลใหม่

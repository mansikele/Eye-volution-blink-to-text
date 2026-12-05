# 👁️ EYEVolution – Eye-Blink Based Assistive Communication System

EYEVolution is a Python-based assistive communication system designed to help individuals with speech or mobility difficulties communicate using eye blinks.

The system uses real-time eye tracking and blink detection to interpret different blink patterns and convert them into meaningful commands. It also provides voice output and visual feedback to support communication.

## ✨ Key Features

- **Real-Time Eye Tracking:** Uses a webcam and MediaPipe Face Mesh to track eye movements.
- **Eye Blink Detection:** Detects and interprets short, long, and double-short blinks.
- **EAR Calibration:** Calibrates the Eye Aspect Ratio (EAR) threshold for blink detection.
- **Category-Based Communication:** Provides predefined communication options under:
  - Basic Needs
  - Medical Help
  - Social / Communication
  - Custom Morse
- **Morse Code Communication:** Allows users to communicate through blink patterns.
- **Voice Output:** Converts selected messages into speech using Windows Text-to-Speech.
- **Emergency Alerts:** Displays an on-screen emergency alert and provides a voice announcement.
- **Live Analytics:** Displays blink-related graphs and session statistics.
- **Session Summary:** Provides a summary of the user's interaction during the session.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Webcam access and image processing |
| MediaPipe | Facial landmark and eye tracking |
| NumPy | Numerical computations |
| Matplotlib | Live analytics and visualizations |
| PowerShell System.Speech | Text-to-speech functionality |

## ⌨️ Keyboard Controls

The application supports keyboard controls for navigation and testing.

| Key | Action |
|---|---|
| N | Simulate a short blink / Next |
| S | Simulate a long blink / Select |
| B | Simulate a double-short blink / Back |
| Q | Quit the application |

## 📂 Project Structure

```text
EyeVolution/
│
├── EyeVolution_FFinal.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── Assets/
    ├── project-banner.png
    ├── main-interface.png
    └── analytics-dashboard.png
```

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mansikele/Eye-volution-blink-to-text.git
```

### 2. Navigate to the Project Folder

```bash
cd EyeVolution
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python EyeVolution_FFinal.py
```

## 💻 System Requirements

- Windows operating system
- Python installed
- Webcam
- Working microphone or audio output device
- Internet connection for installing dependencies

**Note:** The voice output uses Windows PowerShell System.Speech.

## ⚠️ Important Note

The emergency alert feature in this GitHub version provides local on-screen and voice alerts only. It does not send SMS messages or use Twilio integration.

The system is an academic assistive communication prototype and should not be treated as a certified medical or emergency-response device.

## 🔮 Future Scope

- Improve blink detection under different lighting conditions.
- Add support for multiple languages.
- Explore additional assistive communication features.
- Improve accessibility and usability.

## 👩‍💻 Author

**Mansi Kele**  
Computer Engineering Graduate | Aspiring Data Analyst

---

⭐ If you find this project interesting, feel free to explore the repository!

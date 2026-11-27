# SpeedCam — Traffic Speed Detector (website, uses your camera)

Point your phone at a road and it detects cars, buses, trucks and motorcycles,
tracks them, and shows each one's speed in km/h — live in the browser.
Colour-coded boxes: green &lt; 60, yellow 60–100, red &gt; 100 km/h.
Speeds are logged on the page and can be downloaded as CSV.

**Live site:** https://benyahya7.github.io/traffic-speed-detector/

## How to use

1. Open the site on your phone (HTTPS, camera permission required).
2. Tap **Start camera** (rear camera by default; switch if needed).
3. Hold the phone **still** — prop it up or use a tripod.
4. Drag the two blue lines so they cross a stretch of road whose real length
   you know, and type that length in metres.
5. Cars crossing both lines get a speed. Tap **Download speeds (CSV)** for the log.

## How it works

- **Detection:** YOLO11n running entirely in the browser with ONNX Runtime Web
  (WebAssembly, single thread when the page isn't cross-origin isolated).
  Video never leaves the device.
- **Tracking:** a small greedy centroid tracker (the built-in ByteTrack never
  confirms tracks on small jittery boxes, so this replaces it).
- **Speed:** when a tracked centre crosses line A then line B, speed =
  distance ÷ time × 3.6. Times use the real clock, so it stays right even
  when the frame rate varies.

## Calibration

Speeds are only as accurate as the distance you enter between the lines.
Measure it on the road — between two lamp posts, lane markings, or on a map.

A fixed high-angle view (bridge, window, drone) works. A moving dashcam view
does not: cars don't cross the lines at a steady rate from a moving camera.

## Files

- `index.html`, `app.js`, `style.css` — the app
- `ort.min.js`, `vendor/` — ONNX Runtime Web 1.20.0 (vendored, no CDN)
- `yolo11n.onnx` — the YOLO11n detection model (Ultralytics, exported from
  the official `yolo11n.pt`)

The matching Python/Colab version lives in the same project folder
(`speed_detector.py`, `traffic-speed-detector.ipynb`).

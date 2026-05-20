# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies
flutter pub get

# Run app (debug)
flutter run

# Run on specific device
flutter run -d <device-id>

# Build release APK
flutter build apk --release

# Run tests
flutter test

# Analyze code
flutter analyze

# Format code
dart format lib/
```

## Architecture

**Krishok** is a Flutter app for farmers to diagnose crop diseases (Potato, Tomato, Rice) using on-device TFLite ML models, paired with real-time sensor data from an ESP32 IoT device.

### State & Data Flow

Global state lives in `lib/providers/app_state.dart` (`AppState extends ChangeNotifier`), which polls the ESP32 device every 5 seconds. All screens consume it via `context.watch<AppState>()`. The UI uses a 6-tab `IndexedStack` (`home_navigation.dart`) to preserve tab state.

```
Screens → AppState (Provider) → ESP32Service (HTTP 192.168.4.1/api/data)
                              → ScanHistoryService (SharedPreferences JSON)
AIScanScreen → MLService (TFLite) → assets/models/{potato,tomato,rice}/
WeatherScreen → WeatherService (Open-Meteo API)
```

### Key Services

- **`MLService`** (`lib/services/ml_service.dart`): Lazy-loads TFLite models, preprocesses images, handles NCHW/NHWC layouts and int8/float32 quantization, returns top-3 softmax predictions.
- **`ESP32Service`**: HTTP client targeting the ESP32 in AP mode at `192.168.4.1`. Parses `/api/data` JSON into `SensorData` (NPK, SHT20 temperature/humidity, soil moisture).
- **`ScanHistoryService`**: Persists scan records to `SharedPreferences`. Computes weekly stats with risk classification (Low <25%, Moderate 25–50%, High 50–75%, Critical 75%+).

### Models & Assets

TFLite model files live in `assets/models/{potato,tomato,rice}/` — each directory contains a `*_fasternet_float16.tflite` model and a labels text file. These are bundled at build time via `pubspec.yaml`.

### Theme

`lib/theme/app_theme.dart` (`KrishokColors`) defines the earthy green palette. Typography uses Google Fonts Poppins (Material 3).

## Notes

- **Gemini API key**: Set `_apiKey` in `lib/services/gemini_service.dart:5`. Used by chat and AI disease insight.
- `test/ml_service.dart` is a reference prototype excluded from analysis (`analysis_options.yaml`) — not part of the test suite.
- The ESP32 IP (`192.168.4.1`) is hardcoded for AP mode but configurable via settings screen.
- ML inference runs on the main thread; avoid passing very large images without preprocessing first.
- Scan history is managed through `AppState` (not `ScanHistoryService` directly) so the History screen updates in real time after every scan.

# Basic Pitch - Comprehensive Code Review and Documentation

**Version:** 0.4.0
**Repository Status:** Clean, on branch `claude/review-document-code-01YVEY38H4PQB8YDcexbXuMm`
**Last Commit:** `f423902` - Merge pull request #161 (Remove CoreML debug prints)
**License:** Apache 2.0
**Maintainer:** Spotify Audio Intelligence Lab

---

## 1. Project Overview

### 1.1 Description
Basic Pitch is a Python library for **Automatic Music Transcription (AMT)** developed by Spotify's Audio Intelligence Lab. It uses a lightweight neural network to convert audio files to MIDI format with pitch bend detection.

### 1.2 Key Features
- **Instrument-agnostic**: Works with any instrument
- **Polyphonic support**: Handles multiple simultaneous notes
- **Pitch bend detection**: Captures microtonal variations
- **Multiple backend support**: TensorFlow, CoreML, TFLite, ONNX
- **Cross-platform**: macOS, Windows, Linux
- **Python versions**: 3.8, 3.9, 3.10, 3.11

### 1.3 Research Paper
Published at ICASSP 2022: "A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation"

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           BASIC PITCH ARCHITECTURE                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────┐     ┌────────────────┐     ┌────────────────┐     ┌────────┐ │
│  │  Audio   │────▶│ Feature Extract│────▶│ Neural Network │────▶│ Output │ │
│  │  Input   │     │ (CQT/Harmonic) │     │ (CNN Layers)   │     │ MIDI   │ │
│  └──────────┘     └────────────────┘     └────────────────┘     └────────┘ │
│       │                   │                      │                   │      │
│       ▼                   ▼                      ▼                   ▼      │
│  librosa load      CQT Transform           Contour/Note/         PrettyMIDI│
│  22.05kHz mono     Harmonic Stacking       Onset outputs         generation│
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 Processing Pipeline

1. **Audio Input** → Loaded via librosa, resampled to 22.05 kHz mono
2. **Windowing** → Audio split into 2-second windows with 30-frame overlap
3. **Feature Extraction** → Constant-Q Transform (CQT) with harmonic stacking
4. **Neural Network Inference** → Produces three outputs:
   - `note`: Note activation probabilities
   - `onset`: Note onset probabilities
   - `contour`: Pitch contour for pitch bend detection
5. **Post-processing** → Peak detection, note creation, pitch bend estimation
6. **MIDI Generation** → Output to MIDI file with pitch bends

---

## 3. File Structure Analysis

### 3.1 Core Source Files (`basic_pitch/`)

| File | Lines | Purpose |
|------|-------|---------|
| `__init__.py` | 96 | Package init, backend detection, model path resolution |
| `constants.py` | 70 | Audio processing constants, frequency bins, dataset weights |
| `inference.py` | 588 | Main inference pipeline, Model class, predict functions |
| `note_creation.py` | 499 | Model output to note events, MIDI creation, pitch bends |
| `models.py` | 300 | Neural network architecture (TensorFlow/Keras) |
| `train.py` | 289 | Training script with callbacks and dataset loading |
| `predict.py` | 199 | CLI entry point (`basic-pitch` command) |
| `nn.py` | 112 | Neural network utility layers |
| `visualize.py` | 229 | Visualization utilities for model outputs |
| `callbacks.py` | 75 | Training callbacks for TensorBoard |
| `commandline_printing.py` | 75 | Console output formatting |

### 3.2 Data Module (`basic_pitch/data/`)

| File | Purpose |
|------|---------|
| `pipeline.py` | Apache Beam pipeline for TFRecord batch processing |
| `tf_example_serialization.py` | Serialize training examples to TFRecord |
| `tf_example_deserialization.py` | Deserialize TFRecords for training |
| `commandline.py` | CLI for data processing |
| `download.py` | Dataset download utilities |

### 3.3 Dataset Processors (`basic_pitch/data/datasets/`)

| File | Dataset | Description |
|------|---------|-------------|
| `maestro.py` | MAESTRO | Piano dataset, weight=5 |
| `guitarset.py` | GuitarSet | Guitar recordings, weight=2 |
| `medleydb_pitch.py` | MedleyDB-Pitch | Polyphonic pitch, weight=2 |
| `ikala.py` | iKala | Karaoke vocals, weight=2 |
| `slakh.py` | Slakh2100 | Synthesized music, weight=2 |

### 3.4 Custom Layers (`basic_pitch/layers/`)

| File | Purpose |
|------|---------|
| `nnaudio.py` | CQT implementation ported from PyTorch NNAudio |
| `signal.py` | Signal processing utilities |
| `math.py` | Mathematical operations |

### 3.5 Saved Models (`basic_pitch/saved_models/icassp_2022/`)

```
icassp_2022/
├── nmp/              # TensorFlow SavedModel
├── nmp.mlpackage/    # CoreML format (macOS)
├── nmp.tflite        # TensorFlow Lite
└── nmp.onnx          # ONNX format
```

---

## 4. Core Module Documentation

### 4.1 Constants (`constants.py`)

```python
# Audio Processing
AUDIO_SAMPLE_RATE = 22050      # Hz
FFT_HOP = 256                   # samples
N_FFT = 2048                    # 8 * FFT_HOP
AUDIO_WINDOW_LENGTH = 2         # seconds
AUDIO_N_SAMPLES = 43776         # samples per window

# Pitch Analysis
ANNOTATIONS_BASE_FREQUENCY = 27.5  # A0 (lowest piano key)
ANNOTATIONS_N_SEMITONES = 88       # piano range
NOTES_BINS_PER_SEMITONE = 1
CONTOURS_BINS_PER_SEMITONE = 3

# Frame Timing
ANNOTATIONS_FPS = 86            # ~86 frames per second
N_FREQ_BINS_NOTES = 88
N_FREQ_BINS_CONTOURS = 264      # 88 * 3
```

### 4.2 Model Class (`inference.py:70-182`)

The `Model` class provides a unified interface across all backend runtimes:

```python
class Model:
    class MODEL_TYPES(enum.Enum):
        TENSORFLOW = enum.auto()
        COREML = enum.auto()
        TFLITE = enum.auto()
        ONNX = enum.auto()

    def __init__(self, model_path: Union[pathlib.Path, str]):
        # Attempts to load model in order: TF → CoreML → TFLite → ONNX
        # Raises ValueError if no compatible runtime found

    def predict(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        # Returns {"note": ..., "onset": ..., "contour": ...}
```

**Backend Priority:**
1. TensorFlow (if installed)
2. CoreML (macOS only)
3. TensorFlow Lite (Linux default)
4. ONNX (Windows default, with CUDA support)

### 4.3 Inference Functions (`inference.py`)

#### `predict()` (lines 414-489)
Main prediction function for single audio files.

```python
def predict(
    audio_path: Union[pathlib.Path, str],
    model_or_model_path: Union[Model, pathlib.Path, str] = ICASSP_2022_MODEL_PATH,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    minimum_note_length: float = 127.70,  # ms
    minimum_frequency: Optional[float] = None,
    maximum_frequency: Optional[float] = None,
    multiple_pitch_bends: bool = False,
    melodia_trick: bool = True,
    debug_file: Optional[pathlib.Path] = None,
    midi_tempo: float = 120,
) -> Tuple[Dict[str, np.array], pretty_midi.PrettyMIDI, List[Tuple]]:
```

**Returns:**
- `model_output`: Raw model predictions (note, onset, contour arrays)
- `midi_data`: PrettyMIDI object
- `note_events`: List of `(start_time, end_time, pitch, amplitude, pitch_bends)`

#### `predict_and_save()` (lines 492-587)
Batch prediction with file output.

```python
def predict_and_save(
    audio_path_list: Sequence[Union[pathlib.Path, str]],
    output_directory: Union[pathlib.Path, str],
    save_midi: bool,
    sonify_midi: bool,
    save_model_outputs: bool,
    save_notes: bool,
    model_or_model_path: Union[Model, str, pathlib.Path],
    ...
) -> None:
```

**Output Files:**
- `{basename}_basic_pitch.mid` - MIDI transcription
- `{basename}_basic_pitch.npz` - Raw model outputs
- `{basename}_basic_pitch.wav` - Sonified MIDI audio
- `{basename}_basic_pitch.csv` - Note events CSV

### 4.4 Note Creation (`note_creation.py`)

#### `model_output_to_notes()` (lines 46-110)
Converts model output to MIDI notes with pitch bends.

Key algorithms:
1. **Onset detection**: Peak picking on onset activation matrix
2. **Note tracking**: Follow energy above threshold from onset
3. **Melodia trick**: Additional note detection from remaining energy
4. **Pitch bend estimation**: Gaussian-weighted contour analysis

#### `output_to_notes_polyphonic()` (lines 347-498)
Polyphonic note decoding with:
- Onset peak detection with threshold
- Frame energy tracking with tolerance
- Minimum note length filtering
- Melodia post-processing for missed notes

### 4.5 Neural Network Model (`models.py`)

```python
def model(
    n_harmonics: int = 8,
    n_filters_contour: int = 32,
    n_filters_onsets: int = 32,
    n_filters_notes: int = 32,
    no_contours: bool = False,
) -> tf.keras.Model:
```

**Architecture:**
1. **Input**: `(batch, 43776, 1)` - 2-second audio window
2. **CQT Layer**: Constant-Q Transform with harmonic stacking
3. **Contour Branch**:
   - Conv2D(32, 5x5) → BatchNorm → ReLU
   - Conv2D(8, 3x39) → BatchNorm → ReLU
   - Conv2D(1, 5x5, sigmoid) → Contour output (264 bins)
4. **Note Branch**:
   - Conv2D(32, 7x7, stride=1x3) → ReLU
   - Conv2D(1, 7x3, sigmoid) → Note output (88 bins)
5. **Onset Branch**:
   - Conv2D(32, 5x5, stride=1x3) → BatchNorm → ReLU
   - Concatenate with note activations
   - Conv2D(1, 3x3, sigmoid) → Onset output (88 bins)

**Loss Function**: Binary cross-entropy with optional label smoothing (0.2) and class weighting for onsets.

---

## 5. CLI Reference

### 5.1 Basic Pitch (`basic-pitch`)

```bash
basic-pitch <output-directory> <input-audio-path> [options]

Options:
  --model-path PATH           Custom model path
  --model-serialization TYPE  Force backend: tf|coreml|tflite|onnx
  --save-midi                 Save MIDI file (default: true)
  --sonify-midi               Render MIDI to WAV audio
  --save-model-outputs        Save raw model output as NPZ
  --save-note-events          Save note events as CSV
  --onset-threshold FLOAT     Onset detection threshold (default: 0.5)
  --frame-threshold FLOAT     Frame sustain threshold (default: 0.3)
  --minimum-note-length MS    Minimum note length (default: 127.7)
  --minimum-frequency HZ      Filter low frequencies
  --maximum-frequency HZ      Filter high frequencies
  --multiple-pitch-bends      Allow pitch bends on overlapping notes
  --midi-tempo BPM            MIDI tempo (default: 120)
  --no-melodia                Skip melodia post-processing
```

### 5.2 Dataset Download (`bp-download`)

```bash
bp-download --dataset <name> --output <path>
```

---

## 6. Dependencies

### 6.1 Core Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| librosa | >=0.8.0 | Audio loading and processing |
| pretty_midi | >=0.2.9 | MIDI file creation |
| numpy | >=1.18 | Numerical operations |
| scipy | >=1.4.1 | Signal processing |
| scikit-learn | * | ML utilities |
| mir_eval | >=0.6 | Music IR evaluation |
| resampy | >=0.2.2,<0.4.3 | Audio resampling |

### 6.2 Platform-Specific ML Backends

| Platform | Default Backend | Package |
|----------|-----------------|---------|
| macOS | CoreML | coremltools |
| Linux | TFLite | tflite-runtime |
| Windows | ONNX | onnxruntime |
| Python >=3.11 | TensorFlow | tensorflow |

### 6.3 Optional Dependencies

```bash
pip install basic-pitch[tf]      # TensorFlow
pip install basic-pitch[coreml]  # CoreML
pip install basic-pitch[onnx]    # ONNX
pip install basic-pitch[data]    # Data pipeline (Apache Beam)
pip install basic-pitch[test]    # Testing
pip install basic-pitch[dev]     # Full development
```

---

## 7. Test Suite

### 7.1 Test Structure

```
tests/
├── test_inference.py              # Inference pipeline tests
├── test_note_creation.py          # Note detection tests
├── test_nn.py                     # Neural network layer tests
├── test_callbacks.py              # Training callback tests
├── data/
│   ├── test_maestro.py           # MAESTRO dataset tests
│   ├── test_guitarset.py         # GuitarSet tests
│   ├── test_medleydb_pitch.py    # MedleyDB tests
│   ├── test_ikala.py             # iKala tests
│   ├── test_slakh.py             # Slakh tests
│   ├── test_pipeline.py          # Beam pipeline tests
│   ├── test_tf_example_*.py      # TFRecord tests
│   └── utils.py                  # Test utilities
└── resources/
    ├── vocadito_10.wav           # Test audio (~800KB)
    ├── vocadito_14.wav           # Test audio (~1MB)
    └── vocadito_10/
        ├── model_output.npz      # Expected outputs
        └── note_events.npz       # Expected note events
```

### 7.2 Test Configuration (`tox.ini`)

| Environment | Purpose | Command |
|-------------|---------|---------|
| py38-py311 | Unit tests | `pytest tests --ignore tests/test_nn.py` |
| full | Complete tests | `pytest tests` |
| data | Data pipeline | `pytest tests/data` |
| check-formatting | Black | `black --check` |
| lint | Flake8 | `flake8` |
| mypy | Type checking | `mypy --strict` |

---

## 8. Code Quality Assessment

### 8.1 Strengths

1. **Well-structured architecture**: Clear separation between inference, note creation, and model definition
2. **Multi-backend support**: Graceful fallback across TF, CoreML, TFLite, ONNX
3. **Comprehensive CLI**: Full control over all parameters
4. **Good documentation**: README, docstrings, and type hints throughout
5. **Robust error handling**: Validation functions, meaningful error messages
6. **Apache Beam integration**: Scalable data processing pipeline
7. **Extensive test coverage**: Unit tests for all major components

### 8.2 Areas for Improvement

1. **Type hints**: Some functions missing complete type annotations
2. **Magic numbers**: Some constants like `0.0018` offset in `model_frames_to_time()` lack documentation
3. **Error recovery**: Some exception handlers re-raise without additional context
4. **GPU support**: ONNX CUDA support added but TFLite GPU not utilized

### 8.3 Security Considerations

- No external network calls during inference
- File path validation in `verify_input_path()` and `verify_output_dir()`
- No pickle/unsafe deserialization
- Model files are bundled (no remote loading by default)

---

## 9. API Quick Reference

### 9.1 Programmatic Usage

```python
from basic_pitch.inference import predict, predict_and_save, Model
from basic_pitch import ICASSP_2022_MODEL_PATH

# Simple prediction
model_output, midi_data, note_events = predict("audio.wav")

# With custom parameters
model_output, midi_data, note_events = predict(
    "audio.wav",
    onset_threshold=0.6,
    frame_threshold=0.4,
    minimum_note_length=100,
    minimum_frequency=80.0,
    maximum_frequency=2000.0,
    multiple_pitch_bends=True,
    melodia_trick=True,
)

# Batch processing with file output
predict_and_save(
    ["audio1.wav", "audio2.wav"],
    "/output/dir",
    save_midi=True,
    sonify_midi=True,
    save_model_outputs=True,
    save_notes=True,
    model_or_model_path=ICASSP_2022_MODEL_PATH,
)

# Pre-load model for multiple predictions
model = Model(ICASSP_2022_MODEL_PATH)
for audio in audio_files:
    output, midi, notes = predict(audio, model)
```

### 9.2 Output Format

**Note Events Tuple:**
```python
(
    start_time_s: float,      # Start time in seconds
    end_time_s: float,        # End time in seconds
    pitch_midi: int,          # MIDI note number (21-108)
    amplitude: float,         # Velocity 0.0-1.0
    pitch_bends: List[int],   # Pitch bend values (or None)
)
```

**Model Output Dictionary:**
```python
{
    "note": np.array,     # Shape: (n_frames, 88)
    "onset": np.array,    # Shape: (n_frames, 88)
    "contour": np.array,  # Shape: (n_frames, 264)
}
```

---

## 10. Training Infrastructure

### 10.1 Training Script (`train.py`)

```bash
python -m basic_pitch.train \
    --source /path/to/tfrecords \
    --output /path/to/output \
    --epochs 500 \
    --batch-size 16 \
    --learning-rate 0.001 \
    --maestro --guitarset --slakh  # Enable datasets
```

### 10.2 Callbacks

- **TensorBoard**: Training visualization
- **EarlyStopping**: Patience=25 epochs
- **ReduceLROnPlateau**: LR reduction on plateau
- **ModelCheckpoint**: Best model and epoch checkpoints
- **VisualizeCallback**: Custom visualization with sonification

### 10.3 Dataset Preparation

```bash
# Generate TFRecords using Apache Beam
bp-download --dataset maestro --output /data/maestro
python -m basic_pitch.data.pipeline \
    --dataset maestro \
    --input /data/maestro \
    --output /tfrecords
```

---

## 11. Recent Changes

### Recent Commits (Last 10):
1. `f423902` - Merge PR #161: Remove CoreML debug prints
2. `68228a7` - Remove CoreML debug prints
3. `53f6738` - Merge PR #146: ONNX GPU support
4. `b7e349d` - Use CUDA with ONNX if available
5. `9991303` - Bump to version 0.4.0
6. `23be163` - Merge PR #136: Add training code
7. `fdb4a80` - Format change in constants.py
8. `cebd1d6` - Update constants.py
9. `1a2dfa6` - Add docstrings for tf_example_deserialization
10. `435b5fa` - Split enum

---

## 12. Conclusion

Basic Pitch is a well-engineered, production-ready Python library for automatic music transcription. Key strengths include:

- **Lightweight**: Small model footprint with efficient inference
- **Flexible**: Multiple backend support for cross-platform deployment
- **Accurate**: State-of-the-art pitch detection with bend estimation
- **Extensible**: Clean architecture enabling training on custom datasets

The codebase follows Python best practices with comprehensive testing, type hints, and documentation. It's suitable for both research and production applications.

---

*Generated: 2025-11-29*
*Review Branch: claude/review-document-code-01YVEY38H4PQB8YDcexbXuMm*

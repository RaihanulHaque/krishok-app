import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

// ════════════════════════════════════════════════════════════════════════════════
// HIERARCHICAL MODEL — single shared backbone, 4 outputs:
//   crop_logits, disease_potato, disease_rice, disease_tomato
// Stage-1 (crop) routes to the matching Stage-2 disease head automatically.
// ════════════════════════════════════════════════════════════════════════════════

enum ModelPrecision { float32, int8 }

const String _kHierFloat32Path =
    'assets/models/hierarchical/hierarchical_float32.tflite';
const String _kHierInt8Path =
    'assets/models/hierarchical/hierarchical_int8.tflite';
const String _kClassNamesPath =
    'assets/models/hierarchical/class_names.json';

// Crop index order MUST match Python config.CROPS — the training pipeline
// persists this order in class_names.json and reorders would break routing.
const List<String> _kCrops = ['potato', 'rice', 'tomato'];

// ImageNet stats (timm pretrained_cfg) — same as eval transform in Python.
const List<double> _kMean = [0.485, 0.456, 0.406];
const List<double> _kStd = [0.229, 0.224, 0.225];

/// Display-side crop metadata. The active crop is *detected* by the model;
/// the user never picks. The enum exists purely so the UI / scan history can
/// show a friendly emoji + name for whichever crop was predicted.
enum KrishokModel {
  potato(displayName: 'Potato', crop: 'potato', labelPrefix: 'Potato', emoji: '🥔'),
  rice(displayName: 'Rice', crop: 'rice', labelPrefix: 'Rice', emoji: '🌾'),
  tomato(displayName: 'Tomato', crop: 'tomato', labelPrefix: 'Tomato', emoji: '🍅');

  const KrishokModel({
    required this.displayName,
    required this.crop,
    required this.labelPrefix,
    required this.emoji,
  });

  final String displayName;
  final String crop;
  final String labelPrefix;
  final String emoji;

  static KrishokModel fromCrop(String crop) =>
      KrishokModel.values.firstWhere((m) => m.crop == crop);
}

class PredictionResult {
  final String label;
  final double confidence;
  final bool isTopResult;

  const PredictionResult({
    required this.label,
    required this.confidence,
    required this.isTopResult,
  });

  /// `Potato___Early_blight` → `Early Blight`
  String get prettyLabel {
    final parts = label.split('___');
    final disease = parts.length > 1 ? parts.last : parts.first;
    return disease.replaceAll('_', ' ').trim();
  }

  bool get isHealthy => label.toLowerCase().contains('healthy');
  String get confidencePercent => '${(confidence * 100).toStringAsFixed(1)}%';
}

class InferenceResult {
  final KrishokModel crop;
  final double cropConfidence;
  final Map<String, double> cropProbs;
  final List<PredictionResult> diseases;

  const InferenceResult({
    required this.crop,
    required this.cropConfidence,
    required this.cropProbs,
    required this.diseases,
  });

  PredictionResult get topDisease => diseases.first;
}

class MLServiceException implements Exception {
  final String message;
  final String code;
  const MLServiceException(this.message, this.code);

  @override
  String toString() => 'MLServiceException[$code]: $message';
}

class MLService {
  Interpreter? _interpreter;
  ModelPrecision? _loadedPrecision;

  // Per-output tensor indices resolved at load time.
  int _idxCrop = -1;
  final Map<String, int> _idxDisease = {};

  int _inputH = 224;
  int _inputW = 224;

  // class_names.json content.
  Map<String, List<String>> _diseasesPerCrop = {};

  bool get isLoaded => _interpreter != null;
  ModelPrecision? get loadedPrecision => _loadedPrecision;

  Future<void> loadModel({
    bool force = false,
    ModelPrecision precision = ModelPrecision.float32,
  }) async {
    if (!force && isLoaded && _loadedPrecision == precision) {
      debugPrint('[MLService] hierarchical model already loaded ($precision)');
      return;
    }

    _close();
    final path = precision == ModelPrecision.float32
        ? _kHierFloat32Path
        : _kHierInt8Path;

    debugPrint('[MLService] loading $path');
    try {
      _interpreter = await Interpreter.fromAsset(path);
    } catch (e) {
      throw MLServiceException(
        'Failed to load model asset "$path": $e',
        'ASSET_NOT_FOUND',
      );
    }
    _loadedPrecision = precision;

    final inputs = _interpreter!.getInputTensors();
    final inShape = inputs[0].shape; // expect [1, H, W, 3] (NHWC)
    if (inShape.length == 4 && inShape[3] == 3) {
      _inputH = inShape[1];
      _inputW = inShape[2];
    }
    debugPrint('[MLService] input shape=$inShape  H=$_inputH W=$_inputW');

    _resolveTensorIndices();
    await _loadClassNames();
  }

  /// Match the 4 outputs by tensor name substring; fall back to shape if names
  /// are stripped (onnx2tf sometimes renames). Crop tensor has last-dim 3,
  /// disease tensors have last-dim ∈ {3, 5, 8} matching potato/rice/tomato.
  void _resolveTensorIndices() {
    final outs = _interpreter!.getOutputTensors();
    _idxCrop = -1;
    _idxDisease.clear();

    for (int i = 0; i < outs.length; i++) {
      final name = outs[i].name.toLowerCase();
      if (name.contains('crop')) {
        _idxCrop = i;
      } else if (name.contains('potato')) {
        _idxDisease['potato'] = i;
      } else if (name.contains('rice')) {
        _idxDisease['rice'] = i;
      } else if (name.contains('tomato')) {
        _idxDisease['tomato'] = i;
      }
      debugPrint('[MLService] output[$i] name="${outs[i].name}" shape=${outs[i].shape}');
    }

    // Shape-based fallback for any unmapped tensors.
    const expected = {'potato': 3, 'rice': 5, 'tomato': 8};
    for (int i = 0; i < outs.length; i++) {
      final last = outs[i].shape.last;
      if (i == _idxCrop || _idxDisease.values.contains(i)) continue;
      if (last == 3 && _idxCrop == -1) {
        _idxCrop = i;
        continue;
      }
      for (final entry in expected.entries) {
        if (last == entry.value && !_idxDisease.containsKey(entry.key)) {
          _idxDisease[entry.key] = i;
          break;
        }
      }
    }

    if (_idxCrop == -1 || _idxDisease.length != 3) {
      throw MLServiceException(
        'Could not resolve hierarchical output tensors '
        '(crop=$_idxCrop, disease=$_idxDisease)',
        'TENSOR_RESOLVE_FAILED',
      );
    }
    debugPrint('[MLService] resolved crop=$_idxCrop  disease=$_idxDisease');
  }

  Future<void> _loadClassNames() async {
    final raw = await rootBundle.loadString(_kClassNamesPath);
    final json = jsonDecode(raw) as Map<String, dynamic>;
    final crops = (json['crops'] as List).cast<String>();
    if (!listEquals(crops, _kCrops)) {
      throw MLServiceException(
        'class_names.json crop order $crops != expected $_kCrops',
        'CLASS_NAMES_MISMATCH',
      );
    }
    final diseases = json['diseases'] as Map<String, dynamic>;
    _diseasesPerCrop = {
      for (final c in _kCrops) c: (diseases[c] as List).cast<String>(),
    };
    debugPrint('[MLService] class names: $_diseasesPerCrop');
  }

  Future<InferenceResult> runInference(File imageFile) async {
    if (!isLoaded) {
      throw const MLServiceException(
        'Model not loaded — call loadModel() first.',
        'MODEL_NOT_LOADED',
      );
    }

    final image = await _loadImage(imageFile);
    final input = _imageToTensor(image);

    final outputs = <int, Object>{};
    final outTensors = _interpreter!.getOutputTensors();
    for (int i = 0; i < outTensors.length; i++) {
      outputs[i] = _zerosFloat(outTensors[i].shape) as Object;
    }

    try {
      _interpreter!.runForMultipleInputs([input], outputs);
    } catch (e) {
      throw MLServiceException('TFLite inference error: $e', 'INFERENCE_ERROR');
    }

    final cropLogits = _flatten1(outputs[_idxCrop] as List);
    final cropProbs = _softmax(cropLogits);
    int cropIdx = 0;
    for (int i = 1; i < cropProbs.length; i++) {
      if (cropProbs[i] > cropProbs[cropIdx]) cropIdx = i;
    }
    final crop = _kCrops[cropIdx];
    final diseaseLogits =
        _flatten1(outputs[_idxDisease[crop]!] as List);
    final diseaseProbs = _softmax(diseaseLogits);
    final diseases = _buildResults(crop, diseaseProbs);

    final cropProbsMap = <String, double>{
      for (int i = 0; i < _kCrops.length; i++) _kCrops[i]: cropProbs[i],
    };

    return InferenceResult(
      crop: KrishokModel.fromCrop(crop),
      cropConfidence: cropProbs[cropIdx],
      cropProbs: cropProbsMap,
      diseases: diseases,
    );
  }

  Future<img.Image> _loadImage(File f) async {
    if (!await f.exists()) {
      throw const MLServiceException('Image not found.', 'FILE_NOT_FOUND');
    }
    final bytes = await f.readAsBytes();
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw const MLServiceException('Failed to decode image.', 'DECODE_ERROR');
    }
    return decoded;
  }

  /// NHWC float32 with ImageNet normalization.
  List<List<List<List<double>>>> _imageToTensor(img.Image image) {
    final resized = img.copyResize(
      image,
      width: _inputW,
      height: _inputH,
      interpolation: img.Interpolation.linear,
    );
    return [
      List.generate(_inputH, (y) {
        return List.generate(_inputW, (x) {
          final p = resized.getPixel(x, y);
          return [
            (p.r / 255.0 - _kMean[0]) / _kStd[0],
            (p.g / 255.0 - _kMean[1]) / _kStd[1],
            (p.b / 255.0 - _kMean[2]) / _kStd[2],
          ];
        });
      }),
    ];
  }

  List<double> _flatten1(List raw) {
    // Expect [1, N] — peel batch dim.
    final inner = raw[0] as List;
    return inner.cast<num>().map((v) => v.toDouble()).toList();
  }

  List<double> _softmax(List<double> logits) {
    final m = logits.reduce(math.max);
    final exps = logits.map((x) => math.exp(x - m)).toList();
    final s = exps.reduce((a, b) => a + b);
    return exps.map((e) => e / s).toList();
  }

  /// Convert model labels like `Potato_Early_blight` → `Potato___Early_blight`
  /// so the UI's DiseaseLabels lookup map (triple-underscore keyed) keeps working.
  List<PredictionResult> _buildResults(String crop, List<double> probs) {
    final names = _diseasesPerCrop[crop]!;
    final indexed = <({int idx, double p})>[
      for (int i = 0; i < probs.length; i++) (idx: i, p: probs[i]),
    ]..sort((a, b) => b.p.compareTo(a.p));

    final prefix = KrishokModel.fromCrop(crop).labelPrefix;
    bool first = true;
    return indexed.take(math.min(3, indexed.length)).map((e) {
      var raw = e.idx < names.length ? names[e.idx] : 'Class ${e.idx}';
      if (raw.startsWith('${prefix}_') && !raw.startsWith('${prefix}___')) {
        raw = '${prefix}___${raw.substring(prefix.length + 1)}';
      }
      final r = PredictionResult(
        label: raw,
        confidence: e.p,
        isTopResult: first,
      );
      first = false;
      return r;
    }).toList();
  }

  dynamic _zerosFloat(List<int> shape) {
    if (shape.length == 1) return List<double>.filled(shape[0], 0.0);
    return List.generate(shape[0], (_) => _zerosFloat(shape.sublist(1)));
  }

  void _close() {
    _interpreter?.close();
    _interpreter = null;
    _loadedPrecision = null;
    _idxCrop = -1;
    _idxDisease.clear();
    _diseasesPerCrop = {};
  }

  void dispose() => _close();
}

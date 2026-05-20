import 'dart:convert';
import 'package:flutter/services.dart';
import 'package:google_generative_ai/google_generative_ai.dart';
import 'package:shared_preferences/shared_preferences.dart';

class GeminiService {
  static const _apiKeyPref = 'gemini_api_key';
  static const _hardcodedApiKey =
      'AIzaSyANChs5UJnHFrMCp_QXkkUkKSGOYArUMIE';
  static const _model = 'gemini-3-flash-preview';

  List<Map<String, dynamic>>? _kb;

  // ── API Key ──────────────────────────────────────────────────────────────────

  Future<String> getApiKey() async {
    final prefs = await SharedPreferences.getInstance();
    final saved = prefs.getString(_apiKeyPref) ?? '';
    if (saved.isNotEmpty) return saved;
    if (_hardcodedApiKey.isNotEmpty &&
        _hardcodedApiKey != 'YOUR_GEMINI_API_KEY_HERE') {
      return _hardcodedApiKey;
    }
    return '';
  }

  Future<void> saveApiKey(String key) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_apiKeyPref, key.trim());
  }

  // ── Knowledge Base ───────────────────────────────────────────────────────────

  Future<List<Map<String, dynamic>>?> _loadKb() async {
    if (_kb != null) return _kb;
    try {
      final raw =
          await rootBundle.loadString('assets/knowledge/agri_knowledge.json');
      _kb = (jsonDecode(raw) as List).cast<Map<String, dynamic>>();
      return _kb;
    } catch (_) {
      return null;
    }
  }

  static String labelToKbId(String label) {
    final parts = label.split('___');
    return 'disease_${parts.map((p) => p.toLowerCase()).join('_')}';
  }

  String _diseaseText(String label, List<Map<String, dynamic>> kb) {
    final id = labelToKbId(label);
    final entry = kb.firstWhere(
      (e) => e['id'] == id,
      orElse: () => {},
    );
    return (entry['text'] as String?) ?? '';
  }

  String _rulesText(List<Map<String, dynamic>> kb) {
    final ids = ['npk_irrigation_rules', 'spray_timing_rules'];
    return ids
        .map((id) {
          final e = kb.firstWhere((e) => e['id'] == id, orElse: () => {});
          return (e['text'] as String?) ?? '';
        })
        .where((t) => t.isNotEmpty)
        .join('\n\n');
  }

  String _langInstruction(String language) =>
      language == 'en' ? 'Answer in English.' : 'উত্তর বাংলায় দাও।';

  // ── Disease Insight ──────────────────────────────────────────────────────────

  Future<String> getRecommendation({
    required String diseaseLabel,
    required double confidence,
    required int npkN,
    required int npkP,
    required int npkK,
    required double soilMoisture,
    required double airTemp,
    required double airHumidity,
    String weatherSummary = '',
    String language = 'bn',
  }) async {
    final apiKey = await getApiKey();
    if (apiKey.isEmpty) {
      return language == 'en'
          ? '⚠️ API Key not set. Go to Settings and enter your Gemini API Key.'
          : '⚠️ API Key সেট করা নেই। Settings এ গিয়ে Gemini API Key দিন।';
    }

    final kb = await _loadKb();
    final diseaseCtx = kb != null ? _diseaseText(diseaseLabel, kb) : '';
    final rulesCtx = kb != null ? _rulesText(kb) : '';

    String npkLabel(int v) => v < 25 ? 'Low' : v < 70 ? 'Normal' : 'High';
    final hasSensor = airTemp > 0 || airHumidity > 0 || soilMoisture > 0;

    final sensorBlock = hasSensor
        ? '''Sensor data:
N: $npkN mg/kg (${npkLabel(npkN)}), P: $npkP mg/kg (${npkLabel(npkP)}), K: $npkK mg/kg (${npkLabel(npkK)})
Soil moisture: ${soilMoisture.toStringAsFixed(1)}%, Temperature: ${airTemp.toStringAsFixed(1)}°C, Air humidity: ${airHumidity.toStringAsFixed(1)}%${weatherSummary.isNotEmpty ? '\nWeather: $weatherSummary' : ''}'''
        : 'No sensor data available.';

    final prompt = '''Disease: $diseaseLabel (Confidence: ${(confidence * 100).toStringAsFixed(1)}%)
$sensorBlock

${diseaseCtx.isNotEmpty ? '--- Disease Knowledge Base ---\n$diseaseCtx' : ''}
${rulesCtx.isNotEmpty ? '--- Agronomic Rules ---\n$rulesCtx' : ''}

${_langInstruction(language)}
Based on the above, give a concise plain-text advisory with exactly these five sections:
1. Disease overview: two sentences describing the disease and its spread.
2. Pesticide: specific product name and correct dosage.
3. Fertilizer/NPK: recommendation based on current nutrient levels.
4. Irrigation: advice based on current soil moisture reading.
5. Warning: one important precaution the farmer must follow.

Write in plain text only. No emojis, icons, bullet symbols, or markdown formatting.
''';

    return _generate(apiKey, prompt);
  }

  // ── Dashboard Sensor Suggestion ──────────────────────────────────────────────

  Future<String> getSensorRecommendation({
    required int npkN,
    required int npkP,
    required int npkK,
    required double soilMoisture,
    required double airTemp,
    required double airHumidity,
    String weatherSummary = '',
    String language = 'bn',
  }) async {
    final apiKey = await getApiKey();
    if (apiKey.isEmpty) {
      return language == 'en' ? '⚠️ API Key not set.' : '⚠️ API Key সেট করা নেই।';
    }

    final kb = await _loadKb();
    final rulesCtx = kb != null ? _rulesText(kb) : '';
    String s(int v) => v < 25 ? 'Low' : v < 70 ? 'Normal' : 'High';

    final prompt = '''Field data: N=$npkN (${s(npkN)}), P=$npkP (${s(npkP)}), K=$npkK (${s(npkK)})
Soil moisture: ${soilMoisture.toStringAsFixed(0)}%, Temperature: ${airTemp.toStringAsFixed(0)}°C, Air humidity: ${airHumidity.toStringAsFixed(0)}%
${weatherSummary.isNotEmpty ? 'Weather: $weatherSummary' : ''}
${rulesCtx.isNotEmpty ? '\n--- Agronomic Rules ---\n$rulesCtx' : ''}

${_langInstruction(language)}
Give 3 to 4 concise field management tips based on this data. Use a numbered list. No emojis, icons, or symbols.
''';

    return _generate(apiKey, prompt);
  }

  // ── Chat ─────────────────────────────────────────────────────────────────────

  Future<String> chat({
    required String userMessage,
    String context = '',
    String language = 'bn',
  }) async {
    final apiKey = await getApiKey();
    if (apiKey.isEmpty) {
      return language == 'en'
          ? '⚠️ API Key not set. Go to Settings and enter your Gemini API Key.'
          : '⚠️ API Key নেই। Settings এ গিয়ে Gemini API Key দিন।';
    }

    final kb = await _loadKb();
    final diseaseIndex = kb != null
        ? kb
            .where((e) => (e['type'] as String?) == 'disease')
            .map((e) => e['text'] as String? ?? '')
            .where((t) => t.isNotEmpty)
            .join('\n---\n')
        : '';

    final prompt = '''You are Krishok AI, a crop disease and soil health assistant for Bangladeshi farmers.
Be direct, specific, and practical. Keep answers concise. No greetings or filler text. No emojis, icons, or symbols. Use plain numbered lists when listing multiple items.
Base your advice on the provided field data and knowledge base.
${_langInstruction(language)}

${context.isNotEmpty ? '--- Field Context ---\n$context' : ''}
${diseaseIndex.isNotEmpty ? '--- Knowledge Base ---\n$diseaseIndex' : ''}

User: $userMessage
Answer:''';

    return _generate(apiKey, prompt);
  }

  // ── Shared Generate ──────────────────────────────────────────────────────────

  Future<String> _generate(String apiKey, String prompt) async {
    try {
      final model = GenerativeModel(model: _model, apiKey: apiKey);
      final response = await model.generateContent([Content.text(prompt)]);
      return response.text ?? 'No response received.';
    } on InvalidApiKey {
      return '❌ Invalid API Key. Please update it in Settings.';
    } catch (e) {
      return '❌ Gemini connection failed: $e';
    }
  }
}

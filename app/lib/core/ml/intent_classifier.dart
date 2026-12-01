import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

class IntentPrediction {
  const IntentPrediction(this.label, this.confidence);

  /// ask_documents | summarize | chit_chat
  final String label;
  final double confidence;

  String get displayName => switch (label) {
    'ask_documents' => 'Question about docs',
    'summarize' => 'Summary request',
    _ => 'Small talk',
  };
}

/// Word-level tokenizer. MUST match `tokenize`/`encode` in
/// backend/ml/train_intent_classifier.py.
class IntentTokenizer {
  IntentTokenizer({required this.vocab, required this.maxLen});

  static const pad = 0;
  static const oov = 1;
  static final _token = RegExp(r'[a-z0-9]+');

  final Map<String, int> vocab;
  final int maxLen;

  List<int> encode(String text) {
    final ids = _token
        .allMatches(text.toLowerCase())
        .map((m) => vocab[m.group(0)] ?? oov)
        .take(maxLen)
        .toList();
    return [...ids, ...List.filled(maxLen - ids.length, pad)];
  }
}

/// On-device intent classifier running a TensorFlow Lite model.
///
/// Used to (1) send a routing hint so the backend LangGraph router can skip
/// an LLM call and (2) show live intent feedback while typing.
class IntentClassifier {
  IntentClassifier._(this._interpreter, this._tokenizer, this._labels);

  static const modelAsset = 'assets/models/intent_classifier.tflite';
  static const vocabAsset = 'assets/models/intent_vocab.json';

  final Interpreter _interpreter;
  final IntentTokenizer _tokenizer;
  final List<String> _labels;

  /// Why the last [load] failed, shown in Settings.
  static String? lastError;

  /// Returns null if the model is missing or the TFLite runtime failed to start.
  static Future<IntentClassifier?> load() async {
    try {
      final meta = jsonDecode(
        await rootBundle.loadString(vocabAsset),
      ) as Map<String, dynamic>;
      final interpreter = await Interpreter.fromAsset(
        modelAsset,
        options: InterpreterOptions()..threads = 2,
      );
      return IntentClassifier._(
        interpreter,
        IntentTokenizer(
          vocab: (meta['vocab'] as Map<String, dynamic>).map(
            (k, v) => MapEntry(k, v as int),
          ),
          maxLen: meta['max_len'] as int,
        ),
        (meta['labels'] as List).cast<String>(),
      );
    } catch (e) {
      lastError = '$e';
      debugPrint('IntentClassifier: failed to load: $e');
      return null;
    }
  }

  IntentPrediction predict(String text) {
    final input = [_tokenizer.encode(text)];
    final output = [List<double>.filled(_labels.length, 0)];
    _interpreter.run(input, output);
    final probs = output.first;
    var best = 0;
    for (var i = 1; i < probs.length; i++) {
      if (probs[i] > probs[best]) best = i;
    }
    return IntentPrediction(_labels[best], probs[best]);
  }

  void dispose() => _interpreter.close();
}

import 'package:google_mlkit_language_id/google_mlkit_language_id.dart';
import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';

class OcrResult {
  const OcrResult({
    required this.text,
    required this.language,
    required this.blocks,
  });
  final String text;

  /// BCP-47 code from ML Kit language identification, or null if undetermined.
  final String? language;
  final int blocks;
}

/// On-device document capture with Google ML Kit:
/// text recognition (OCR) + language identification. Nothing leaves the
/// device until the user reviews the text and chooses to index it.
class OcrService {
  final _recognizer = TextRecognizer(script: TextRecognitionScript.latin);
  final _languageId = LanguageIdentifier(confidenceThreshold: 0.5);

  Future<OcrResult> recognise(String imagePath) async {
    final result = await _recognizer.processImage(
      InputImage.fromFilePath(imagePath),
    );
    // Keep block structure as paragraphs so the backend splitter can use it.
    final text = result.blocks
        .map((b) => b.text.trim())
        .where((t) => t.isNotEmpty)
        .join('\n\n');
    String? language;
    if (text.length > 20) {
      final code = await _languageId.identifyLanguage(text);
      language = code == 'und' ? null : code;
    }
    return OcrResult(
      text: text,
      language: language,
      blocks: result.blocks.length,
    );
  }

  Future<void> dispose() async {
    await _recognizer.close();
    await _languageId.close();
  }
}

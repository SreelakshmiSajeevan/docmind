import 'package:firebase_ai/firebase_ai.dart';

/// Gemini called directly from the app through Firebase AI Logic.
///
/// Used for "Direct Gemini" mode and as an offline fallback when the RAG
/// backend is unreachable. These answers are NOT grounded in the user's
/// documents, and the UI labels them that way.
class FirebaseAiService {
  FirebaseAiService({String model = 'gemini-2.5-flash'})
      : _model = FirebaseAI.googleAI().generativeModel(
          model: model,
          systemInstruction: Content.system(
            'You are DocMind, a concise, friendly assistant in a document Q&A app. '
            'You cannot see the user\'s documents in this mode; say so if they ask about them.',
          ),
          generationConfig: GenerationConfig(temperature: 0.4),
        );

  final GenerativeModel _model;

  /// [history] alternates user/model turns as (isUser, text).
  Stream<String> stream(List<(bool, String)> history, String message) async* {
    final chat = _model.startChat(
      history: [
        for (final (isUser, text) in history)
          isUser ? Content.text(text) : Content.model([TextPart(text)]),
      ],
    );
    await for (final chunk in chat.sendMessageStream(Content.text(message))) {
      final text = chunk.text;
      if (text != null && text.isNotEmpty) yield text;
    }
  }
}

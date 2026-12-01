import 'dart:io';

/// Where answers come from.
/// * openai / gemini: backend LangGraph RAG pipeline using that LLM
/// * firebase: Gemini called directly from the app via Firebase AI Logic (no RAG)
enum AnswerProvider { openai, gemini, firebase }

class AppSettings {
  const AppSettings({
    required this.baseUrl,
    this.provider = AnswerProvider.openai,
    this.onDeviceIntent = true,
    this.firebaseFallback = true,
  });

  final String baseUrl;
  final AnswerProvider provider;

  /// Run the TFLite intent model before each message and send it as a routing hint.
  final bool onDeviceIntent;

  /// When the backend is unreachable, answer with Gemini via Firebase AI Logic.
  final bool firebaseFallback;

  /// Android emulators reach the host machine at 10.0.2.2.
  static String get defaultBaseUrl =>
      Platform.isAndroid ? 'http://10.0.2.2:8100' : 'http://localhost:8100';

  AppSettings copyWith({String? baseUrl, AnswerProvider? provider, bool? onDeviceIntent, bool? firebaseFallback}) =>
      AppSettings(
        baseUrl: baseUrl ?? this.baseUrl,
        provider: provider ?? this.provider,
        onDeviceIntent: onDeviceIntent ?? this.onDeviceIntent,
        firebaseFallback: firebaseFallback ?? this.firebaseFallback,
      );
}

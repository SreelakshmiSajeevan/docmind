import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'ai/firebase_ai_service.dart';
import 'config/app_settings.dart';
import 'ml/intent_classifier.dart';
import 'ml/ocr_service.dart';
import 'network/api_client.dart';

final sharedPreferencesProvider = Provider<SharedPreferences>(
  (ref) => throw UnimplementedError(),
);
final firebaseReadyProvider = Provider<bool>((ref) => false);

class SettingsController extends Notifier<AppSettings> {
  static const _kUrl = 'base_url',
      _kProvider = 'provider',
      _kIntent = 'on_device_intent',
      _kFallback = 'fb_fallback';

  SharedPreferences get _prefs => ref.read(sharedPreferencesProvider);

  @override
  AppSettings build() {
    final p = ref.watch(sharedPreferencesProvider);
    return AppSettings(
      baseUrl: p.getString(_kUrl) ?? AppSettings.defaultBaseUrl,
      provider:
          AnswerProvider.values.asNameMap()[p.getString(_kProvider)] ??
          AnswerProvider.openai,
      onDeviceIntent: p.getBool(_kIntent) ?? true,
      firebaseFallback: p.getBool(_kFallback) ?? true,
    );
  }

  void setBaseUrl(String url) {
    final clean = url.trim().replaceAll(RegExp(r'/+$'), '');
    _prefs.setString(_kUrl, clean);
    state = state.copyWith(baseUrl: clean);
  }

  void setProvider(AnswerProvider p) {
    _prefs.setString(_kProvider, p.name);
    state = state.copyWith(provider: p);
  }

  void setOnDeviceIntent(bool v) {
    _prefs.setBool(_kIntent, v);
    state = state.copyWith(onDeviceIntent: v);
  }

  void setFirebaseFallback(bool v) {
    _prefs.setBool(_kFallback, v);
    state = state.copyWith(firebaseFallback: v);
  }
}

final settingsProvider = NotifierProvider<SettingsController, AppSettings>(
  SettingsController.new,
);

final apiProvider = Provider<DocMindApi>(
  (ref) => DocMindApi(ref.watch(settingsProvider.select((s) => s.baseUrl))),
);

final healthProvider = FutureProvider<Map<String, dynamic>>(
  (ref) => ref.watch(apiProvider).health(),
  retry: (_, _) => null,
);

final intentClassifierProvider = FutureProvider<IntentClassifier?>((ref) async {
  final classifier = await IntentClassifier.load();
  ref.onDispose(() => classifier?.dispose());
  return classifier;
});

final ocrServiceProvider = Provider<OcrService>((ref) {
  final service = OcrService();
  ref.onDispose(service.dispose);
  return service;
});

final firebaseAiProvider = Provider<FirebaseAiService?>(
  (ref) => ref.watch(firebaseReadyProvider) ? FirebaseAiService() : null,
);

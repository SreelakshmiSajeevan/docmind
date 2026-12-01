import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/ml/intent_classifier.dart';
import '../../core/providers.dart';
import '../documents/documents_controller.dart';

class SettingsScreen extends ConsumerStatefulWidget {
  const SettingsScreen({super.key});

  @override
  ConsumerState<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends ConsumerState<SettingsScreen> {
  late final _url = TextEditingController(
    text: ref.read(settingsProvider).baseUrl,
  );

  @override
  void dispose() {
    _url.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final settings = ref.watch(settingsProvider);
    final health = ref.watch(healthProvider);
    final classifier = ref.watch(intentClassifierProvider);
    final firebaseReady = ref.watch(firebaseReadyProvider);

    return Scaffold(
      appBar: AppBar(title: const Text('Settings')),
      body: ListView(
        padding: const EdgeInsets.symmetric(vertical: 8),
        children: [
          const _Header('Backend (FastAPI · LangChain · LangGraph)'),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
            child: TextField(
              controller: _url,
              keyboardType: TextInputType.url,
              decoration: InputDecoration(
                labelText: 'API base URL',
                border: const OutlineInputBorder(),
                suffixIcon: IconButton(
                  icon: const Icon(Icons.check),
                  onPressed: () {
                    ref.read(settingsProvider.notifier).setBaseUrl(_url.text);
                    ref.invalidate(documentsProvider);
                    FocusScope.of(context).unfocus();
                  },
                ),
              ),
            ),
          ),
          health.when(
            loading: () => const ListTile(
              leading: CircularProgressIndicator(),
              title: Text('Checking…'),
            ),
            error: (e, _) => ListTile(
              leading: const Icon(Icons.error_outline, color: Colors.red),
              title: const Text('Backend unreachable'),
              subtitle: Text('$e'),
              trailing: IconButton(
                icon: const Icon(Icons.refresh),
                onPressed: () => ref.invalidate(healthProvider),
              ),
            ),
            data: (h) => h['config_error'] != null
                ? ListTile(
                    leading: const Icon(
                      Icons.key_off_outlined,
                      color: Colors.orange,
                    ),
                    title: const Text('Backend running, API key missing'),
                    subtitle: Text('${h['config_error']}'),
                    trailing: IconButton(
                      icon: const Icon(Icons.refresh),
                      onPressed: () => ref.invalidate(healthProvider),
                    ),
                  )
                : ListTile(
                    leading: const Icon(
                      Icons.check_circle_outline,
                      color: Colors.green,
                    ),
                    title: Text(
                      'Connected: ${h['documents']} documents, ${h['chunks']} chunks',
                    ),
                    subtitle: Text(
                      'LLMs: ${(h['chat_providers'] as List).join(', ')} · embeddings: ${h['embedding_provider']}',
                    ),
                    trailing: IconButton(
                      icon: const Icon(Icons.refresh),
                      onPressed: () => ref.invalidate(healthProvider),
                    ),
                  ),
          ),
          const _Header('On-device ML'),
          SwitchListTile(
            title: const Text('TFLite intent routing'),
            subtitle: Text(
              classifier.when(
                data: (c) => c == null
                    ? 'Model failed to load: ${IntentClassifier.lastError ?? 'unknown error'}'
                    : 'Classifies each message on device and sends a routing hint to LangGraph',
                loading: () => 'Loading model…',
                error: (e, _) => '$e',
              ),
            ),
            value: settings.onDeviceIntent,
            onChanged: classifier.value == null
                ? null
                : ref.read(settingsProvider.notifier).setOnDeviceIntent,
          ),
          const ListTile(
            leading: Icon(Icons.document_scanner_outlined),
            title: Text('ML Kit text recognition + language ID'),
            subtitle: Text(
              'Used when scanning documents; runs fully on device',
            ),
          ),
          const _Header('Firebase AI Logic'),
          ListTile(
            leading: Icon(
              firebaseReady
                  ? Icons.local_fire_department
                  : Icons.local_fire_department_outlined,
              color: firebaseReady ? Colors.orange : null,
            ),
            title: Text(
              firebaseReady
                  ? 'Gemini via Firebase is ready'
                  : 'Firebase not configured',
            ),
            subtitle: Text(
              firebaseReady
                  ? 'Pick "Gemini direct" in the chat menu, or use it as an offline fallback'
                  : 'Run `flutterfire configure` and enable Firebase AI Logic in the console',
            ),
          ),
          SwitchListTile(
            title: const Text('Fallback when backend is offline'),
            value: settings.firebaseFallback && firebaseReady,
            onChanged: firebaseReady
                ? ref.read(settingsProvider.notifier).setFirebaseFallback
                : null,
          ),
        ],
      ),
    );
  }
}

class _Header extends StatelessWidget {
  const _Header(this.text);
  final String text;

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.fromLTRB(16, 20, 16, 4),
    child: Text(
      text,
      style: Theme.of(context).textTheme.titleSmall
          ?.copyWith(color: Theme.of(context).colorScheme.primary),
    ),
  );
}

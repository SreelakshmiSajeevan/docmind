import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/config/app_settings.dart';
import '../../core/ml/intent_classifier.dart';
import '../../core/providers.dart';
import '../documents/documents_controller.dart';
import 'chat_controller.dart';
import 'chat_models.dart';

class ChatScreen extends ConsumerStatefulWidget {
  const ChatScreen({super.key});

  @override
  ConsumerState<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends ConsumerState<ChatScreen> {
  final _input = TextEditingController();
  final _scroll = ScrollController();
  IntentPrediction? _liveIntent;

  @override
  void dispose() {
    _input.dispose();
    _scroll.dispose();
    super.dispose();
  }

  void _send([String? text]) {
    final value = text ?? _input.text;
    if (value.trim().isEmpty) return;
    ref.read(chatProvider.notifier).send(value);
    _input.clear();
    setState(() => _liveIntent = null);
  }

  void _scrollToEnd() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) {
        _scroll.animateTo(
          _scroll.position.maxScrollExtent,
          duration: const Duration(milliseconds: 200),
          curve: Curves.easeOut,
        );
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final chat = ref.watch(chatProvider);
    final settings = ref.watch(settingsProvider);
    final selected = ref.watch(selectedDocsProvider);
    ref.watch(intentClassifierProvider); // load the TFLite model early
    ref.listen(chatProvider, (_, _) => _scrollToEnd());

    return Scaffold(
      appBar: AppBar(
        title: const Text('DocMind'),
        actions: [
          _ProviderMenu(current: settings.provider),
          IconButton(
            tooltip: 'New conversation',
            icon: const Icon(Icons.add_comment_outlined),
            onPressed: ref.read(chatProvider.notifier).newConversation,
          ),
        ],
      ),
      body: Column(
        children: [
          if (selected.isNotEmpty &&
              settings.provider != AnswerProvider.firebase)
            MaterialBanner(
              content: Text(
                'Searching ${selected.length} selected document(s)',
              ),
              leading: const Icon(Icons.filter_alt_outlined),
              actions: [
                TextButton(
                  onPressed: ref.read(selectedDocsProvider.notifier).clear,
                  child: const Text('Search all'),
                ),
              ],
            ),
          Expanded(
            child: chat.messages.isEmpty
                ? _EmptyState(onSuggestion: _send)
                : ListView.builder(
                    controller: _scroll,
                    padding: const EdgeInsets.all(12),
                    itemCount: chat.messages.length,
                    itemBuilder: (_, i) => _Bubble(message: chat.messages[i]),
                  ),
          ),
          if (_liveIntent != null)
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16),
              child: Align(
                alignment: Alignment.centerLeft,
                child: Text(
                  'On-device intent: ${_liveIntent!.displayName} (${(_liveIntent!.confidence * 100).round()}%)',
                  style: Theme.of(context).textTheme.labelSmall,
                ),
              ),
            ),
          SafeArea(
            top: false,
            child: Padding(
              padding: const EdgeInsets.fromLTRB(12, 6, 12, 10),
              child: Row(
                children: [
                  Expanded(
                    child: TextField(
                      controller: _input,
                      minLines: 1,
                      maxLines: 5,
                      textInputAction: TextInputAction.send,
                      onSubmitted: (_) => _send(),
                      onChanged: (t) => setState(
                        () => _liveIntent = ref
                            .read(chatProvider.notifier)
                            .predictIntent(t),
                      ),
                      decoration: const InputDecoration(
                        hintText: 'Ask about your documents…',
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.all(Radius.circular(24)),
                        ),
                        contentPadding: EdgeInsets.symmetric(
                          horizontal: 16,
                          vertical: 10,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  IconButton.filled(
                    onPressed: chat.isStreaming ? null : _send,
                    icon: const Icon(Icons.arrow_upward),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _ProviderMenu extends ConsumerWidget {
  const _ProviderMenu({required this.current});
  final AnswerProvider current;

  static const labels = {
    AnswerProvider.openai: 'OpenAI · RAG',
    AnswerProvider.gemini: 'Gemini · RAG',
    AnswerProvider.firebase: 'Gemini direct (Firebase)',
  };

  @override
  Widget build(BuildContext context, WidgetRef ref) =>
      PopupMenuButton<AnswerProvider>(
        tooltip: 'Model',
        initialValue: current,
        onSelected: ref.read(settingsProvider.notifier).setProvider,
        itemBuilder: (_) => [
          for (final p in AnswerProvider.values)
            PopupMenuItem(value: p, child: Text(labels[p]!)),
        ],
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 8),
          child: Chip(
            label: Text(labels[current]!),
            avatar: const Icon(Icons.auto_awesome, size: 16),
          ),
        ),
      );
}

class _Bubble extends StatelessWidget {
  const _Bubble({required this.message});
  final ChatMessage message;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final isUser = message.role == Role.user;
    final text = Theme.of(context).textTheme;

    return Align(
      alignment: isUser ? Alignment.centerRight : Alignment.centerLeft,
      child: Container(
        constraints: BoxConstraints(
          maxWidth: MediaQuery.sizeOf(context).width * 0.86,
        ),
        margin: const EdgeInsets.symmetric(vertical: 6),
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: isUser ? scheme.primaryContainer : scheme.surfaceContainerHigh,
          borderRadius: BorderRadius.circular(16),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            if (!isUser && message.route != null)
              _RouteTag(route: message.route!, source: message.routeSource),
            if (message.note != null)
              Padding(
                padding: const EdgeInsets.only(bottom: 6),
                child: Text(
                  message.note!,
                  style: text.labelSmall?.copyWith(color: scheme.tertiary),
                ),
              ),
            if (message.text.isNotEmpty) SelectableText(message.text),
            if (message.streaming && message.text.isEmpty)
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  const SizedBox(
                    width: 14,
                    height: 14,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    message.step?.isNotEmpty == true
                        ? message.step!
                        : 'Thinking…',
                    style: text.bodySmall,
                  ),
                ],
              ),
            if (message.error != null)
              Text(
                message.error!,
                style: text.bodySmall?.copyWith(color: scheme.error),
              ),
            if (message.citations.isNotEmpty) ...[
              const SizedBox(height: 8),
              Wrap(
                spacing: 6,
                runSpacing: 6,
                children: [
                  for (final c in message.citations)
                    ActionChip(
                      avatar: CircleAvatar(
                        child: Text(
                          '${c.n}',
                          style: const TextStyle(fontSize: 11),
                        ),
                      ),
                      label: Text(c.label, overflow: TextOverflow.ellipsis),
                      onPressed: () => _showCitation(context, c),
                    ),
                ],
              ),
            ],
          ],
        ),
      ),
    );
  }

  void _showCitation(BuildContext context, Citation c) =>
      showModalBottomSheet<void>(
        context: context,
        builder: (_) => Padding(
          padding: const EdgeInsets.all(20),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                '[${c.n}] ${c.label}',
                style: Theme.of(context).textTheme.titleMedium,
              ),
              const SizedBox(height: 12),
              SelectableText('“${c.snippet}…”'),
              const SizedBox(height: 12),
            ],
          ),
        ),
      );
}

class _RouteTag extends StatelessWidget {
  const _RouteTag({required this.route, this.source});
  final String route;
  final String? source;

  @override
  Widget build(BuildContext context) {
    final (label, icon) = switch (route) {
      'rag' => ('Answered from documents', Icons.menu_book_outlined),
      'summarize' => ('Document summary', Icons.summarize_outlined),
      'firebase' => (
        'Gemini via Firebase AI Logic',
        Icons.local_fire_department_outlined,
      ),
      _ => ('General chat', Icons.chat_outlined),
    };
    final via = switch (source) {
      'on_device' => ' · routed on-device (TFLite)',
      'llm' => ' · routed by LLM',
      _ => '',
    };
    return Padding(
      padding: const EdgeInsets.only(bottom: 6),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 14, color: Theme.of(context).colorScheme.primary),
          const SizedBox(width: 4),
          Flexible(
            child: Text(
              '$label$via',
              style: Theme.of(context).textTheme.labelSmall,
            ),
          ),
        ],
      ),
    );
  }
}

class _EmptyState extends StatelessWidget {
  const _EmptyState({required this.onSuggestion});
  final void Function(String) onSuggestion;

  static const suggestions = [
    'Summarize my documents',
    'What is the refund policy?',
    'List all deadlines and dates',
  ];

  @override
  Widget build(BuildContext context) => Center(
    // Scrollable so the suggestions don't overflow when the keyboard is open.
    child: SingleChildScrollView(
      padding: const EdgeInsets.all(32),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(
            Icons.auto_awesome,
            size: 48,
            color: Theme.of(context).colorScheme.primary,
          ),
          const SizedBox(height: 12),
          Text(
            'Ask your documents',
            style: Theme.of(context).textTheme.titleLarge,
          ),
          const SizedBox(height: 8),
          const Text(
            'Answers are grounded in your files, with citations.',
            textAlign: TextAlign.center,
          ),
          const SizedBox(height: 20),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            alignment: WrapAlignment.center,
            children: [
              for (final s in suggestions)
                ActionChip(label: Text(s), onPressed: () => onSuggestion(s)),
            ],
          ),
        ],
      ),
    ),
  );
}

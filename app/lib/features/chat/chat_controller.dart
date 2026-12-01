import 'dart:async';
import 'dart:io';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:http/http.dart' as http;
import 'package:uuid/uuid.dart';

import '../../core/config/app_settings.dart';
import '../../core/ml/intent_classifier.dart';
import '../../core/providers.dart';
import '../documents/documents_controller.dart';
import 'chat_models.dart';

const _stepLabels = {
  'route': 'Routing…',
  'rewrite': 'Understanding follow-up…',
  'retrieve': 'Searching documents (vector + keyword)…',
  'grade': 'Checking relevance…',
  'expand_query': 'Nothing relevant, rephrasing search…',
  'summarize_map': 'Reading document sections…',
};

class ChatController extends Notifier<ChatState> {
  StreamSubscription<Map<String, dynamic>>? _sub;

  @override
  ChatState build() {
    ref.onDispose(() => _sub?.cancel());
    return ChatState(threadId: const Uuid().v4());
  }

  void newConversation() {
    _sub?.cancel();
    state = ChatState(threadId: const Uuid().v4());
  }

  IntentPrediction? predictIntent(String text) {
    if (!ref.read(settingsProvider).onDeviceIntent || text.trim().isEmpty) {
      return null;
    }
    return ref.read(intentClassifierProvider).value?.predict(text);
  }

  Future<void> send(String text) async {
    final message = text.trim();
    if (message.isEmpty || state.isStreaming) return;

    final history = state.messages;
    state = ChatState(
      threadId: state.threadId,
      messages: [
        ...history,
        ChatMessage(role: Role.user, text: message),
        const ChatMessage(
          role: Role.assistant,
          text: '',
          streaming: true,
          step: 'Thinking…',
        ),
      ],
    );

    final settings = ref.read(settingsProvider);
    if (settings.provider == AnswerProvider.firebase) {
      return _answerWithFirebase(history, message, note: null);
    }

    final intent = predictIntent(message);
    try {
      final stream = ref
          .read(apiProvider)
          .streamChat(
            message: message,
            threadId: state.threadId,
            provider: settings.provider.name,
            docIds: ref.read(selectedDocsProvider).toList(),
            intent: intent,
          );
      await for (final event in stream) {
        _onEvent(event);
      }
      _patch((m) => m.copyWith(streaming: false));
    } on Object catch (e) {
      final offline =
          e is SocketException ||
          e is http.ClientException ||
          e is TimeoutException;
      if (offline &&
          settings.firebaseFallback &&
          ref.read(firebaseAiProvider) != null) {
        return _answerWithFirebase(
          history,
          message,
          note: 'Backend offline: answered by Gemini via Firebase AI Logic, without your documents.',
        );
      }
      _patch(
        (m) => m.copyWith(
          streaming: false,
          error: offline ? 'Cannot reach the DocMind backend.' : '$e',
        ),
      );
    }
  }

  void _onEvent(Map<String, dynamic> e) {
    switch (e['type']) {
      case 'route':
        _patch(
          (m) => m.copyWith(
            route: e['route'] as String?,
            routeSource: e['source'] as String?,
          ),
        );
      case 'step':
        final label = _stepLabels[e['node']];
        if (label != null) _patch((m) => m.copyWith(step: label));
      case 'token':
        _patch(
          (m) => m.copyWith(text: m.text + (e['text'] as String), step: ''),
        );
      case 'citations':
        final list = (e['citations'] as List)
            .map((c) => Citation.fromJson(c as Map<String, dynamic>))
            .toList();
        _patch((m) => m.copyWith(citations: list));
      case 'error':
        _patch(
          (m) => m.copyWith(error: e['message'] as String?, streaming: false),
        );
    }
  }

  Future<void> _answerWithFirebase(
    List<ChatMessage> history,
    String message, {
    String? note,
  }) async {
    final ai = ref.read(firebaseAiProvider);
    if (ai == null) {
      _patch(
        (m) => m.copyWith(
          streaming: false,
          error: 'Firebase is not configured. Run `flutterfire configure`.',
        ),
      );
      return;
    }
    _patch((m) => m.copyWith(route: 'firebase', note: note, step: ''));
    final turns = [
      for (final m in history)
        if (m.error == null && m.text.isNotEmpty) (m.role == Role.user, m.text),
    ];
    try {
      await for (final chunk in ai.stream(turns, message)) {
        _patch((m) => m.copyWith(text: m.text + chunk));
      }
      _patch((m) => m.copyWith(streaming: false));
    } catch (e) {
      _patch((m) => m.copyWith(streaming: false, error: '$e'));
    }
  }

  void _patch(ChatMessage Function(ChatMessage) update) {
    if (state.messages.isEmpty) return;
    final msgs = [...state.messages];
    msgs[msgs.length - 1] = update(msgs.last);
    state = ChatState(threadId: state.threadId, messages: msgs);
  }
}

final chatProvider = NotifierProvider<ChatController, ChatState>(
  ChatController.new,
);

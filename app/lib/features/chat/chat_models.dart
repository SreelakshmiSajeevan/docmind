class Citation {
  const Citation({required this.n, required this.source, required this.snippet, this.page, this.docId});

  factory Citation.fromJson(Map<String, dynamic> j) => Citation(
        n: j['n'] as int,
        source: j['source'] as String? ?? 'document',
        page: j['page'] as int?,
        docId: j['doc_id'] as String?,
        snippet: j['snippet'] as String? ?? '',
      );

  final int n;
  final String source;
  final int? page;
  final String? docId;
  final String snippet;

  String get label => page == null ? source : '$source · p.$page';
}

enum Role { user, assistant }

class ChatMessage {
  const ChatMessage({
    required this.role,
    required this.text,
    this.route,
    this.routeSource,
    this.step,
    this.citations = const [],
    this.streaming = false,
    this.error,
    this.note,
  });

  final Role role;
  final String text;

  /// rag | summarize | chat | firebase
  final String? route;

  /// on_device | llm | rule
  final String? routeSource;

  /// Current LangGraph node while streaming (retrieve, grade, ...).
  final String? step;
  final List<Citation> citations;
  final bool streaming;
  final String? error;
  final String? note;

  ChatMessage copyWith({
    String? text,
    String? route,
    String? routeSource,
    String? step,
    List<Citation>? citations,
    bool? streaming,
    String? error,
    String? note,
  }) =>
      ChatMessage(
        role: role,
        text: text ?? this.text,
        route: route ?? this.route,
        routeSource: routeSource ?? this.routeSource,
        step: step ?? this.step,
        citations: citations ?? this.citations,
        streaming: streaming ?? this.streaming,
        error: error ?? this.error,
        note: note ?? this.note,
      );
}

class ChatState {
  const ChatState({required this.threadId, this.messages = const []});
  final String threadId;
  final List<ChatMessage> messages;

  bool get isStreaming => messages.isNotEmpty && messages.last.streaming;
}

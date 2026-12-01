import 'dart:convert';

import 'package:docmind/core/network/sse.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('decodes SSE events split across network chunks', () async {
    const raw = 'data: {"type":"route","route":"rag"}\n\n'
        'data: {"type":"token","text":"Hel"}\n\n'
        'data: {"type":"token","text":"lo"}\n\n'
        'data: {"type":"done"}\n\n';
    final bytes = utf8.encode(raw);
    // Split at awkward boundaries to simulate TCP chunking.
    final stream = Stream.fromIterable([bytes.sublist(0, 7), bytes.sublist(7, 50), bytes.sublist(50)]);

    final events = await decodeSse(stream).toList();
    expect(events.map((e) => e['type']), ['route', 'token', 'token', 'done']);
    expect(events.where((e) => e['type'] == 'token').map((e) => e['text']).join(), 'Hello');
  });
}

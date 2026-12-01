import 'dart:convert';

/// Turns a Server-Sent Events byte stream into decoded JSON events.
/// The backend sends one `data: {json}` line per event, separated by blank lines.
Stream<Map<String, dynamic>> decodeSse(Stream<List<int>> bytes) async* {
  final buffer = StringBuffer();
  await for (final line in const LineSplitter().bind(
    utf8.decoder.bind(bytes),
  )) {
    if (line.startsWith('data:')) {
      buffer.write(line.substring(5).trimLeft());
    } else if (line.isEmpty && buffer.isNotEmpty) {
      yield jsonDecode(buffer.toString()) as Map<String, dynamic>;
      buffer.clear();
    }
  }
  if (buffer.isNotEmpty) {
    yield jsonDecode(buffer.toString()) as Map<String, dynamic>;
  }
}

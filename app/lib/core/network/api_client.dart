import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;

import '../../features/documents/document.dart';
import '../ml/intent_classifier.dart';
import 'sse.dart';

class ApiException implements Exception {
  ApiException(this.statusCode, this.message);
  final int statusCode;
  final String message;
  @override
  String toString() => message;
}

/// Thin client for the DocMind FastAPI backend.
class DocMindApi {
  DocMindApi(this.baseUrl, {http.Client? client})
    : _client = client ?? http.Client();

  final String baseUrl;
  final http.Client _client;

  Uri _uri(String path) => Uri.parse('$baseUrl$path');

  Future<Map<String, dynamic>> health() async => _json(
    await _client.get(_uri('/api/health')).timeout(const Duration(seconds: 5)),
  ) as Map<String, dynamic>;

  Future<List<DocumentInfo>> listDocuments() async {
    final data = _json(await _client.get(_uri('/api/documents'))) as List;
    return data
        .map((e) => DocumentInfo.fromJson(e as Map<String, dynamic>))
        .toList();
  }

  Future<DocumentInfo> uploadFile({
    required String filename,
    required Uint8List bytes,
  }) async {
    final req = http.MultipartRequest('POST', _uri('/api/documents'))
      ..files.add(
        http.MultipartFile.fromBytes('file', bytes, filename: filename),
      );
    final res = await http.Response.fromStream(await _client.send(req));
    return DocumentInfo.fromJson(_json(res) as Map<String, dynamic>);
  }

  /// Index text recognised on device (ML Kit OCR).
  Future<DocumentInfo> uploadText({
    required String title,
    required String text,
    String? language,
  }) async {
    final res = await _client.post(
      _uri('/api/documents/text'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'title': title, 'text': text, 'language': language}),
    );
    return DocumentInfo.fromJson(_json(res) as Map<String, dynamic>);
  }

  Future<void> deleteDocument(String id) async {
    final res = await _client.delete(_uri('/api/documents/$id'));
    if (res.statusCode != 204) _json(res);
  }

  /// Streams LangGraph events: route, step, token, citations, done, error.
  Stream<Map<String, dynamic>> streamChat({
    required String message,
    required String threadId,
    required String provider,
    List<String>? docIds,
    IntentPrediction? intent,
  }) async* {
    final req = http.Request('POST', _uri('/api/chat/stream'))
      ..headers['Content-Type'] = 'application/json'
      ..headers['Accept'] = 'text/event-stream'
      ..body = jsonEncode({
        'message': message,
        'thread_id': threadId,
        'provider': provider,
        if (docIds != null && docIds.isNotEmpty) 'doc_ids': docIds,
        if (intent != null)
          'intent_hint': {
            'label': intent.label,
            'confidence': intent.confidence,
          },
      });
    final res = await _client.send(req);
    if (res.statusCode != 200) {
      final body = await res.stream.bytesToString();
      throw ApiException(
        res.statusCode,
        _detail(body) ?? 'Chat failed (${res.statusCode})',
      );
    }
    yield* decodeSse(res.stream);
  }

  dynamic _json(http.Response res) {
    if (res.statusCode >= 200 && res.statusCode < 300) {
      return jsonDecode(utf8.decode(res.bodyBytes));
    }
    throw ApiException(
      res.statusCode,
      _detail(res.body) ?? 'Request failed (${res.statusCode})',
    );
  }

  String? _detail(String body) {
    try {
      final d = jsonDecode(body);
      return d is Map ? d['detail']?.toString() : null;
    } catch (_) {
      return null;
    }
  }
}

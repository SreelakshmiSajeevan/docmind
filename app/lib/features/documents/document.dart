class DocumentInfo {
  const DocumentInfo({
    required this.id,
    required this.filename,
    required this.source,
    required this.pages,
    required this.chunks,
    required this.sizeBytes,
    required this.createdAt,
    this.language,
  });

  factory DocumentInfo.fromJson(Map<String, dynamic> j) => DocumentInfo(
        id: j['id'] as String,
        filename: j['filename'] as String,
        source: j['source'] as String? ?? 'upload',
        language: j['language'] as String?,
        pages: j['pages'] as int? ?? 0,
        chunks: j['chunks'] as int? ?? 0,
        sizeBytes: j['size_bytes'] as int? ?? 0,
        createdAt: DateTime.tryParse(j['created_at'] as String? ?? '') ?? DateTime.now(),
      );

  final String id;
  final String filename;

  /// upload | ocr
  final String source;
  final String? language;
  final int pages;
  final int chunks;
  final int sizeBytes;
  final DateTime createdAt;
}

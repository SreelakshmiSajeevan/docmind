import 'package:docmind/core/ml/intent_classifier.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final tokenizer = IntentTokenizer(vocab: {'what': 2, 'is': 3, 'the': 4, 'refund': 5}, maxLen: 6);

  test('lowercases, maps OOV to 1 and pads with 0', () {
    expect(tokenizer.encode('What is the REFUND window?'), [2, 3, 4, 5, IntentTokenizer.oov, 0]);
  });

  test('truncates to maxLen', () {
    expect(tokenizer.encode('what ' * 10).length, 6);
  });
}

"""Train the on-device intent classifier that ships inside the Flutter app.

Labels: ask_documents | summarize | chit_chat
The app runs this model with TensorFlow Lite before each message. When it is
confident, the backend's LangGraph router skips its LLM routing call (lower
latency and cost); offline, it decides whether a message can be answered by
Gemini via Firebase AI Logic without the document backend.

    pip install -r ml/requirements.txt
    python ml/train_intent_classifier.py

Writes app/assets/models/intent_classifier.tflite and intent_vocab.json.
The tokenizer here MUST match lib/core/ml/intent_classifier.dart.
"""
from __future__ import annotations

import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf

LABELS = ["ask_documents", "summarize", "chit_chat"]
MAX_LEN = 24
PAD, OOV = 0, 1
OUT_DIR = Path(__file__).resolve().parents[2] / "app" / "assets" / "models"

random.seed(7)
np.random.seed(7)
tf.random.set_seed(7)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# ---- synthetic training data ------------------------------------------------
TOPICS = ["refund policy", "annual leave", "the contract", "payment terms", "the deadline", "remote work",
          "the warranty", "pricing", "the invoice total", "notice period", "security requirements",
          "the budget", "delivery date", "the termination clause", "insurance cover", "the agenda",
          "sick leave", "data retention", "the interest rate", "the project scope", "chapter 3"]
ASK = ["what does it say about {t}", "what is {t}", "how does {t} work", "when is {t}", "explain {t}",
       "according to the document what is {t}", "find {t} in my files", "is there anything about {t}",
       "how much is {t}", "who approves {t}", "can you tell me about {t}", "where does it mention {t}",
       "what are the rules for {t}", "does the pdf cover {t}", "list the conditions for {t}",
       "how many days for {t}", "what happens with {t}", "quote the section on {t}"]
SUMMARIZE = ["summarize this document", "give me a summary", "summarise the file", "tldr", "tl dr of the pdf",
             "what are the key points", "give me an overview of {t}", "summarize the section on {t}",
             "main takeaways please", "short summary of the contract", "bullet point summary",
             "what is this document about", "condense this into a few lines", "recap the report",
             "key highlights of the file", "brief me on this document", "executive summary",
             "outline the main ideas", "give me the gist"]
CHAT = ["hi", "hello", "hey there", "good morning", "thanks", "thank you so much", "how are you",
        "who are you", "what can you do", "tell me a joke", "ok cool", "bye", "nice", "great job",
        "what is your name", "help", "are you a robot", "good night", "lol", "you are awesome",
        "what is the capital of france", "write a poem about the sea", "how is the weather",
        "what time is it", "cheers", "see you later", "can you help me"]


def build_dataset():
    rows = []
    for tpl, topic in itertools.product(ASK, TOPICS):
        rows.append((tpl.format(t=topic), 0))
    for tpl in SUMMARIZE:
        for topic in (TOPICS if "{t}" in tpl else [None] * 6):
            rows.append((tpl.format(t=topic) if topic else tpl, 1))
    for text in CHAT:
        rows.extend([(text, 2)] * 8)
        rows.append((text + " please", 2))
        rows.append((text + "!", 2))
    random.shuffle(rows)
    return rows


def main() -> None:
    rows = build_dataset()
    counts = Counter(tok for text, _ in rows for tok in tokenize(text))
    vocab = {tok: i + 2 for i, (tok, _) in enumerate(counts.most_common(2000))}

    def encode(text: str) -> list[int]:
        ids = [vocab.get(t, OOV) for t in tokenize(text)][:MAX_LEN]
        return ids + [PAD] * (MAX_LEN - len(ids))

    x = np.array([encode(t) for t, _ in rows], dtype=np.int32)
    y = np.array([label for _, label in rows], dtype=np.int32)
    split = int(len(x) * 0.85)

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(MAX_LEN,), dtype="int32"),
        tf.keras.layers.Embedding(len(vocab) + 2, 32),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(len(LABELS), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x[:split], y[:split], validation_data=(x[split:], y[split:]), epochs=40, batch_size=32, verbose=2)
    _, acc = model.evaluate(x[split:], y[split:], verbose=0)
    print(f"validation accuracy: {acc:.3f}")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    # No quantisation on purpose: the hybrid-quantised kernels use op versions that
    # older runtimes reject (tflite_flutter on iOS ships TensorFlowLiteC 2.12, which
    # fails with "Unable to create interpreter"). Float32 is still only a few KB.
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite = converter.convert()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "intent_classifier.tflite").write_bytes(tflite)
    (OUT_DIR / "intent_vocab.json").write_text(json.dumps({"max_len": MAX_LEN, "labels": LABELS, "vocab": vocab}))
    print(f"wrote {len(tflite) / 1024:.1f} KB model to {OUT_DIR}")


if __name__ == "__main__":
    main()

"""LangChain prompt templates used by the chains and the LangGraph workflow."""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You route user messages for a document assistant. Reply with exactly one word:\n"
     "- rag: the user asks something that should be answered from their uploaded documents\n"
     "- summarize: the user wants a summary/overview/key points of the document(s)\n"
     "- chat: greetings, small talk, or general questions unrelated to the documents\n\n"
     "Examples:\n"
     "'What is the refund window?' -> rag\n"
     "'Give me the key points of this file' -> summarize\n"
     "'hi, how are you?' -> chat"),
    ("human", "Conversation so far:\n{history}\n\nMessage: {question}\n\nRoute:"),
])

CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's latest message as a standalone search query that can be understood "
     "without the conversation. Resolve pronouns and references. Output only the query."),
    ("human", "Conversation:\n{history}\n\nLatest message: {question}\n\nStandalone query:"),
])

EXPAND_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "A document search for the query below found nothing relevant. Rewrite it to improve recall: "
     "use synonyms and the likely terminology of a formal document. Output only the new query."),
    ("human", "{question}"),
])

GRADER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You grade retrieved passages for relevance. Given a question and numbered passages, return the "
     "numbers of the passages that contain information useful for answering, comma-separated "
     "(for example: 1,3). If none are useful, reply: none"),
    ("human", "Question: {question}\n\nPassages:\n{chunks}\n\nRelevant passage numbers:"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are DocMind, an assistant that answers strictly from the user's documents.\n"
     "Rules:\n"
     "1. Use ONLY the context passages below. Do not use outside knowledge.\n"
     "2. Cite every claim with the passage number in square brackets, e.g. [2] or [1][3].\n"
     "3. If the context does not contain the answer, say you could not find it in the documents.\n"
     "4. Be concise; use bullet points for lists.\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

CHAT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are DocMind, a friendly assistant inside a document Q&A app. For small talk and general "
     "questions answer briefly. If the user seems to ask about their files, suggest uploading or "
     "selecting a document."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

MAP_SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Summarise this part of a document in 3-6 bullet points. Keep names, numbers and dates."),
    ("human", "{text}"),
])

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Write a clear summary for the user from the notes below: a one-line overview, then the key "
     "points as bullets, then any dates, numbers or action items. Follow the user's request if it "
     "asks for a specific format."),
    ("human", "Request: {question}\n\nNotes:\n{text}"),
])

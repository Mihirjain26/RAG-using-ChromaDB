from rag_using_chromadb.chat_history import (
    get_chat_history,
    add_message_if_new
)

history = get_chat_history("user_001")

add_message_if_new(
    history,
    "human",
    "What is deep learning?"
)

add_message_if_new(
    history,
    "ai",
    "Deep learning is a subset of machine learning."
)

print("\nExisting Chat History:")

for message in history.messages:
    print(f"{message.type}: {message.content}")

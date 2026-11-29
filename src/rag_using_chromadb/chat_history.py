from langchain_community.chat_message_histories import SQLChatMessageHistory


def get_chat_history(session_id: str):

    chat_history = SQLChatMessageHistory(
        session_id=session_id,
        connection="sqlite:///chat_history.sqlite"
    )

    return chat_history
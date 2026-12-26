import ChatMessage from "./ChatMessage";

function ChatWindow({ messages, loading }) {
  return (
    <div className="chat-window">
      {messages.map((message, index) => (
        <ChatMessage key={index} message={message} />
      ))}

      {loading && (
        <div className="loading-indicator">
          FinBase Assistant is typing...
        </div>
      )}
    </div>
  );
}

export default ChatWindow;
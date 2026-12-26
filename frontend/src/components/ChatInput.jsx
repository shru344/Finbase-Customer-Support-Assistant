function ChatInput({ question, setQuestion, onSend, loading }) {
  const handleSubmit = (event) => {
    event.preventDefault();

    if (question.trim() && !loading) {
      onSend();
    }
  };

  return (
    <form className="chat-input" onSubmit={handleSubmit}>
      <input
        type="text"
        value={question}
        onChange={(event) => setQuestion(event.target.value)}
        placeholder="Ask your FinBase banking question..."
        disabled={loading}
      />

      <button type="submit" disabled={loading || !question.trim()}>
        {loading ? "Thinking..." : "Send"}
      </button>
    </form>
  );
}

export default ChatInput;
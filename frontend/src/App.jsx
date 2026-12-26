import { useState } from "react";

import Header from "./components/Header";
import ChatWindow from "./components/ChatWindow";
import ChatInput from "./components/ChatInput";
import SuggestedQuestions from "./components/SuggestedQuestions";
import ErrorMessage from "./components/ErrorMessage";

import { sendChatMessage } from "./services/api";

import "./App.css";

function App() {
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [conversationId] = useState(
    () => crypto.randomUUID()
  );

  const handleSend = async (selectedQuestion) => {
    const userQuestion = (selectedQuestion || question).trim();

    if (!userQuestion || loading) {
      return;
    }

    setMessages((previous) => [
      ...previous,
      { role: "user", content: userQuestion },
    ]);

    setQuestion("");
    setError("");
    setLoading(true);

    try {
      const response = await sendChatMessage(
        userQuestion,
        conversationId
      );

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: response.answer,
          sources: response.sources,
          grounded: response.grounded,
        },
      ]);
    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <Header />

      <main className="main-container">
        <SuggestedQuestions
          onSelect={(selected) => handleSend(selected)}
        />

        <ChatWindow messages={messages} loading={loading} />

        <ErrorMessage message={error} />

        <ChatInput
          question={question}
          setQuestion={setQuestion}
          onSend={handleSend}
          loading={loading}
        />
      </main>
    </div>
  );
}

export default App;
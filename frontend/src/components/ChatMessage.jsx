
import ReactMarkdown from "react-markdown";
import SourceReferences from "./SourceReferences";

function ChatMessage({ message }) {
  return (
    <div className={`message ${message.role}`}>
      <div className="message-content">
        <strong>
          {message.role === "user" ? "You" : "FinBase Assistant"}
        </strong>

        <div className="answer-content">
          <ReactMarkdown>
            {message.content}
          </ReactMarkdown>
        </div>

        {message.role === "assistant" && (
          <SourceReferences sources={message.sources} />
        )}
      </div>
    </div>
  );
}

export default ChatMessage;

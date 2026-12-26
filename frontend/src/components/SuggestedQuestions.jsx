const suggestedQuestions = [
  "What is the minimum balance for a savings account?",
  "How can I apply for a personal loan?",
  "What is the UPI refund process?",
  "What are the KYC requirements?",
];

function SuggestedQuestions({ onSelect }) {
  return (
    <div className="suggested-questions">
      <h3>Suggested Questions</h3>

      {suggestedQuestions.map((question, index) => (
        <button
          key={index}
          type="button"
          onClick={() => onSelect(question)}
        >
          {question}
        </button>
      ))}
    </div>
  );
}

export default SuggestedQuestions;
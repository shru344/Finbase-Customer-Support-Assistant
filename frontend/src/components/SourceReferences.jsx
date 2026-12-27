
function SourceReferences({ sources }) {
  if (!sources || sources.length === 0) {
    return null;
  }

  return (
    <div className="sources">
      <strong>Sources:</strong>

      {sources.map((source, index) => (
        <div className="source-item" key={index}>
          <div>
            <strong>Document:</strong> {source.source}
          </div>

          <div>
            <strong>Page:</strong> {source.page}
          </div>

          <div>
            <strong>Section:</strong>{" "}
            {source.section || "General Information"}
          </div>
        </div>
      ))}
    </div>
  );
}

export default SourceReferences;

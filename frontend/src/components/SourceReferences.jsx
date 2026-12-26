function SourceReferences({ sources }) {
  if (!sources || sources.length === 0) {
    return null;
  }

  return (
    <div className="sources">
      <strong>Sources:</strong>

      {sources.map((source, index) => (
        <div key={index}>
          {source.source} — Page {source.page}
        </div>
      ))}
    </div>
  );
}

export default SourceReferences;
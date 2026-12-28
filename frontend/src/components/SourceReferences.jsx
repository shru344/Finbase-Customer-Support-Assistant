function SourceReferences({ sources }) {
  if (!sources || sources.length === 0) {
    return null;
  }

  // Remove duplicate document-page references
  const uniqueSources = Array.from(
    new Map(
      sources.map((source) => [
        `${source.source}-${source.page}`,
        source,
      ])
    ).values()
  );

  return (
    <div className="sources">
      <strong>Sources:</strong>

      {uniqueSources.map((source) => (
        <div
          className="source-item"
          key={`${source.source}-${source.page}`}
        >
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
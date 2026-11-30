using System.Text.Json.Serialization;
using KnowledgeGraphMcp.Database.Entities;

namespace KnowledgeGraphMcp.Graph;

// ============================================================================
// JSON Data Models
// ============================================================================
internal record GraphData(
    [property: JsonPropertyName("nodes")] List<NodeItem> Nodes,
    [property: JsonPropertyName("edges")] List<EdgeItem> Edges
);

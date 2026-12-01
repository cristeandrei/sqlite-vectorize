using System.Text.Json.Serialization;
using KnowledgeGraphMcp.Database.Entities;

namespace KnowledgeGraphMcp.Graph;

public record GraphData(
    [property: JsonPropertyName("nodes")] List<NodeItem> Nodes,
    [property: JsonPropertyName("edges")] List<EdgeItem> Edges
);

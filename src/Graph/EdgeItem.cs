using System.Text.Json.Serialization;

namespace KnowledgeGraphMcp.Graph;

internal record EdgeItem(
    [property: JsonPropertyName("source")] string Source,
    [property: JsonPropertyName("target")] string Target,
    [property: JsonPropertyName("label")] string Label
);

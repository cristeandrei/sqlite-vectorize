using System.Text.Json.Serialization;

namespace KnowledgeGraphMcp.Graph;

public record NodeItem(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("kind")] string Kind,
    [property: JsonPropertyName("description")] string Description
);

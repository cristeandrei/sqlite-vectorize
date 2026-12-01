using System.Text.RegularExpressions;

namespace KnowledgeGraphMcp.Graph;

public static partial class GraphItemFormattingExtensions
{
    [GeneratedRegex(@"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|[_-]+")]
    private static partial Regex WordBoundaryRegex();

    public static string ToEmbeddingText(this NodeItem node)
    {
        string name = HumanizeIdentifier(node.Name);
        string kind = HumanizeIdentifier(node.Kind);

        if (string.IsNullOrWhiteSpace(node.Description))
        {
            return $"""
                Entity: {name}
                Type: {kind}
                """;
        }

        return $"""
            Entity: {name}
            Type: {kind}
            Description: {node.Description.Trim()}
            """;
    }

    public static string ToEmbeddingText(this EdgeItem edge)
    {
        string source = HumanizeIdentifier(edge.Source);
        string relation = HumanizeIdentifier(edge.Label).ToLowerInvariant();
        string target = HumanizeIdentifier(edge.Target);

        return $"""
            Relationship: {source} {relation} {target}
            Source: {source}
            Action: {relation}
            Target: {target}
            """;
    }

    public static string HumanizeIdentifier(string value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return string.Empty;

        return WordBoundaryRegex().Replace(value.Trim(), " ");
    }
}

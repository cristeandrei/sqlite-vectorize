using System.Diagnostics;

namespace KnowledgeGraphMcp.Diagnostics;

public static class GraphTrace
{
    public const string SourceName = "KnowledgeGraphMcp";
    public static readonly ActivitySource Source = new(SourceName);
}

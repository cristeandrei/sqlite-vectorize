namespace KnowledgeGraphMcp.Options;

public sealed class DatabaseOptions
{
    public required string KnowledgeGraph { get; set; }

    public string KnowledgeGraphPath => Path.Combine(AppPaths.AppDataDirectory, KnowledgeGraph);
}

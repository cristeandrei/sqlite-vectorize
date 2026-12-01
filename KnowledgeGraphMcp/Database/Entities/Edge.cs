namespace KnowledgeGraphMcp.Database.Entities;

public class Edge
{
    public int Id { get; set; }
    public required string From { get; set; }
    public required string To { get; set; }
    public required string Label { get; set; }
    public required string ContentHash { get; set; }
    public required float[] Embedding { get; set; }
}

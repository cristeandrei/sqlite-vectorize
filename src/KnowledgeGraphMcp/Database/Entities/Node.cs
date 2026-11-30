namespace KnowledgeGraphMcp.Database.Entities;

public class Node
{
    public int Id { get; set; }
    public required string Name { get; set; }
    public required string Kind { get; set; }
    public required string Description { get; set; }
    public required string ContentHash { get; set; }
    public required float[] Embedding { get; set; }
}

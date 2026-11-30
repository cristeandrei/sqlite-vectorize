namespace KnowledgeGraphMcp.Database.Entities;

internal class NodeEntity
{
    public int Id { get; set; }
    public required string Name { get; set; }
    public required string Kind { get; set; }
    public required string Description { get; set; }
    public required string ContentHash { get; set; }
    public required float[] Embedding { get; set; }
}

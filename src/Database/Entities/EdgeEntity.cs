namespace KnowledgeGraphMcp.Database.Entities;

internal class EdgeEntity
{
    public int Id { get; set; }
    public required string Source { get; set; }
    public required string Target { get; set; }
    public required string Label { get; set; }
    public required string ContentHash { get; set; }
    public required float[] Embedding { get; set; }
}

namespace KnowledgeGraphMcp.Database.Extensions;

public record FtsSearchResult(string EntityType, string Title, string Details, double Score);

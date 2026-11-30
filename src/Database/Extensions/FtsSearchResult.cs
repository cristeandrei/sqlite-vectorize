namespace KnowledgeGraphMcp.Database.Extensions;

internal record FtsSearchResult(string EntityType, string Title, string Details, double Score);

using System.ComponentModel;
using System.Text;
using KnowledgeGraphMcp.Database;
using KnowledgeGraphMcp.Search;
using ModelContextProtocol.Server;

namespace KnowledgeGraphMcp.Tools;

[McpServerToolType]
public sealed class KnowledgeGraphTools(
    GraphDatabase graphDatabase,
    VectorSearchService vectorSearchService
)
{
    [McpServerTool(Name = "search_similarity")]
    [Description("Searches the knowledge graph using semantic vector similarity.")]
    public async Task<string> SearchGraph(
        [Description("Natural language query")] string query,
        [Description("Max results")] int topK = 5,
        CancellationToken cancellationToken = default
    )
    {
        var stringBuilder = new StringBuilder();

        stringBuilder.AppendLine($"Vector Cosine Search ('{query}')");

        var vectorResult = await vectorSearchService.SearchVector(query, topK, cancellationToken);

        foreach (var r in vectorResult)
        {
            stringBuilder.Append($"[{r.Type}] {r.Label} | Similarity: {r.Similarity:F4}");
        }

        return stringBuilder.ToString();
    }

    [McpServerTool(Name = "search_knowledge_graph")]
    [Description("Searches the knowledge graph using full text search.")]
    public async Task<string> SearchFts(
        [Description("Full text search query")] string query,
        [Description("Max results")] int topK = 5,
        CancellationToken cancellationToken = default
    )
    {
        var stringBuilder = new StringBuilder();

        stringBuilder.AppendLine($"FTS5 BM25 Search ('{query}')");

        var ftsSearchResult = await graphDatabase.SearchFts(query, topK, cancellationToken);

        foreach (var r in ftsSearchResult)
        {
            stringBuilder.AppendLine(
                $"[{r.EntityType}] {r.Title} ({r.Details}) | BM25: {r.Score:F4}"
            );
        }

        return stringBuilder.ToString();
    }
}

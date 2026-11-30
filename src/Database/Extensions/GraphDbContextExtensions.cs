using KnowledgeGraphMcp.Embedders;
using Microsoft.EntityFrameworkCore;

namespace KnowledgeGraphMcp.Database.Extensions;

internal static class GraphDbContextExtensions
{
    public static async Task SearchFtsAsync(this GraphDbContext db, string query, int topK)
    {
        var results = await db
            .Database.SqlQueryRaw<FtsSearchResult>(
                """
                SELECT entity_type AS EntityType,
                       title AS Title,
                       trim(label || ' ' || description) AS Details,
                       bm25(graph_fts, 0.0, 0.0, 10.0, 3.0, 1.0) AS Score
                FROM graph_fts
                WHERE graph_fts MATCH {0}
                ORDER BY Score ASC
                LIMIT {1}
                """,
                query,
                topK
            )
            .ToListAsync();
        foreach (var r in results)
        {
            Console.WriteLine($"[{r.EntityType}] {r.Title} ({r.Details}) | BM25: {r.Score:F4}");
        }
    }

    public static async Task SearchVectorAsync(
        this GraphDbContext db,
        OnnxEmbedder embedder,
        string query,
        int topK
    )
    {
        float[] queryVec = embedder.Embed(query);
        var nodes = await db
            .Nodes.AsNoTracking()
            .Select(n => new
            {
                n.Name,
                n.Kind,
                n.Description,
                n.Embedding,
            })
            .ToListAsync();
        var edges = await db
            .Edges.AsNoTracking()
            .Select(e => new
            {
                e.Source,
                e.Target,
                e.Label,
                e.Embedding,
            })
            .ToListAsync();
        var ranked = nodes
            .Select(n =>
                (
                    Type: "node",
                    Label: string.IsNullOrWhiteSpace(n.Description)
                        ? $"{n.Name} ({n.Kind})"
                        : $"{n.Name} ({n.Kind}) - {n.Description}",
                    Similarity: CosineSimilarity(queryVec, n.Embedding)
                )
            )
            .Concat(
                edges.Select(e =>
                    (
                        Type: "edge",
                        Label: $"{e.Source} --[{e.Label}]--> {e.Target}",
                        Similarity: CosineSimilarity(queryVec, e.Embedding)
                    )
                )
            )
            .OrderByDescending(x => x.Similarity)
            .Take(topK);
        foreach (var item in ranked)
        {
            Console.WriteLine($"[{item.Type}] {item.Label} | Cosine: {item.Similarity:F4}");
        }
    }

    // ============================================================================
    // Vector Math & Hashing
    // ============================================================================
    static float CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float dot = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            dot += a[i] * b[i];
        }
        return dot;
    }
}

using KnowledgeGraphMcp.Database.Entities;
using KnowledgeGraphMcp.Embedders;
using KnowledgeGraphMcp.Graph;
using Microsoft.EntityFrameworkCore;

namespace KnowledgeGraphMcp.Database;

internal static class DatabaseSyncEngine
{
    public static async Task SyncGraphAsync(
        this GraphDbContext db,
        GraphData graph,
        OnnxEmbedder embedder
    )
    {
        // Load tracked entities into memory so EF Core ChangeTracker handles diffs
        var existingNodes = await db.Nodes.ToDictionaryAsync(n => n.Name, StringComparer.Ordinal);
        var incomingNodeNames = new HashSet<string>(StringComparer.Ordinal);
        int nodesAdded = 0,
            nodesUpdated = 0;

        foreach (var item in graph.Nodes)
        {
            if (!incomingNodeNames.Add(item.Name))
                continue;

            string text = string.IsNullOrWhiteSpace(item.Description)
                ? $"{item.Name} ({item.Kind})"
                : $"{item.Name} ({item.Kind}): {item.Description}";

            string hash = text.ComputeSha256();

            if (!existingNodes.TryGetValue(item.Name, out var entity))
            {
                db.Nodes.Add(
                    new NodeEntity
                    {
                        Name = item.Name,
                        Kind = item.Kind,
                        Description = item.Description,
                        ContentHash = hash,
                        Embedding = embedder.Embed(text),
                    }
                );
                nodesAdded++;
            }
            else if (entity.ContentHash != hash)
            {
                entity.Kind = item.Kind;
                entity.Description = item.Description;
                entity.ContentHash = hash;
                entity.Embedding = embedder.Embed(text);
                nodesUpdated++;
            }
        }

        var nodesToRemove = existingNodes
            .Values.Where(n => !incomingNodeNames.Contains(n.Name))
            .ToList();
        db.Nodes.RemoveRange(nodesToRemove);

        // Sync Edges
        var existingEdges = await db.Edges.ToDictionaryAsync(e => (e.Source, e.Target, e.Label));
        var incomingEdgeKeys = new HashSet<(string Source, string Target, string Label)>();
        int edgesAdded = 0,
            edgesUpdated = 0;

        foreach (var item in graph.Edges)
        {
            var key = (item.Source, item.Target, item.Label);
            if (!incomingEdgeKeys.Add(key))
                continue;

            string text = $"{item.Source} {item.Label} {item.Target}";
            string hash = text.ComputeSha256();

            if (!existingEdges.TryGetValue(key, out var entity))
            {
                db.Edges.Add(
                    new EdgeEntity
                    {
                        Source = item.Source,
                        Target = item.Target,
                        Label = item.Label,
                        ContentHash = hash,
                        Embedding = embedder.Embed(text),
                    }
                );
                edgesAdded++;
            }
            else if (entity.ContentHash != hash)
            {
                entity.ContentHash = hash;
                entity.Embedding = embedder.Embed(text);
                edgesUpdated++;
            }
        }

        var edgesToRemove = existingEdges
            .Values.Where(e => !incomingEdgeKeys.Contains((e.Source, e.Target, e.Label)))
            .ToList();
        db.Edges.RemoveRange(edgesToRemove);

        // Single atomic transaction committing all inserts, updates, and deletes
        await db.SaveChangesAsync();

        Console.WriteLine(
            $"Sync complete -> Nodes: +{nodesAdded} / ~{nodesUpdated} / -{nodesToRemove.Count} | "
                + $"Edges: +{edgesAdded} / ~{edgesUpdated} / -{edgesToRemove.Count}"
        );
    }
}

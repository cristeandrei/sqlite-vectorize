using KnowledgeGraphMcp.Database.Entities;
using KnowledgeGraphMcp.Embedders;
using KnowledgeGraphMcp.Extensions;
using KnowledgeGraphMcp.Graph;

namespace KnowledgeGraphMcp.Database.Extensions;

public static class DatabaseSyncEngine
{
    public static async Task SyncGraphAsync(
        this GraphDatabase db,
        GraphData graph,
        ITextEmbedder embedder
    )
    {
        var existingNodes = await db.GetAllNodesAsync().ToDictionaryAsync(e => e.Name, e => e);
        var incomingNodeNames = new HashSet<string>(StringComparer.Ordinal);
        var nodesToUpsert = new List<Node>();

        foreach (var item in graph.Nodes)
        {
            if (!incomingNodeNames.Add(item.Name))
                continue;

            string text = item.ToEmbeddingText();

            string hash = text.ComputeSha256();

            if (!existingNodes.TryGetValue(item.Name, out var entity))
            {
                nodesToUpsert.Add(
                    new Node
                    {
                        Name = item.Name,
                        Kind = item.Kind,
                        Description = item.Description,
                        ContentHash = hash,
                        Embedding = embedder.EmbedText(text),
                    }
                );
            }
            else if (entity.ContentHash != hash)
            {
                entity.Kind = item.Kind;
                entity.Description = item.Description;
                entity.ContentHash = hash;
                entity.Embedding = embedder.EmbedText(text);

                nodesToUpsert.Add(entity);
            }
        }

        var nodesToRemove = existingNodes
            .Values.Where(n => !incomingNodeNames.Contains(n.Name))
            .ToList();

        var existingEdges = await db.GetAllEdges().ToDictionaryAsync(e => (e.From, e.To, e.Label));
        var incomingEdgeKeys = new HashSet<(string Source, string Target, string Label)>();
        var edgesToUpsert = new List<Edge>();

        foreach (var item in graph.Edges)
        {
            var key = (item.Source, item.Target, item.Label);
            if (!incomingEdgeKeys.Add(key))
                continue;

            string text = item.ToEmbeddingText();
            string hash = text.ComputeSha256();

            if (!existingEdges.TryGetValue(key, out var entity))
            {
                edgesToUpsert.Add(
                    new Edge
                    {
                        From = item.Source,
                        To = item.Target,
                        Label = item.Label,
                        ContentHash = hash,
                        Embedding = embedder.EmbedText(text),
                    }
                );
            }
            else if (entity.ContentHash != hash)
            {
                entity.ContentHash = hash;
                entity.Embedding = embedder.EmbedText(text);

                edgesToUpsert.Add(entity);
            }
        }

        var edgesToRemove = existingEdges
            .Values.Where(e => !incomingEdgeKeys.Contains((e.From, e.To, e.Label)))
            .ToList();

        await db.RemoveNodes(nodesToRemove);
        await db.RemoveEdges(edgesToRemove);
        await db.UpsertNodes(nodesToUpsert);
        await db.UpsertEdges(edgesToUpsert);
    }
}

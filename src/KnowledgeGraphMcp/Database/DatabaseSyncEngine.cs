using KnowledgeGraphMcp.Database.Entities;
using KnowledgeGraphMcp.Embedders;
using KnowledgeGraphMcp.Extensions;
using KnowledgeGraphMcp.Graph;
using Microsoft.Extensions.AI;

namespace KnowledgeGraphMcp.Database;

public static class DatabaseSyncEngine
{
    private static readonly EmbeddingGenerationOptions DocumentOptions = new()
    {
        AdditionalProperties = new() { ["task"] = "search_document" },
    };

    public static async Task SyncGraphAsync(
        this GraphDatabase db,
        GraphData graph,
        OnnxEmbeddingGenerator embedder
    )
    {
        // Load tracked entities into memory so EF Core ChangeTracker handles diffs
        var existingNodes = await db.GetAllNodesAsync().ToDictionaryAsync(e => e.Name, e => e);
        var incomingNodeNames = new HashSet<string>(StringComparer.Ordinal);

        var nodesToUpsert = new List<Node>();
        var textsToEmbed = new List<string>();
        var assignCallbacks = new List<Action<float[]>>();

        // 1. Diff Nodes (collect dirty texts without running inference yet)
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
                var newNode = new Node
                {
                    Name = item.Name,
                    Kind = item.Kind,
                    Description = item.Description,
                    ContentHash = hash,
                    Embedding = [],
                };
                nodesToUpsert.Add(newNode);
                textsToEmbed.Add(text);
                assignCallbacks.Add(vec => newNode.Embedding = vec);
            }
            else if (entity.ContentHash != hash)
            {
                entity.Kind = item.Kind;
                entity.Description = item.Description;
                entity.ContentHash = hash;

                nodesToUpsert.Add(entity);
                textsToEmbed.Add(text);
                assignCallbacks.Add(vec => entity.Embedding = vec);
            }
        }

        var nodesToRemove = existingNodes
            .Values.Where(n => !incomingNodeNames.Contains(n.Name))
            .ToList();

        // 2. Diff Edges (append to the same embedding queue)
        var existingEdges = await db.GetAllEdges().ToDictionaryAsync(e => (e.From, e.To, e.Label));
        var incomingEdgeKeys = new HashSet<(string Source, string Target, string Label)>();
        var edgesToUpsert = new List<Edge>();

        foreach (var item in graph.Edges)
        {
            var key = (item.Source, item.Target, item.Label);
            if (!incomingEdgeKeys.Add(key))
                continue;

            string text = $"{item.Source} {item.Label} {item.Target}";
            string hash = text.ComputeSha256();

            if (!existingEdges.TryGetValue(key, out var entity))
            {
                var newEdge = new Edge
                {
                    From = item.Source,
                    To = item.Target,
                    Label = item.Label,
                    ContentHash = hash,
                    Embedding = [],
                };
                edgesToUpsert.Add(newEdge);
                textsToEmbed.Add(text);
                assignCallbacks.Add(vec => newEdge.Embedding = vec);
            }
            else if (entity.ContentHash != hash)
            {
                entity.ContentHash = hash;

                edgesToUpsert.Add(entity);
                textsToEmbed.Add(text);
                assignCallbacks.Add(vec => entity.Embedding = vec);
            }
        }

        var edgesToRemove = existingEdges
            .Values.Where(e => !incomingEdgeKeys.Contains((e.From, e.To, e.Label)))
            .ToList();

        // 3. Run ONE length-bucketed batch across all changed nodes + edges
        if (textsToEmbed.Count > 0)
        {
            float[][] embeddings = embedder.EmbedBatch(textsToEmbed, DocumentOptions);
            for (int i = 0; i < embeddings.Length; i++)
            {
                assignCallbacks[i](embeddings[i]);
            }
        }

        // 4. Persist changes to SQLite
        await db.RemoveNodes(nodesToRemove);
        await db.RemoveEdges(edgesToRemove);
        await db.UpsertNodes(nodesToUpsert);
        await db.UpsertEdges(edgesToUpsert);
    }
}

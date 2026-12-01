using System.Text.Json;
using KnowledgeGraphMcp.Database.Entities;
using KnowledgeGraphMcp.Embedders;
using KnowledgeGraphMcp.Extensions;
using KnowledgeGraphMcp.Graph;
using Microsoft.Extensions.Logging;

namespace KnowledgeGraphMcp.Database;

public class DatabaseSyncEngine(
    GraphDatabase graphDatabase,
    ITextEmbedder textEmbedder,
    ILogger<DatabaseSyncEngine> logger
)
{
    public async Task Sync(string graphPath, CancellationToken cancellationToken)
    {
        logger.LogInformation("Syncing graph content at {GraphContent}", graphPath);

        var graphContent = await File.ReadAllTextAsync(graphPath, cancellationToken);

        var graph = JsonSerializer.Deserialize<GraphData>(
            graphContent,
            AppJsonContext.Default.GraphData
        ) ?? new GraphData([], []);

        var existingNodes = await graphDatabase
            .GetAllNodesAsync()
            .ToDictionaryAsync(e => e.Name, e => e);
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
                        Embedding = textEmbedder.EmbedText(text),
                    }
                );
            }
            else if (entity.ContentHash != hash)
            {
                entity.Kind = item.Kind;
                entity.Description = item.Description;
                entity.ContentHash = hash;
                entity.Embedding = textEmbedder.EmbedText(text);

                nodesToUpsert.Add(entity);
            }
        }

        var nodesToRemove = existingNodes
            .Values.Where(n => !incomingNodeNames.Contains(n.Name))
            .ToList();

        var existingEdges = await graphDatabase
            .GetAllEdges()
            .ToDictionaryAsync(e => (e.From, e.To, e.Label));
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
                        Embedding = textEmbedder.EmbedText(text),
                    }
                );
            }
            else if (entity.ContentHash != hash)
            {
                entity.ContentHash = hash;
                entity.Embedding = textEmbedder.EmbedText(text);

                edgesToUpsert.Add(entity);
            }
        }

        var edgesToRemove = existingEdges
            .Values.Where(e => !incomingEdgeKeys.Contains((e.From, e.To, e.Label)))
            .ToList();

        await graphDatabase.RemoveNodes(nodesToRemove);
        await graphDatabase.RemoveEdges(edgesToRemove);
        await graphDatabase.UpsertNodes(nodesToUpsert);
        await graphDatabase.UpsertEdges(edgesToUpsert);
    }
}

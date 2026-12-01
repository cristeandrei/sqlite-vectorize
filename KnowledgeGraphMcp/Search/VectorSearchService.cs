using System.Numerics.Tensors;
using KnowledgeGraphMcp.Database;
using KnowledgeGraphMcp.Embedders;
using KnowledgeGraphMcp.Search.Results;

namespace KnowledgeGraphMcp.Search;

public partial class VectorSearchService(GraphDatabase graphDatabase, ITextEmbedder textEmbedder)
{
    public async Task<List<VectorSearchResult>> SearchVector(
        string query,
        int topK = 10,
        CancellationToken ct = default
    )
    {
        float[] queryVec = textEmbedder.EmbedQuestion(query);
        if (queryVec.Length == 0 || topK <= 0)
            return [];

        var nodesTask = graphDatabase.GetAllNodesAsync(ct).ToListAsync(ct).AsTask();
        var edgesTask = graphDatabase.GetAllEdges(ct).ToListAsync(ct).AsTask();
        await Task.WhenAll(nodesTask, edgesTask);

        var heap = new PriorityQueue<VectorSearchResult, float>(topK + 1);

        void TryEnqueue(string type, Func<string> labelFactory, float[]? embedding)
        {
            if (embedding is null || embedding.Length != queryVec.Length)
                return;

            float sim = TensorPrimitives.Dot(queryVec, embedding);

            if (heap.Count < topK)
            {
                heap.Enqueue(new VectorSearchResult(type, labelFactory(), sim), sim);
            }
            else if (heap.TryPeek(out _, out float minSim) && sim > minSim)
            {
                heap.EnqueueDequeue(new VectorSearchResult(type, labelFactory(), sim), sim);
            }
        }

        foreach (var n in nodesTask.Result)
        {
            TryEnqueue(
                "node",
                () =>
                    string.IsNullOrWhiteSpace(n.Description)
                        ? $"{n.Name} ({n.Kind})"
                        : $"{n.Name} ({n.Kind}) - {n.Description}",
                n.Embedding
            );
        }

        foreach (var e in edgesTask.Result)
        {
            TryEnqueue("edge", () => $"{e.From} --[{e.Label}]--> {e.To}", e.Embedding);
        }

        var results = new List<VectorSearchResult>(heap.Count);
        while (heap.Count > 0)
        {
            results.Add(heap.Dequeue());
        }
        results.Reverse();

        return results;
    }
}

using System.Numerics.Tensors;
using KnowledgeGraphMcp.Embedders;

namespace KnowledgeGraphMcp.Database.Extensions;

public static partial class GraphDatabaseExtensions
{
    public static async Task<List<VectorSearchResult>> SearchVectorAsync(
        this GraphDatabase db,
        OnnxEmbeddingGenerator embedder,
        string query,
        int topK = 10,
        CancellationToken ct = default
    )
    {
        float[] queryVec = embedder.Embed(query);
        if (queryVec.Length == 0 || topK <= 0)
            return [];

        // Fetch nodes and edges concurrently
        var nodesTask = db.GetAllNodesAsync(ct).ToListAsync().AsTask();
        var edgesTask = db.GetAllEdges(ct).ToListAsync().AsTask();
        await Task.WhenAll(nodesTask, edgesTask);

        // Min-heap of size topK to avoid sorting all items or allocating strings for low-scoring matches
        var heap = new PriorityQueue<VectorSearchResult, float>(topK + 1);

        void TryEnqueue(string type, Func<string> labelFactory, float[]? embedding)
        {
            if (embedding is null || embedding.Length != queryVec.Length)
                return;

            float sim = TensorPrimitives.Dot(queryVec, embedding);

            // Only allocate the label string if this item beats the lowest score currently in topK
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

        // Drain min-heap and reverse so highest similarity is first
        var results = new List<VectorSearchResult>(heap.Count);
        while (heap.Count > 0)
        {
            results.Add(heap.Dequeue());
        }
        results.Reverse();

        return results;
    }
}

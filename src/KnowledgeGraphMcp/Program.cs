using System.Text.Json;
using System.Text.Json.Serialization;
using KnowledgeGraphMcp.Database;
using KnowledgeGraphMcp.Database.Extensions;
using KnowledgeGraphMcp.Embedders;
using KnowledgeGraphMcp.Graph;

// --- Configuration ---
const string JsonPath = "graph.json";
const string ModelPath = "models/model.onnx";
const string VocabPath = "models/vocab.txt";
const int EmbeddingDim = 384;

if (!File.Exists(JsonPath))
{
    Console.Error.WriteLine($"Missing input file: {JsonPath}");
    return;
}

if (!File.Exists(ModelPath) || !File.Exists(VocabPath))
{
    Console.Error.WriteLine(
        $"Missing ONNX model or vocab. Expected '{ModelPath}' and '{VocabPath}'."
    );
    return;
}

// 1. Load and Parse JSON
var graph = JsonSerializer.Deserialize<GraphData>(
    await File.ReadAllTextAsync(JsonPath),
    AppJsonContext.Default.GraphData
) ?? new GraphData([], []);

// 2. Initialize Tokenizer & ONNX Runtime
using var embedder = new OnnxEmbedder(ModelPath, VocabPath, EmbeddingDim);

// 3. Initialize EF Core DbContext & Ensure Schema + FTS5 Exist
var db = new GraphDatabase();

await db.InitializeDatabaseAsync();

// 4. Sync Nodes & Edges via EF Core Change Tracking
await db.SyncGraphAsync(graph, embedder);

// 5. Demo Searches
Console.WriteLine("\n--- Test FTS5 BM25 Search ('database') ---");
var ftsresults = await db.SearchFtsAsync("database", topK: 3);
foreach (var r in ftsresults)
{
    Console.WriteLine($"[{r.EntityType}] {r.Title} ({r.Details}) | BM25: {r.Score:F4}");
}
Console.WriteLine("\n--- Test Vector Cosine Search ('goods processing and delivery') ---");
var vectorResults = await db.SearchVectorAsync(embedder, "goods processing and delivery", topK: 5);
foreach (var r in vectorResults)
{
    Console.WriteLine($"[{r.Type}] {r.Label} | Similarity: {r.Similarity:F4}");
}

[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true)]
[JsonSerializable(typeof(GraphData))]
public partial class AppJsonContext : JsonSerializerContext { }

using System.Text.Json;
using System.Text.Json.Serialization;
using KnowledgeGraphMcp.Database;
using KnowledgeGraphMcp.Database.Extensions;
using KnowledgeGraphMcp.Embedders;
using KnowledgeGraphMcp.Graph;

// --- Configuration ---
string baseDir = AppContext.BaseDirectory;
string ModelPath = Path.Combine(baseDir, "models", "model.onnx");
string VocabPath = Path.Combine(baseDir, "models", "vocab.txt");
string JsonPath = Path.Combine(baseDir, "graph.json");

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
var nomicOptions = new OnnxEmbedderOptions
{
    ModelPath = EmbeddersResources.GetModelPath(),
    Tokenizer = EmbeddersResources.GetBertTokenizer(),
    Dimensions = 768,
    MaxSequenceLength = 2048,
    TextFormatter = (text, opts) =>
    {
        var task =
            opts?.AdditionalProperties?.TryGetValue("task", out var t) == true
                ? t?.ToString()
                : "search_document";
        return $"{task}: {text}";
    },
};

using var embedder = new OnnxEmbeddingGenerator(nomicOptions);

// 3. Initialize EF Core DbContext & Ensure Schema + FTS5 Exist
var db = new GraphDatabase();

await db.InitializeDatabase();

// 4. Sync Nodes & Edges via EF Core Change Tracking
await db.SyncGraphAsync(graph, embedder);

// 5. Demo Searches
Console.WriteLine("\n--- Test FTS5 BM25 Search ('database') ---");
var ftsresults = await db.SearchFts("database", topK: 3);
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

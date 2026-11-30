#!/usr/bin/env dotnet
#:package Microsoft.EntityFrameworkCore.Sqlite@10.0.15
#:package Microsoft.ML.OnnxRuntime@1.32.0
#:package Microsoft.ML.Tokenizers@3.0.0
#:include */**/*.cs

using System.Text.Json;
using System.Text.Json.Serialization;
using KnowledgeGraphMcp.Database;
using KnowledgeGraphMcp.Database.Extensions;
using KnowledgeGraphMcp.Embedders;
using KnowledgeGraphMcp.Graph;

// --- Configuration ---
const string JsonPath = "graph.json";
const string DbPath = "graph_vectors_ef.db";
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
await using var db = new GraphDbContext(DbPath);
await db.InitializeDatabaseAsync();

// 4. Sync Nodes & Edges via EF Core Change Tracking
await db.SyncGraphAsync(graph, embedder);

// 5. Demo Searches
Console.WriteLine("\n--- Test FTS5 BM25 Search ('database') ---");
await db.SearchFtsAsync("database", topK: 3);

Console.WriteLine("\n--- Test Vector Cosine Search ('goods processing and delivery') ---");
await db.SearchVectorAsync(embedder, "goods processing and delivery", topK: 5);

[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true)]
[JsonSerializable(typeof(GraphData))]
internal partial class AppJsonContext : JsonSerializerContext { }

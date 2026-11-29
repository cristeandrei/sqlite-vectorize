#!/usr/bin/env dotne
#:package Microsoft.EntityFrameworkCore.Sqlite@10.0.15
#:package Microsoft.ML.OnnxRuntime@1.32.0
#:package Microsoft.ML.Tokenizers@3.0.0
#:property PublishAot=false

using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.ChangeTracking;
using Microsoft.EntityFrameworkCore.Storage.ValueConversion;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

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
var jsonOptions = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
var graph = JsonSerializer.Deserialize<GraphData>(
    await File.ReadAllTextAsync(JsonPath),
    jsonOptions
) ?? new GraphData([], []);

// 2. Initialize Tokenizer & ONNX Runtime
using var embedder = new OnnxEmbedder(ModelPath, VocabPath, EmbeddingDim);

// 3. Initialize EF Core DbContext & Ensure Schema + FTS5 Exist
await using var db = new GraphDbContext(DbPath);
await db.InitializeDatabaseAsync();

// 4. Sync Nodes & Edges via EF Core Change Tracking
await SyncGraphAsync(db, graph, embedder);

// 5. Demo Searches
Console.WriteLine("\n--- Test FTS5 BM25 Search ('database') ---");
await SearchFtsAsync(db, "database", topK: 3);

Console.WriteLine("\n--- Test Vector Cosine Search ('service authentication') ---");
await SearchVectorAsync(db, embedder, "service authentication", topK: 3);

// ============================================================================
// EF Core Change-Tracked Sync Logic
// ============================================================================
static async Task SyncGraphAsync(GraphDbContext db, GraphData graph, OnnxEmbedder embedder)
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

        string hash = ComputeSha256(text);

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
        string hash = ComputeSha256(text);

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

// ============================================================================
// Search Helpers (EF Core SqlQueryRaw for FTS5 + LINQ Projection for Vectors)
// ============================================================================
static async Task SearchFtsAsync(GraphDbContext db, string query, int topK)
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
static async Task SearchVectorAsync(
    GraphDbContext db,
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
static string ComputeSha256(string input) =>
    Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(input)));

// ============================================================================
// ONNX Runtime + Microsoft.ML.Tokenizers Embedder (384-dim)
// ============================================================================
sealed class OnnxEmbedder : IDisposable
{
    private readonly InferenceSession _session;
    private readonly BertTokenizer _tokenizer;
    private readonly int _dim;
    private readonly int _maxSeqLen;

    public OnnxEmbedder(string modelPath, string vocabPath, int dim = 384, int maxSeqLen = 256)
    {
        _dim = dim;
        _maxSeqLen = maxSeqLen;
        _session = new InferenceSession(modelPath);
        _tokenizer = BertTokenizer.Create(vocabPath);
    }

    public float[] Embed(string text)
    {
        IReadOnlyList<int> tokenIds = _tokenizer.EncodeToIds(
            text,
            addSpecialTokens: true,
            considerNormalization: true
        );
        int seqLen = Math.Min(tokenIds.Count, _maxSeqLen);
        var inputIds = new DenseTensor<long>(new[] { 1, seqLen });
        var attentionMask = new DenseTensor<long>(new[] { 1, seqLen });
        var tokenTypeIds = new DenseTensor<long>(new[] { 1, seqLen });
        for (int i = 0; i < seqLen; i++)
        {
            inputIds[0, i] = tokenIds[i];
            attentionMask[0, i] = 1L;
            tokenTypeIds[0, i] = 0L;
        }
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIds),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMask),
        };
        if (_session.InputMetadata.ContainsKey("token_type_ids"))
        {
            inputs.Add(NamedOnnxValue.CreateFromTensor("token_type_ids", tokenTypeIds));
        }
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session.Run(
            inputs
        );
        var lastHiddenState = results.First().AsTensor<float>();
        var pooled = new float[_dim];
        float maskSum = 0f;
        for (int t = 0; t < seqLen; t++)
        {
            if (attentionMask[0, t] == 0)
                continue;
            maskSum += 1f;
            for (int d = 0; d < _dim; d++)
            {
                pooled[d] += lastHiddenState[0, t, d];
            }
        }
        float normSq = 0f;
        for (int d = 0; d < _dim; d++)
        {
            pooled[d] /= Math.Max(maskSum, 1e-9f);
            normSq += pooled[d] * pooled[d];
        }
        float norm = MathF.Sqrt(normSq);
        if (norm > 0f)
        {
            for (int d = 0; d < _dim; d++)
            {
                pooled[d] /= norm;
            }
        }
        return pooled;
    }

    public void Dispose() => _session.Dispose();
}

// ============================================================================
// JSON Data Models
// ============================================================================
record GraphData(
    [property: JsonPropertyName("nodes")] List<NodeItem> Nodes,
    [property: JsonPropertyName("edges")] List<EdgeItem> Edges
);

record NodeItem(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("kind")] string Kind,
    [property: JsonPropertyName("description")] string Description
);

record EdgeItem(
    [property: JsonPropertyName("source")] string Source,
    [property: JsonPropertyName("target")] string Target,
    [property: JsonPropertyName("label")] string Label
);

// ============================================================================
// EF Core 10 DbContext & Entities
// ============================================================================
class GraphDbContext(string dbPath) : DbContext
{
    public DbSet<NodeEntity> Nodes => Set<NodeEntity>();
    public DbSet<EdgeEntity> Edges => Set<EdgeEntity>();

    protected override void OnConfiguring(DbContextOptionsBuilder options) =>
        options.UseSqlite($"Data Source={dbPath}");

    protected override void OnModelCreating(ModelBuilder modelBuilder)
    {
        // Transparently convert float[] <-> byte[] BLOB in SQLite
        var vectorConverter = new ValueConverter<float[], byte[]>(
            v => MemoryMarshal.AsBytes(v).ToArray(),
            v => MemoryMarshal.Cast<byte, float>(v).ToArray()
        );

        var vectorComparer = new ValueComparer<float[]>(
            (a, b) => a != null && b != null && a.SequenceEqual(b),
            v => v.Aggregate(0, (acc, f) => HashCode.Combine(acc, f.GetHashCode())),
            v => v.ToArray()
        );

        modelBuilder.Entity<NodeEntity>(entity =>
        {
            entity.ToTable("nodes");
            entity.HasIndex(n => n.Name).IsUnique();
            entity.Property(n => n.Embedding).HasConversion(vectorConverter, vectorComparer);
        });

        modelBuilder.Entity<EdgeEntity>(entity =>
        {
            entity.ToTable("edges");
            entity
                .HasIndex(e => new
                {
                    e.Source,
                    e.Target,
                    e.Label,
                })
                .IsUnique();
            entity.Property(e => e.Embedding).HasConversion(vectorConverter, vectorComparer);
        });
    }

    public async Task InitializeDatabaseAsync()
    {
        // Creates standard relational tables from EF Core model if DB doesn't exist
        await Database.EnsureCreatedAsync();

        // Enable WAL and create FTS5 virtual table + triggers (idempotent)
        await Database.ExecuteSqlRawAsync(
            """
            PRAGMA journal_mode = WAL;

            CREATE VIRTUAL TABLE IF NOT EXISTS graph_fts USING fts5(
                entity_type,
                entity_id UNINDEXED,
                title,
                label,
                description,
                tokenize = 'porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS trg_nodes_ai AFTER INSERT ON nodes BEGIN
                INSERT INTO graph_fts(entity_type, entity_id, title, label, description)
                VALUES ('node', new.Id, new.Name, new.Kind, coalesce(new.Description, ''));
            END;

            CREATE TRIGGER IF NOT EXISTS trg_nodes_au AFTER UPDATE ON nodes BEGIN
                UPDATE graph_fts
                SET title = new.Name,
                    label = new.Lable,
                    description = coalesce(new.Description, '')
                WHERE entity_type = 'node' AND entity_id = old.Id;
            END;

            CREATE TRIGGER IF NOT EXISTS trg_nodes_ad AFTER DELETE ON nodes BEGIN
                DELETE FROM graph_fts
                WHERE entity_type = 'node' AND entity_id = old.Id;
            END;

            CREATE TRIGGER IF NOT EXISTS trg_edges_ai AFTER INSERT ON edges BEGIN
                INSERT INTO graph_fts(entity_type, entity_id, title, label, description)
                VALUES ('edge', new.Id, new.Source || ' -> ' || new.Target, new.Label, '');
            END;

            CREATE TRIGGER IF NOT EXISTS trg_edges_au AFTER UPDATE ON edges BEGIN
                UPDATE graph_fts
                SET title = new.Source || ' -> ' || new.Target, description = new.Label
                WHERE entity_type = 'edge' AND entity_id = old.Id;
            END;

            CREATE TRIGGER IF NOT EXISTS trg_edges_ad AFTER DELETE ON edges BEGIN
                DELETE FROM graph_fts
                WHERE entity_type = 'edge' AND entity_id = old.Id;
            END;
            """
        );
    }
}

class NodeEntity
{
    public int Id { get; set; }
    public required string Name { get; set; }
    public required string Kind { get; set; }
    public required string Description { get; set; }
    public required string ContentHash { get; set; }
    public required float[] Embedding { get; set; }
}

class EdgeEntity
{
    public int Id { get; set; }
    public required string Source { get; set; }
    public required string Target { get; set; }
    public required string Label { get; set; }
    public required string ContentHash { get; set; }
    public required float[] Embedding { get; set; }
}

record FtsSearchResult(string EntityType, string Title, string Details, double Score);

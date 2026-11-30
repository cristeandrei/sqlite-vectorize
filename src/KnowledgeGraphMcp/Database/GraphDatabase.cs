using System.Runtime.CompilerServices;
using KnowledgeGraphMcp.Database.Entities;
using KnowledgeGraphMcp.Database.Extensions;
using KnowledgeGraphMcp.Extensions;
using Microsoft.Data.Sqlite;

namespace KnowledgeGraphMcp.Database;

public class GraphDatabase(string dbPath = "graph_vectors.db")
{
    private readonly string _connectionString = new SqliteConnectionStringBuilder
    {
        DataSource = dbPath,
        Mode = SqliteOpenMode.ReadWriteCreate,
        Pooling = true,
        DefaultTimeout = 30,
    }.ToString();

    private async Task<SqliteConnection> OpenConnectionAsync(CancellationToken ct = default)
    {
        var connection = new SqliteConnection(_connectionString);
        await connection.OpenAsync(ct);

        await using var cmd = connection.CreateCommand();
        cmd.CommandText = "PRAGMA synchronous = NORMAL;";
        await cmd.ExecuteNonQueryAsync(ct);

        return connection;
    }

    public async Task InitializeDatabaseAsync(CancellationToken ct = default)
    {
        await using var conn = await OpenConnectionAsync(ct);
        await using var cmd = conn.CreateCommand();

        // Note: "From" and "To" are quoted because FROM and TO are reserved keywords in SQLite.
        cmd.CommandText = """
            PRAGMA journal_mode = WAL;

            CREATE TABLE IF NOT EXISTS nodes (
                Id INTEGER PRIMARY KEY AUTOINCREMENT,
                Name TEXT NOT NULL,
                Kind TEXT NOT NULL,
                Description TEXT,
                ContentHash TEXT,
                Embedding BLOB
            );
            CREATE UNIQUE INDEX IF NOT EXISTS IX_nodes_Name ON nodes (Name);

            CREATE TABLE IF NOT EXISTS edges (
                Id INTEGER PRIMARY KEY AUTOINCREMENT,
                "From" TEXT NOT NULL,
                "To" TEXT NOT NULL,
                Label TEXT NOT NULL,
                ContentHash TEXT,
                Embedding BLOB
            );
            CREATE UNIQUE INDEX IF NOT EXISTS IX_edges_From_To_Label ON edges ("From", "To", Label);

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
                    label = new.Kind,
                    description = coalesce(new.Description, '')
                WHERE entity_type = 'node' AND entity_id = old.Id;
            END;

            CREATE TRIGGER IF NOT EXISTS trg_nodes_ad AFTER DELETE ON nodes BEGIN
                DELETE FROM graph_fts
                WHERE entity_type = 'node' AND entity_id = old.Id;
            END;

            CREATE TRIGGER IF NOT EXISTS trg_edges_ai AFTER INSERT ON edges BEGIN
                INSERT INTO graph_fts(entity_type, entity_id, title, label, description)
                VALUES ('edge', new.Id, new."From" || ' -> ' || new."To", new.Label, '');
            END;

            CREATE TRIGGER IF NOT EXISTS trg_edges_au AFTER UPDATE ON edges BEGIN
                UPDATE graph_fts
                SET title = new."From" || ' -> ' || new."To",
                    label = new.Label
                WHERE entity_type = 'edge' AND entity_id = old.Id;
            END;

            CREATE TRIGGER IF NOT EXISTS trg_edges_ad AFTER DELETE ON edges BEGIN
                DELETE FROM graph_fts
                WHERE entity_type = 'edge' AND entity_id = old.Id;
            END;
            """;

        await cmd.ExecuteNonQueryAsync(ct);
    }

    // =========================================================================
    // NODES OPERATIONS
    // =========================================================================

    public async IAsyncEnumerable<Node> GetAllNodesAsync(
        [EnumeratorCancellation] CancellationToken ct = default
    )
    {
        await using var conn = await OpenConnectionAsync(ct);
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = "SELECT Id, Name, Kind, Description, ContentHash, Embedding FROM nodes;";

        await using var reader = await cmd.ExecuteReaderAsync(ct);
        while (await reader.ReadAsync(ct))
        {
            yield return new Node
            {
                Id = reader.GetInt32(0),
                Name = reader.GetString(1),
                Kind = reader.GetString(2),
                Description = reader.IsDBNull(3) ? string.Empty : reader.GetString(3),
                ContentHash = reader.IsDBNull(4) ? string.Empty : reader.GetString(4),
                Embedding = reader.IsDBNull(5)
                    ? []
                    : reader.GetFieldValue<byte[]>(5).BytesToFloats(),
            };
        }
    }

    public async Task UpsertNodesAsync(IEnumerable<Node> nodes, CancellationToken ct = default)
    {
        await using var conn = await OpenConnectionAsync(ct);
        await using var tx = await conn.BeginTransactionAsync(ct);
        await using var cmd = conn.CreateCommand();

        // Using ON CONFLICT triggers the SQLite UPDATE trigger properly so FTS5 stays in sync
        cmd.CommandText = """
            INSERT INTO nodes (Name, Kind, Description, ContentHash, Embedding)
             VALUES ($name, $kind, $desc, $hash, $emb)
            ON CONFLICT(Name) DO UPDATE SET
                Kind = excluded.Kind,
                Description = excluded.Description,
                ContentHash = excluded.ContentHash,
                Embedding = excluded.Embedding;
            """;

        var pName = cmd.Parameters.Add("$name", SqliteType.Text);
        var pKind = cmd.Parameters.Add("$kind", SqliteType.Text);
        var pDesc = cmd.Parameters.Add("$desc", SqliteType.Text);
        var pHash = cmd.Parameters.Add("$hash", SqliteType.Text);
        var pEmb = cmd.Parameters.Add("$emb", SqliteType.Blob);

        foreach (var node in nodes)
        {
            pName.Value = node.Name;
            pKind.Value = node.Kind;
            pDesc.Value = (object?)node.Description ?? DBNull.Value;
            pHash.Value = (object?)node.ContentHash ?? DBNull.Value;
            pEmb.Value = node.Embedding != null ? node.Embedding.FloatsToBytes() : DBNull.Value;

            await cmd.ExecuteNonQueryAsync(ct);
        }

        await tx.CommitAsync(ct);
    }

    public async Task RemoveNodesAsync(
        IEnumerable<Node> nodesToRemove,
        CancellationToken ct = default
    )
    {
        await using var conn = await OpenConnectionAsync(ct);
        await using var tx = await conn.BeginTransactionAsync(ct);
        await using var cmd = conn.CreateCommand();
        cmd.Transaction = (SqliteTransaction)tx;

        cmd.CommandText = "DELETE FROM nodes WHERE Name = $name;";
        var pName = cmd.Parameters.Add("$name", SqliteType.Text);

        foreach (var node in nodesToRemove)
        {
            pName.Value = node.Name;
            await cmd.ExecuteNonQueryAsync(ct);
        }

        await tx.CommitAsync(ct);
    }

    // =========================================================================
    // EDGES OPERATIONS
    // =========================================================================
    public async IAsyncEnumerable<Edge> GetAllEdgesAsync(
        [EnumeratorCancellation] CancellationToken ct = default
    )
    {
        await using var conn = await OpenConnectionAsync(ct);
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = """SELECT Id, "From", "To", Label, ContentHash, Embedding FROM edges;""";

        await using var reader = await cmd.ExecuteReaderAsync(ct);
        while (await reader.ReadAsync(ct))
        {
            yield return new Edge
            {
                Id = reader.GetInt32(0),
                From = reader.GetString(1),
                To = reader.GetString(2),
                Label = reader.GetString(3),
                ContentHash = reader.IsDBNull(4) ? string.Empty : reader.GetString(4),
                Embedding = reader.IsDBNull(5) ? [] : ((byte[])reader[5]).BytesToFloats(),
            };
        }
    }

    public async Task UpsertEdgesAsync(IEnumerable<Edge> edges, CancellationToken ct = default)
    {
        await using var conn = await OpenConnectionAsync(ct);
        await using var tx = await conn.BeginTransactionAsync(ct);
        await using var cmd = conn.CreateCommand();

        cmd.CommandText = """
            INSERT INTO edges ("From", "To", Label, ContentHash, Embedding)
            VALUES ($from, $to, $label, $hash, $emb)
            ON CONFLICT("From", "To", Label) DO UPDATE SET
                ContentHash = excluded.ContentHash,
                Embedding = excluded.Embedding;
            """;

        var pFrom = cmd.Parameters.Add("$from", SqliteType.Text);
        var pTo = cmd.Parameters.Add("$to", SqliteType.Text);
        var pLabel = cmd.Parameters.Add("$label", SqliteType.Text);
        var pHash = cmd.Parameters.Add("$hash", SqliteType.Text);
        var pEmb = cmd.Parameters.Add("$emb", SqliteType.Blob);

        foreach (var edge in edges)
        {
            pFrom.Value = edge.From;
            pTo.Value = edge.To;
            pLabel.Value = edge.Label;
            pHash.Value = (object?)edge.ContentHash ?? DBNull.Value;
            pEmb.Value = edge.Embedding != null ? edge.Embedding.FloatsToBytes() : DBNull.Value;
            await cmd.ExecuteNonQueryAsync(ct);
        }
        await tx.CommitAsync(ct);
    }

    ///
    /// Replaces: db.Edges.RemoveRange(edgesToRemove)
    ///
    public async Task RemoveEdgesAsync(
        IEnumerable<Edge> edgesToRemove,
        CancellationToken ct = default
    )
    {
        await using var conn = await OpenConnectionAsync(ct);
        await using var tx = await conn.BeginTransactionAsync(ct);
        await using var cmd = conn.CreateCommand();
        cmd.Transaction = (SqliteTransaction)tx;
        cmd.CommandText =
            """DELETE FROM edges WHERE "From" = $from AND "To" = $to AND Label = $label;""";
        var pFrom = cmd.Parameters.Add("$from", SqliteType.Text);
        var pTo = cmd.Parameters.Add("$to", SqliteType.Text);
        var pLabel = cmd.Parameters.Add("$label", SqliteType.Text);
        foreach (var edge in edgesToRemove)
        {
            pFrom.Value = edge.From;
            pTo.Value = edge.To;
            pLabel.Value = edge.Label;
            await cmd.ExecuteNonQueryAsync(ct);
        }
        await tx.CommitAsync(ct);
    }

    // =========================================================================
    // FTS5 SEARCH
    // =========================================================================
    ///
    /// Replaces: db.Database.SqlQueryRaw(...)
    ///
    public async Task<List<FtsSearchResult>> SearchFtsAsync(
        string query,
        int topK,
        CancellationToken ct = default
    )
    {
        var results = new List<FtsSearchResult>();
        await using var conn = await OpenConnectionAsync(ct);
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = """
SELECT entity_type AS EntityType,
title AS Title,
trim(label || ' ' || description) AS Details,
bm25(graph_fts, 0.0, 0.0, 10.0, 3.0, 1.0) AS Score
FROM graph_fts
WHERE graph_fts MATCH $query
ORDER BY Score ASC
LIMIT $topK;
""";
        cmd.Parameters.AddWithValue("$query", query);
        cmd.Parameters.AddWithValue("$topK", topK);
        await using var reader = await cmd.ExecuteReaderAsync(ct);
        while (await reader.ReadAsync(ct))
        {
            results.Add(
                new FtsSearchResult(
                    EntityType: reader.GetString(0),
                    Title: reader.GetString(1),
                    Details: reader.GetString(2),
                    Score: reader.GetDouble(3)
                )
            );
        }
        return results;
    }
}

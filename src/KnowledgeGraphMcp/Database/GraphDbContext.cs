using System.Runtime.InteropServices;
using KnowledgeGraphMcp.Database.Entities;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.ChangeTracking;
using Microsoft.EntityFrameworkCore.Storage.ValueConversion;

// ============================================================================
// EF Core 10 DbContext & Entities
// ============================================================================

namespace KnowledgeGraphMcp.Database;

internal class GraphDbContext(string dbPath) : DbContext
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
                    label = new.Label,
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

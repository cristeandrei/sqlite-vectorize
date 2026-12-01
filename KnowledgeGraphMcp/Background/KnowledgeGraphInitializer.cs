using KnowledgeGraphMcp.Database;
using KnowledgeGraphMcp.Embedders;
using Microsoft.Extensions.Hosting;

namespace KnowledgeGraphMcp;

public sealed class KnowledgeGraphInitializer(
    GraphDatabase graphDatabase,
    ITextEmbedder textEmbedder
) : IHostedService
{
    public async Task StartAsync(CancellationToken cancellationToken)
    {
        await graphDatabase.InitializeDatabase(cancellationToken);
        await textEmbedder.Create(cancellationToken);
    }

    public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;
}

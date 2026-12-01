using System.Text.Json;
using System.Text.Json.Serialization;
using KnowledgeGraphMcp;
using KnowledgeGraphMcp.Database;
using KnowledgeGraphMcp.Embedders;
using KnowledgeGraphMcp.Graph;
using KnowledgeGraphMcp.Options;
using KnowledgeGraphMcp.Search;
using KnowledgeGraphMcp.Tools;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using ModelContextProtocol;

var builder = Host.CreateApplicationBuilder(args);

var mcpJsonOptions = new JsonSerializerOptions(McpJsonUtilities.DefaultOptions);
mcpJsonOptions.TypeInfoResolverChain.Insert(0, AppJsonContext.Default);

builder.Logging.AddConsole(o => o.LogToStandardErrorThreshold = LogLevel.Trace);

builder.Services.Configure<DatabaseOptions>(
    builder.Configuration.GetSection(nameof(DatabaseOptions))
);

builder.Services.AddSingleton<ITextEmbedder, AllMiniLmL6V2Embedder>();
builder.Services.AddSingleton<DatabaseSyncEngine>();
builder.Services.AddSingleton<GraphDatabase>();
builder.Services.AddSingleton<VectorSearchService>();

builder.Services.AddHostedService<KnowledgeGraphInitializer>();

builder
    .Services.AddMcpServer()
    .WithStdioServerTransport()
    .WithTools<KnowledgeGraphTools>(serializerOptions: mcpJsonOptions);

var host = builder.Build();

await host.RunAsync();

[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true)]
[JsonSerializable(typeof(GraphData))]
[JsonSerializable(typeof(int))]
[JsonSerializable(typeof(string))]
public partial class AppJsonContext : JsonSerializerContext { }

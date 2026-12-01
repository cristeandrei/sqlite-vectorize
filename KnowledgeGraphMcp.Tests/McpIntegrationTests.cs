using KnowledgeGraphMcp.Options;
using KnowledgeGraphMcp.Tools;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;
using Xunit;

namespace KnowledgeGraphMcp.Tests;

public sealed class McpEndToEndTests(ITestOutputHelper output) : IAsyncLifetime
{
    private readonly string _dbPath = "knowledge-graph-tst.db";
    private readonly string _testDataPath = Path.Combine(AppContext.BaseDirectory, "graph.json");
    private McpClient _client = null!;

    public async ValueTask InitializeAsync()
    {
        string serverDll = Path.Combine(AppContext.BaseDirectory, "KnowledgeGraphMcp.dll");

        var transport = new StdioClientTransport(
            new StdioClientTransportOptions
            {
                Name = "KnowledgeGraphMcp",
                Command = "dotnet",
                Arguments = [serverDll],
                StandardErrorLines = line =>
                {
                    output.WriteLine($"[SERVER STDERR] {line}");
                },
                EnvironmentVariables = new Dictionary<string, string?>
                {
                    ["DatabaseOptions__KnowledgeGraph"] = _dbPath,
                },
            }
        );

        _client = await McpClient.CreateAsync(transport);

        var result = await _client.CallToolAsync(
            nameof(KnowledgeGraphTools.Sync),
            new Dictionary<string, object?> { ["path"] = _testDataPath },
            cancellationToken: TestContext.Current.CancellationToken
        );
    }

    [Fact]
    public async Task SearchTool_WorksEndToEnd()
    {
        var result = await _client.CallToolAsync(
            nameof(KnowledgeGraphTools.SemanticSearch),
            new Dictionary<string, object?> { ["query"] = "goods processing and delivery" },
            cancellationToken: TestContext.Current.CancellationToken
        );

        string text = string.Join(
            "\n",
            result.Content.OfType<TextContentBlock>().Select(c => c.Text)
        );
        output.WriteLine(text);
        Assert.NotEmpty(text);
    }

    public async ValueTask DisposeAsync()
    {
        var databaseOptions = new DatabaseOptions() { KnowledgeGraph = _dbPath };
        File.Delete(databaseOptions.KnowledgeGraphPath);

        await _client.DisposeAsync();
        if (File.Exists(_dbPath))
            File.Delete(_dbPath);
    }
}

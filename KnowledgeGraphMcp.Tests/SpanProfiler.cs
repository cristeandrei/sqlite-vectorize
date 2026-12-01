using System.Collections.Concurrent;
using System.Diagnostics;
using KnowledgeGraphMcp.Diagnostics;
using Xunit;

namespace KnowledgeGraphMcp.Tests;

public sealed record CapturedSpan(
    string OperationName,
    double DurationMs,
    IReadOnlyDictionary<string, object?> Tags
);

public sealed class SpanProfiler : IDisposable
{
    private readonly ActivityListener _listener;
    private readonly ConcurrentBag<CapturedSpan> _spans = [];

    public IReadOnlyCollection<CapturedSpan> Spans => _spans;

    public SpanProfiler()
    {
        _listener = new ActivityListener
        {
            ShouldListenTo = source => source.Name == GraphTrace.SourceName,
            Sample = (ref ActivityCreationOptions<ActivityContext> _) =>
                ActivitySamplingResult.AllDataAndRecorded,
            ActivityStopped = activity =>
            {
                var tags = activity.TagObjects.ToDictionary(kv => kv.Key, kv => kv.Value);
                _spans.Add(
                    new CapturedSpan(
                        activity.OperationName,
                        activity.Duration.TotalMilliseconds,
                        tags
                    )
                );
            },
        };
        ActivitySource.AddActivityListener(_listener);
    }

    public void AssertOperationUnderBudget(string operationName, double maxAvgMs)
    {
        var matching = _spans.Where(s => s.OperationName == operationName).ToList();
        Assert.NotEmpty(matching);

        double avgMs = matching.Average(s => s.DurationMs);
        Assert.True(
            avgMs <= maxAvgMs,
            $"Operation '{operationName}' averaged {avgMs:F2}ms, exceeding budget of {maxAvgMs:F2}ms."
        );
    }

    public void PrintReport(ITestOutputHelper output, string title)
    {
        output.WriteLine($"=== {title} ===");
        output.WriteLine(
            $"{"Operation", -32} | {"Calls", 5} | {"Total ms", 9} | {"Avg ms", 8} | {"Max ms", 8}"
        );
        output.WriteLine(new string('-', 74));

        foreach (
            var g in _spans
                .GroupBy(s => s.OperationName)
                .OrderByDescending(g => g.Sum(x => x.DurationMs))
        )
        {
            output.WriteLine(
                $"{g.Key, -32} | {g.Count(), 5} | {g.Sum(x => x.DurationMs), 9:F2} | {g.Average(x => x.DurationMs), 8:F2} | {g.Max(x => x.DurationMs), 8:F2}"
            );
        }
        output.WriteLine("");
    }

    public void Dispose() => _listener.Dispose();
}

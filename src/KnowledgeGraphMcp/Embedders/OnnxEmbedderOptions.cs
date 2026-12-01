using Microsoft.Extensions.AI;
using Microsoft.ML.Tokenizers;

namespace KnowledgeGraphMcp.Embedders;

public sealed class OnnxEmbedderOptions
{
    public required string ModelPath { get; init; }
    public required Tokenizer Tokenizer { get; init; }
    public int Dimensions { get; init; } = 768;
    public int MaxSequenceLength { get; init; } = 512;
    public int MaxBatchSize { get; init; } = 32;
    public PoolingMode Pooling { get; init; } = PoolingMode.Mean;

    // Defaults to physical core count for optimal CPU throughput
    public int IntraOpNumThreads { get; init; } = Math.Max(1, Environment.ProcessorCount / 2);
    public Func<string, EmbeddingGenerationOptions?, string>? TextFormatter { get; init; }
}

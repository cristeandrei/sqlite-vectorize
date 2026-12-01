using System.Numerics.Tensors;
using Microsoft.Extensions.AI;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace KnowledgeGraphMcp.Embedders;

public enum PoolingMode
{
    Mean,
    Cls,
}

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

public sealed class OnnxEmbeddingGenerator : IEmbeddingGenerator<string, Embedding<float>>
{
    private readonly InferenceSession _session;
    private readonly Tokenizer _tokenizer;
    private readonly OnnxEmbedderOptions _options;
    private readonly bool _needsTokenTypeIds;

    public EmbeddingGeneratorMetadata Metadata { get; }

    public OnnxEmbeddingGenerator(OnnxEmbedderOptions options)
    {
        _options = options;

        // Optimize ONNX Runtime specifically for CPU execution
        var sessionOptions = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            IntraOpNumThreads = options.IntraOpNumThreads,
        };

        _session = new InferenceSession(options.ModelPath, sessionOptions);
        _tokenizer = options.Tokenizer;
        _needsTokenTypeIds = _session.InputMetadata.ContainsKey("token_type_ids");
        Metadata = new EmbeddingGeneratorMetadata(
            "OnnxRuntime",
            defaultModelId: Path.GetFileName(options.ModelPath)
        );
    }

    // Convenient single-item helper for queries
    public float[] Embed(string text, EmbeddingGenerationOptions? options = null) =>
        EmbedBatch([text], options)[0];

    // High-throughput length-bucketed batch helper for SQLite indexing
    public float[][] EmbedBatch(
        IReadOnlyList<string> texts,
        EmbeddingGenerationOptions? options = null
    )
    {
        int count = texts.Count;
        if (count == 0)
            return [];

        int targetDim = options?.Dimensions ?? _options.Dimensions;
        var results = new float[count][];

        // 1. Tokenize all items and track original indices
        var workItems = new (int OriginalIndex, IReadOnlyList<int> TokenIds)[count];
        for (int i = 0; i < count; i++)
        {
            string formatted = _options.TextFormatter?.Invoke(texts[i], options) ?? texts[i];
            workItems[i] = (i, _tokenizer.EncodeToIds(formatted));
        }

        // 2. Sort by token length (Length Bucketing) to minimize padding waste on CPU
        if (count > 1)
        {
            Array.Sort(workItems, (a, b) => a.TokenIds.Count.CompareTo(b.TokenIds.Count));
        }

        // 3. Process in chunks and write directly back to original indices
        foreach (var bucket in workItems.Chunk(_options.MaxBatchSize))
        {
            ProcessBucket(bucket, targetDim, results);
        }

        return results;
    }

    public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
        IEnumerable<string> values,
        EmbeddingGenerationOptions? options = null,
        CancellationToken cancellationToken = default
    )
    {
        cancellationToken.ThrowIfCancellationRequested();
        var list = values as IReadOnlyList<string> ?? values.ToList();
        var vectors = EmbedBatch(list, options);

        var generated = new GeneratedEmbeddings<Embedding<float>>(vectors.Length);
        foreach (var vec in vectors)
        {
            generated.Add(new Embedding<float>(vec));
        }

        return Task.FromResult(generated);
    }

    private void ProcessBucket(
        (int OriginalIndex, IReadOnlyList<int> TokenIds)[] bucket,
        int targetDim,
        float[][] results
    )
    {
        int batchSize = bucket.Length;
        // Because the bucket is sorted ascending, the last item is guaranteed to have the max length
        int maxLenInBucket = Math.Clamp(bucket[^1].TokenIds.Count, 1, _options.MaxSequenceLength);

        var inputIds = new DenseTensor<long>([batchSize, maxLenInBucket]);
        var attentionMask = new DenseTensor<long>([batchSize, maxLenInBucket]);

        for (int b = 0; b < batchSize; b++)
        {
            var ids = bucket[b].TokenIds;
            int len = Math.Min(ids.Count, _options.MaxSequenceLength);

            for (int t = 0; t < len; t++)
            {
                inputIds[b, t] = ids[t];
                attentionMask[b, t] = 1L;
            }
        }

        var inputs = new List<NamedOnnxValue>(3)
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIds),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMask),
        };

        if (_needsTokenTypeIds)
        {
            inputs.Add(
                NamedOnnxValue.CreateFromTensor(
                    "token_type_ids",
                    new DenseTensor<long>([batchSize, maxLenInBucket])
                )
            );
        }

        using var output = _session.Run(inputs);
        ReadOnlySpan<float> hiddenState = (
            (DenseTensor<float>)(output.First(r => r.Name == "last_hidden_state").AsTensor<float>())
        )
            .Buffer
            .Span;

        int modelDim = _options.Dimensions;
        int batchStride = maxLenInBucket * modelDim;

        for (int b = 0; b < batchSize; b++)
        {
            int actualTokens = Math.Min(bucket[b].TokenIds.Count, _options.MaxSequenceLength);
            ReadOnlySpan<float> sequenceSlice = hiddenState.Slice(
                b * batchStride,
                actualTokens * modelDim
            );

            results[bucket[b].OriginalIndex] = PoolAndNormalize(
                sequenceSlice,
                actualTokens,
                targetDim
            );
        }
    }

    private float[] PoolAndNormalize(
        ReadOnlySpan<float> sequenceSlice,
        int actualTokens,
        int targetDim
    )
    {
        int modelDim = _options.Dimensions;
        var pooled = new float[targetDim];

        if (_options.Pooling == PoolingMode.Cls)
        {
            sequenceSlice.Slice(0, targetDim).CopyTo(pooled);
        }
        else
        {
            for (int t = 0; t < actualTokens; t++)
            {
                TensorPrimitives.Add(pooled, sequenceSlice.Slice(t * modelDim, targetDim), pooled);
            }
            TensorPrimitives.Divide(pooled, Math.Max(actualTokens, 1), pooled);
        }

        // L2 Normalization ensures TensorPrimitives.Dot(a, b) == Cosine Similarity
        float norm = TensorPrimitives.Norm(pooled);
        if (norm > 0f)
        {
            TensorPrimitives.Divide(pooled, norm, pooled);
        }

        return pooled;
    }

    public object? GetService(Type serviceType, object? serviceKey = null) =>
        serviceType.IsInstanceOfType(this) ? this : null;

    public void Dispose() => _session.Dispose();
}

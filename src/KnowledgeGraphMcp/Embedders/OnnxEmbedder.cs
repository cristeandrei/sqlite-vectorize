using System.Numerics.Tensors;
using Microsoft.Extensions.AI;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace KnowledgeGraphMcp.Embedders;

/// <summary>
/// Generates dense vector embeddings locally on CPU using ONNX Runtime and <see cref="Microsoft.ML.Tokenizers"/>.
/// Implements <see cref="IEmbeddingGenerator{TInput, TEmbedding}"/> for seamless integration with Microsoft.Extensions.AI.
/// </summary>
/// <remarks>
/// <para><b>How It Works:</b></para>
/// <list type="number">
///   <item>
///     <term>Text Formatting &amp; Tokenization:</term>
///     <description>
///       Applies any model-specific prefixing via <see cref="OnnxEmbedderOptions.TextFormatter"/> (e.g., <c>"search_document: "</c> for Nomic)
///       and converts text into token IDs using the configured <see cref="Tokenizer"/>.
///     </description>
///   </item>
///   <item>
///     <term>Length Bucketing (Batch Optimization):</term>
///     <description>
///       When embedding batches, inputs are sorted by token count before chunking into <see cref="OnnxEmbedderOptions.MaxBatchSize"/>.
///       Because ONNX requires rectangular <c>[BatchSize, MaxSeqLen]</c> tensors, grouping similarly sized texts prevents short texts
///       from being padded out to match a single long outlier, significantly reducing wasted CPU compute. Results are restored to their original input order.
///     </description>
///   </item>
///   <item>
///     <term>Pooling &amp; Matryoshka Slicing:</term>
///     <description>
///       Raw transformer models output a 3D token matrix (<c>[Batch, SeqLen, HiddenDim]</c>). This class collapses token vectors into a single
///       sentence vector via <see cref="PoolingMode.Mean"/> (averaging non-padded tokens) or <see cref="PoolingMode.Cls"/> (taking index 0),
///       and slices to the requested target dimension if Matryoshka truncation is used.
///     </description>
///   </item>
///   <item>
///     <term>L2 Normalization:</term>
///     <description>
///       All output vectors are scaled to unit length (L2 norm = 1.0) using SIMD-accelerated <see cref="System.Numerics.Tensors.TensorPrimitives"/>.
///       This guarantees that <c>TensorPrimitives.Dot(a, b)</c> computes exact cosine similarity during SQLite retrieval without needing to divide by vector norms.
///     </description>
///   </item>
/// </list>
///
/// <para><b>Things to Watch Out For When Switching Models:</b></para>
/// <list type="bullet">
///   <item>
///     <term>Pooling Strategy Mismatch:</term>
///     <description>
///       Always verify whether a model expects <see cref="PoolingMode.Mean"/> (Nomic, MiniLM, GTE) or <see cref="PoolingMode.Cls"/> (BGE, E5).
///       Using the wrong pooling mode will silently degrade search accuracy.
///     </description>
///   </item>
///   <item>
///     <term>Mandatory Task Prefixes:</term>
///     <description>
///       Models like <c>nomic-embed-text-v1.5</c> and <c>E5</c> were trained with asymmetric prefixes (e.g., <c>"search_query: "</c> vs. <c>"search_document: "</c>).
///       Omitting them or swapping them between indexing and querying will hurt retrieval quality.
///     </description>
///   </item>
///   <item>
///     <term>Matryoshka Dimension Truncation:</term>
///     <description>
///       Only truncate dimensions via <see cref="EmbeddingGenerationOptions.Dimensions"/> (e.g., 768 down to 256) if the model explicitly supports
///       Matryoshka Representation Learning (such as Nomic v1.5). Truncating standard models (like MiniLM) will corrupt the embeddings.
///     </description>
///   </item>
///   <item>
///     <term>Index Compatibility:</term>
///     <description>
///       Embeddings from different models (or different dimension sizes) live in completely different vector spaces.
///       If you change models or dimensions, you must re-embed all existing nodes stored in SQLite.
///     </description>
///   </item>
///   <item>
///     <term>CPU Thread Contention:</term>
///     <description>
///       Keep <see cref="OnnxEmbedderOptions.IntraOpNumThreads"/> aligned with physical CPU cores (default: <c>Environment.ProcessorCount / 2</c>).
///       Oversubscribing hyperthreads or efficiency cores causes thread-sync overhead in ONNX Runtime and slows down inference.
///     </description>
///   </item>
///   <item>
///     <term>Output Tensor Name:</term>
///     <description>
///       This implementation expects the ONNX graph to expose an output named <c>"last_hidden_state"</c>. Some pre-pooled ONNX exports
///       output <c>"sentence_embedding"</c> directly instead, which would bypass the need for pooling.
///     </description>
///   </item>
/// </list>
/// </remarks>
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

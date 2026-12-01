using System.Numerics.Tensors;
using Microsoft.Extensions.AI;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace KnowledgeGraphMcp.Embedders;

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

    public float[] Embed(string text, EmbeddingGenerationOptions? options = null)
    {
        int targetDim = options?.Dimensions ?? _options.Dimensions;
        string formatted = _options.TextFormatter?.Invoke(text, options) ?? text;

        var ids = _tokenizer.EncodeToIds(formatted);
        int seqLen = Math.Clamp(ids.Count, 1, _options.MaxSequenceLength);
        int actualTokens = Math.Min(ids.Count, _options.MaxSequenceLength);

        var inputIds = new DenseTensor<long>([1, seqLen]);
        var attentionMask = new DenseTensor<long>([1, seqLen]);

        for (int t = 0; t < actualTokens; t++)
        {
            inputIds[0, t] = ids[t];
            attentionMask[0, t] = 1L;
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
                    new DenseTensor<long>([1, seqLen])
                )
            );
        }

        using var output = _session.Run(inputs);
        ReadOnlySpan<float> hiddenState = (
            (DenseTensor<float>)(output.First(r => r.Name == "last_hidden_state").AsTensor<float>())
        )
            .Buffer
            .Span;

        return PoolAndNormalize(hiddenState, actualTokens, targetDim);
    }

    public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
        IEnumerable<string> values,
        EmbeddingGenerationOptions? options = null,
        CancellationToken cancellationToken = default
    )
    {
        var generated = new GeneratedEmbeddings<Embedding<float>>();

        foreach (string text in values)
        {
            cancellationToken.ThrowIfCancellationRequested();
            generated.Add(new Embedding<float>(Embed(text, options)));
        }

        return Task.FromResult(generated);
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

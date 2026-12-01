using System.Numerics.Tensors;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace KnowledgeGraphMcp.Embedders;

public sealed class AllMiniLmL6V2Embedder : ITextEmbedder
{
    private const int ModelDimensions = 384;
    private const int MaxSequenceLength = 256;

    private static readonly string ModelDirectory = Path.Combine(
        AppContext.BaseDirectory,
        "models",
        "all-MiniLM-L6-v2"
    );
    private static readonly string ModelPath = Path.Combine(ModelDirectory, "model.onnx");
    private static readonly string VocabPath = Path.Combine(ModelDirectory, "vocab.txt");

    private const string ModelUrl =
        "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx";
    private const string VocabUrl =
        "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/vocab.txt";

    private readonly InferenceSession _session;
    private readonly Tokenizer _tokenizer;
    private readonly bool _needsTokenTypeIds;

    public int Dimensions => ModelDimensions;

    private AllMiniLmL6V2Embedder(InferenceSession session, Tokenizer tokenizer)
    {
        _session = session;
        _tokenizer = tokenizer;
        _needsTokenTypeIds = _session.InputMetadata.ContainsKey("token_type_ids");
    }

    public static async Task<AllMiniLmL6V2Embedder> CreateAsync(
        CancellationToken cancellationToken = default
    )
    {
        await ModelDownloader.DownloadModelDependencies(
            ModelDirectory,
            ModelUrl,
            ModelPath,
            VocabUrl,
            VocabPath,
            cancellationToken
        );

        var sessionOptions = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            IntraOpNumThreads = Math.Max(1, Environment.ProcessorCount / 2),
        };

        var session = new InferenceSession(ModelPath, sessionOptions);
        var tokenizer = BertTokenizer.Create(
            VocabPath,
            new BertOptions { LowerCaseBeforeTokenization = true }
        );

        return new AllMiniLmL6V2Embedder(session, tokenizer);
    }

    public float[] EmbedText(string text) => EmbedInternal(text);

    public float[] EmbedQuestion(string question) => EmbedInternal(question);

    private float[] EmbedInternal(string input)
    {
        var ids = _tokenizer.EncodeToIds(input, MaxSequenceLength, out _, out _);
        int seqLen = Math.Max(ids.Count, 1);

        var inputIds = new DenseTensor<long>([1, seqLen]);
        var attentionMask = new DenseTensor<long>([1, seqLen]);

        for (int t = 0; t < ids.Count; t++)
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
            (DenseTensor<float>)output.First(r => r.Name == "last_hidden_state").AsTensor<float>()
        )
            .Buffer
            .Span;

        var pooled = new float[ModelDimensions];
        int tokenCount = Math.Max(ids.Count, 1);

        for (int t = 0; t < ids.Count; t++)
        {
            TensorPrimitives.Add(
                pooled,
                hiddenState.Slice(t * ModelDimensions, ModelDimensions),
                pooled
            );
        }
        TensorPrimitives.Divide(pooled, tokenCount, pooled);

        float norm = TensorPrimitives.Norm(pooled);
        if (norm > 0f)
        {
            TensorPrimitives.Divide(pooled, norm, pooled);
        }

        return pooled;
    }

    public void Dispose() => _session.Dispose();
}

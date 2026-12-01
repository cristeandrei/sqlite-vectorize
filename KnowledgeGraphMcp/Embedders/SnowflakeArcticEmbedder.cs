using System.Numerics.Tensors;
using KnowledgeGraphMcp.Options;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace KnowledgeGraphMcp.Embedders;

public sealed class SnowflakeArcticEmbedder : ITextEmbedder
{
    private const int ModelDimensions = 768;
    private const int MaxSequenceLength = 512;
    private const string QueryPrefix = "Represent this sentence for searching relevant passages: ";

    private static readonly string ModelDirectory = Path.Combine(
        AppPaths.ModelsDirectory,
        "snowflake-arctic-embed-m-v1.5"
    );
    private static readonly string ModelPath = Path.Combine(ModelDirectory, "model.onnx");
    private static readonly string VocabPath = Path.Combine(ModelDirectory, "vocab.txt");

    private const string ModelUrl =
        "https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5/resolve/main/onnx/model_int8.onnx";
    private const string VocabUrl =
        "https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5/resolve/main/vocab.txt";

    private readonly InferenceSession _session;
    private readonly Tokenizer _tokenizer;
    private readonly SessionOptions _sessionOptions;
    private readonly bool _needsTokenTypeIds;

    public int Dimensions => ModelDimensions;

    public SnowflakeArcticEmbedder()
    {
        _sessionOptions = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            IntraOpNumThreads = Math.Max(1, Environment.ProcessorCount / 2),
        };

        _tokenizer = BertTokenizer.Create(
            VocabPath,
            new BertOptions { LowerCaseBeforeTokenization = true }
        );

        _session = new InferenceSession(ModelPath, _sessionOptions);

        _needsTokenTypeIds = _session.InputMetadata.ContainsKey("token_type_ids");
    }

    public async Task Create(CancellationToken cancellationToken = default)
    {
        await ModelDownloader.DownloadModelDependencies(
            ModelDirectory,
            ModelUrl,
            ModelPath,
            VocabUrl,
            VocabPath,
            cancellationToken
        );
    }

    public float[] EmbedText(string text) => EmbedInternal(text);

    public float[] EmbedQuestion(string question) => EmbedInternal(QueryPrefix + question);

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

        var sentenceEmbedding =
            (DenseTensor<float>)output.First(r => r.Name == "sentence_embedding").AsTensor<float>();

        return sentenceEmbedding.Buffer.Span[..ModelDimensions].ToArray();
    }

    public void Dispose() => _session.Dispose();
}
